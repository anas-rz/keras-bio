"""Numerical parity tests comparing Keras ChemBERTa against official PyTorch checkpoints.

Verifies exact float32 parity on:
1. `DeepChem/ChemBERTa-77M-MLM` (ChemBERTa-2 Masked LM + real drug infill & PLL)
2. `DeepChem/ChemBERTa-77M-MTR` (ChemBERTa-2 199-task MTR + real FDA drug MolWt accuracy)
3. `seyonec/ChemBERTa-zinc-base-v1` (ChemBERTa-1 BPE tokenizer + 6-layer RoBERTa MLM)
4. Synthetic `RobertaForSequenceClassification` parity
"""

import numpy as np
import pytest
from keras import ops

from keras_bio.molecules.chemberta import (
    ChemBERTaConfig,
    ChemBERTaForMaskedLM,
    ChemBERTaForMultiTaskRegression,
    ChemBERTaForSequenceClassification,
    ChemBERTaTokenizer,
    convert_chemberta_weights_from_hf,
)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

# Real FDA-approved small-molecule drugs (MoleculeNet / DrugBank benchmarks)
FDA_DRUGS = [
    ("Paracetamol", "CC(=O)Nc1ccc(O)cc1", 151.16),
    ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O", 180.16),
    ("Caffeine", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", 194.19),
    ("Ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", 206.28),
    ("Diclofenac", "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl", 296.15),
    ("Imatinib", "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1", 493.60),
]


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    return float(np.sum(rx * ry) / (np.sqrt(np.sum(rx**2) * np.sum(ry**2)) + 1e-12))


def test_chemberta2_77m_mlm_pretrained_parity():
    """Exact parity vs official `DeepChem/ChemBERTa-77M-MLM` on real drugs."""
    repo = "DeepChem/ChemBERTa-77M-MLM"
    smiles = [d[1] for d in FDA_DRUGS]

    hf_tok = transformers.AutoTokenizer.from_pretrained(repo)
    kb_tok = ChemBERTaTokenizer(mode="hf_compat")
    hf_batch = hf_tok(smiles, padding=True, return_tensors="np")
    kb_batch = kb_tok(smiles, padding=True, return_tensors="np")
    np.testing.assert_array_equal(kb_batch["input_ids"], hf_batch["input_ids"])
    np.testing.assert_array_equal(kb_batch["attention_mask"], hf_batch["attention_mask"])

    pt_model = transformers.AutoModelForMaskedLM.from_pretrained(repo).eval()
    k_model = ChemBERTaForMaskedLM.from_hf(repo)

    with torch.no_grad():
        pt_out = pt_model(
            input_ids=torch.tensor(hf_batch["input_ids"], dtype=torch.long),
            attention_mask=torch.tensor(hf_batch["attention_mask"], dtype=torch.long),
            output_hidden_states=True,
        )
        pt_hidden = pt_out.hidden_states[-1].numpy()
        pt_logits = pt_out.logits.numpy()

    k_out = k_model(
        {
            "input_ids": hf_batch["input_ids"].astype(np.int32),
            "attention_mask": hf_batch["attention_mask"].astype(np.int32),
        },
        training=False,
    )
    k_hidden = ops.convert_to_numpy(k_out["last_hidden_state"])
    k_logits = ops.convert_to_numpy(k_out["logits"])

    assert np.max(np.abs(pt_hidden - k_hidden)) < 1e-4
    assert np.max(np.abs(pt_logits - k_logits)) < 2e-4

    # Real chemical sanity checks: carbonyl oxygen recovery in Aspirin & PLL gap
    top_preds = k_model.predict_masked(
        "CC(=[MASK])Oc1ccccc1C(=O)O", tokenizer=kb_tok, top_k=3
    )
    assert top_preds[0][0][0] == "O"
    assert top_preds[0][0][1] > 0.90

    aspirin_pll = k_model.score_smiles("CC(=O)Oc1ccccc1C(=O)O", tokenizer=kb_tok)
    gibberish_pll = k_model.score_smiles(")))))))(((((=====", tokenizer=kb_tok)
    assert aspirin_pll > gibberish_pll + 3.0


def test_chemberta2_77m_mtr_pretrained_parity_and_drug_properties():
    """Exact parity vs official `DeepChem/ChemBERTa-77M-MTR` & real MolWt prediction."""
    from huggingface_hub import hf_hub_download

    repo = "DeepChem/ChemBERTa-77M-MTR"
    smiles = [d[1] for d in FDA_DRUGS]
    true_mw = np.array([d[2] for d in FDA_DRUGS], dtype=np.float32)

    kb_tok = ChemBERTaTokenizer(mode="hf_compat")
    batch = kb_tok(smiles, padding=True, return_tensors="np")

    # PyTorch reference: RobertaModel backbone + DeepChem regression head (ReLU)
    pt_backbone = transformers.AutoModel.from_pretrained(
        repo, add_pooling_layer=False
    ).eval()
    sd = torch.load(
        hf_hub_download(repo, "pytorch_model.bin"), map_location="cpu", weights_only=True
    )
    with torch.no_grad():
        h = pt_backbone(
            input_ids=torch.tensor(batch["input_ids"], dtype=torch.long),
            attention_mask=torch.tensor(batch["attention_mask"], dtype=torch.long),
        ).last_hidden_state
        cls = h[:, 0, :]
        z = torch.relu(
            torch.nn.functional.linear(
                cls, sd["regression.dense.weight"], sd["regression.dense.bias"]
            )
        )
        pt_pred_norm = torch.nn.functional.linear(
            z, sd["regression.out_proj.weight"], sd["regression.out_proj.bias"]
        ).numpy()
        pt_pred_phys = (
            pt_pred_norm * sd["norm_std"].numpy() + sd["norm_mean"].numpy()
        )

    k_mtr = ChemBERTaForMultiTaskRegression.from_hf(repo)
    k_pred_norm = k_mtr.predict_properties(smiles, tokenizer=kb_tok, denormalize=False)
    k_pred_phys = k_mtr.predict_properties(smiles, tokenizer=kb_tok, denormalize=True)

    assert k_pred_norm.shape == (len(FDA_DRUGS), 199)
    assert np.max(np.abs(pt_pred_norm - k_pred_norm)) < 1e-4
    assert np.max(np.abs(pt_pred_phys - k_pred_phys)) < 1e-2

    # Task index 5 is MolWt across the 199 RDKit descriptors
    pred_mw = k_pred_phys[:, 5]
    assert _spearman(true_mw, pred_mw) > 0.99
    assert float(np.mean(np.abs(true_mw - pred_mw))) < 15.0


def test_chemberta1_zinc_bpe_and_mlm_parity():
    """Exact BPE tokenizer & MLM logit parity vs `seyonec/ChemBERTa-zinc-base-v1`."""
    repo = "seyonec/ChemBERTa-zinc-base-v1"
    smiles = [d[1] for d in FDA_DRUGS]

    hf_tok = transformers.AutoTokenizer.from_pretrained(repo)
    kb_tok = ChemBERTaTokenizer.from_pretrained(repo)
    assert kb_tok.mode == "bpe"

    hf_batch = hf_tok(smiles, padding=True, return_tensors="np")
    kb_batch = kb_tok(smiles, padding=True, return_tensors="np")
    np.testing.assert_array_equal(kb_batch["input_ids"], hf_batch["input_ids"])
    np.testing.assert_array_equal(kb_batch["attention_mask"], hf_batch["attention_mask"])

    pt_model = transformers.AutoModelForMaskedLM.from_pretrained(repo).eval()
    k_model = ChemBERTaForMaskedLM.from_hf(repo)

    with torch.no_grad():
        pt_logits = pt_model(
            input_ids=torch.tensor(hf_batch["input_ids"], dtype=torch.long),
            attention_mask=torch.tensor(hf_batch["attention_mask"], dtype=torch.long),
        ).logits.numpy()

    k_logits = ops.convert_to_numpy(
        k_model(
            {
                "input_ids": hf_batch["input_ids"].astype(np.int32),
                "attention_mask": hf_batch["attention_mask"].astype(np.int32),
            },
            training=False,
        )["logits"]
    )
    assert np.max(np.abs(pt_logits - k_logits)) < 1e-4


def test_sequence_classification_parity_against_pytorch_roberta():
    """Exact parity for ChemBERTaForSequenceClassification vs HF RobertaForSequenceClassification."""
    hf_cfg = transformers.RobertaConfig(
        vocab_size=128,
        hidden_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=96,
        max_position_embeddings=64,
        type_vocab_size=1,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        num_labels=3,
        pad_token_id=1,
    )
    torch.manual_seed(0)
    pt_clf = transformers.RobertaForSequenceClassification(hf_cfg).eval()

    k_cfg = ChemBERTaConfig.from_hf(hf_cfg)
    k_clf = ChemBERTaForSequenceClassification(k_cfg)
    dummy = {
        "input_ids": np.zeros((1, 4), dtype=np.int32),
        "attention_mask": np.ones((1, 4), dtype=np.int32),
    }
    k_clf(dummy, training=False)
    convert_chemberta_weights_from_hf(pt_clf.state_dict(), k_clf)

    input_ids = np.array([[0, 12, 24, 35, 2, 1, 1], [0, 7, 19, 44, 55, 61, 2]], dtype=np.int32)
    attention_mask = np.array([[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1]], dtype=np.int32)

    with torch.no_grad():
        pt_logits = pt_clf(
            input_ids=torch.tensor(input_ids, dtype=torch.long),
            attention_mask=torch.tensor(attention_mask, dtype=torch.long),
        ).logits.numpy()

    k_logits = ops.convert_to_numpy(
        k_clf({"input_ids": input_ids, "attention_mask": attention_mask}, training=False)["logits"]
    )
    assert np.max(np.abs(pt_logits - k_logits)) < 1e-5
