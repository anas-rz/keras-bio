"""Numerical parity tests comparing Keras MolFormer against official IBM PyTorch checkpoints.

Verifies exact float32 parity on:
1. `ibm/MoLFormer-XL-both-10pct` tokenizer (100% exact token-ID match on real drugs)
2. `MolFormerModel` backbone (`last_hidden_state` & `pooler_output` < 1e-4)
3. `MolFormerForMaskedLM` (`logits` < 2e-4 + real Aspirin carbonyl recovery & PLL gap)
4. `MolFormerForSequenceClassification` (synthetic parity verifying 2-layer residual MLP)
"""

import numpy as np
import pytest
from keras import ops

from keras_bio.molecules.molformer import (
    MolFormerConfig,
    MolFormerForMaskedLM,
    MolFormerForSequenceClassification,
    MolFormerModel,
    MolFormerTokenizer,
    convert_molformer_weights_from_hf,
)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

REPO_ID = "ibm/MoLFormer-XL-both-10pct"

REAL_DRUG_SMILES = [
    "CCO",                                                        # Ethanol
    "c1ccccc1",                                                   # Benzene
    "CC(=O)Oc1ccccc1C(=O)O",                                      # Aspirin
    "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl",                             # Diclofenac
    "C[C@H](O)C(=O)[O-]",                                         # L-Lactate
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",                               # Caffeine
]


def test_molformer_xl_backbone_and_tokenizer_parity():
    """Exact tokenizer, hidden-state, and pooler parity vs `ibm/MoLFormer-XL-both-10pct`."""
    hf_tok = transformers.AutoTokenizer.from_pretrained(REPO_ID, trust_remote_code=True)
    kb_tok = MolFormerTokenizer()

    hf_batch = hf_tok(REAL_DRUG_SMILES, padding=True, return_tensors="np")
    kb_batch = kb_tok(REAL_DRUG_SMILES, padding=True, return_tensors="np")
    np.testing.assert_array_equal(kb_batch["input_ids"], hf_batch["input_ids"])
    np.testing.assert_array_equal(kb_batch["attention_mask"], hf_batch["attention_mask"])

    pt_model = transformers.AutoModel.from_pretrained(
        REPO_ID, trust_remote_code=True, deterministic_eval=True
    ).eval()
    k_model = MolFormerModel.from_hf(REPO_ID, deterministic_eval=True)

    with torch.no_grad():
        pt_out = pt_model(
            input_ids=torch.tensor(hf_batch["input_ids"], dtype=torch.long),
            attention_mask=torch.tensor(hf_batch["attention_mask"], dtype=torch.long),
        )
        pt_hidden = pt_out.last_hidden_state.numpy()
        pt_pooler = pt_out.pooler_output.numpy()

    k_out = k_model(
        {
            "input_ids": hf_batch["input_ids"].astype(np.int32),
            "attention_mask": hf_batch["attention_mask"].astype(np.int32),
        },
        training=False,
    )
    k_hidden = ops.convert_to_numpy(k_out["last_hidden_state"])
    k_pooler = ops.convert_to_numpy(k_out["pooler_output"])

    assert np.max(np.abs(pt_hidden - k_hidden)) < 1e-4
    assert np.max(np.abs(pt_pooler - k_pooler)) < 1e-4


def test_molformer_xl_masked_lm_parity_and_drug_infill():
    """Exact MLM logit parity + Aspirin carbonyl infill & PLL sanity check."""
    kb_tok = MolFormerTokenizer()
    batch = kb_tok(REAL_DRUG_SMILES, padding=True, return_tensors="np")

    pt_mlm = transformers.AutoModelForMaskedLM.from_pretrained(
        REPO_ID, trust_remote_code=True, deterministic_eval=True
    ).eval()
    k_mlm = MolFormerForMaskedLM.from_hf(REPO_ID, deterministic_eval=True)

    with torch.no_grad():
        pt_logits = pt_mlm(
            input_ids=torch.tensor(batch["input_ids"], dtype=torch.long),
            attention_mask=torch.tensor(batch["attention_mask"], dtype=torch.long),
        ).logits.numpy()

    k_logits = ops.convert_to_numpy(
        k_mlm(
            {
                "input_ids": batch["input_ids"].astype(np.int32),
                "attention_mask": batch["attention_mask"].astype(np.int32),
            },
            training=False,
        )["logits"]
    )
    assert np.max(np.abs(pt_logits - k_logits)) < 2e-4

    # Aspirin carbonyl oxygen recovery
    preds = k_mlm.predict_masked("CC(=<mask>)Oc1ccccc1C(=O)O", tokenizer=kb_tok, top_k=3)
    assert preds[0][0][0] == "O"
    assert preds[0][0][1] > 0.90

    # Valid drug vs chemically invalid SMILES PLL
    aspirin_pll = k_mlm.score_smiles("CC(=O)Oc1ccccc1C(=O)O", tokenizer=kb_tok)
    gibberish_pll = k_mlm.score_smiles(")))))))(((((=====", tokenizer=kb_tok)
    assert aspirin_pll > gibberish_pll + 3.0


def test_molformer_sequence_classification_parity():
    """Exact parity for MolFormerForSequenceClassification (2-layer residual MLP)."""
    hf_cfg = transformers.AutoConfig.from_pretrained(REPO_ID, trust_remote_code=True)
    hf_cfg.vocab_size = 64
    hf_cfg.hidden_size = 32
    hf_cfg.num_hidden_layers = 2
    hf_cfg.num_attention_heads = 4
    hf_cfg.intermediate_size = 32
    hf_cfg.num_random_features = 8
    hf_cfg.num_labels = 3
    hf_cfg.deterministic_eval = True
    hf_cfg.hidden_dropout_prob = 0.0
    hf_cfg.embedding_dropout_prob = 0.0

    torch.manual_seed(0)
    pt_clf = transformers.AutoModelForSequenceClassification.from_config(
        hf_cfg, trust_remote_code=True
    ).eval()

    k_cfg = MolFormerConfig.from_hf(hf_cfg)
    k_clf = MolFormerForSequenceClassification(k_cfg)
    dummy = {
        "input_ids": np.zeros((1, 4), dtype=np.int32),
        "attention_mask": np.ones((1, 4), dtype=np.int32),
    }
    k_clf(dummy, training=False)
    convert_molformer_weights_from_hf(pt_clf.state_dict(), k_clf)

    input_ids = np.array([[0, 4, 9, 12, 1, 2, 2], [0, 5, 8, 10, 15, 20, 1]], dtype=np.int32)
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
