"""Numerical parity & PBMC biological sanity tests vs official `ctheodoris/Geneformer`."""

import numpy as np
import pytest
from keras import ops

from keras_bio.singlecell.geneformer import (
    GeneformerConfig,
    GeneformerForMaskedLM,
    GeneformerForSequenceClassification,
    GeneformerForTokenClassification,
    GeneformerTokenizer,
    convert_geneformer_weights_from_hf,
)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

# Real human PBMC lineage markers + ubiquitous housekeeping genes
PBMC_GENES = [
    "CD3D", "CD3E", "CD3G", "IL7R", "TRAC", "LCK", "CD2", "MALAT1",
    "MS4A1", "CD79A", "CD79B", "HLA-DRA", "CD74", "BANK1", "CD19",
    "LYZ", "S100A8", "S100A9", "CST3", "FCN1", "CD14", "TYROBP",
    "GAPDH", "ACTB", "B2M", "RPL10", "RPS18",
]
PBMC_COUNTS = np.array(
    [
        [90, 85, 60, 75, 80, 50, 55, 200, 0, 0, 0, 5, 5, 0, 0, 0, 0, 0, 2, 0, 0, 0, 120, 110, 95, 80, 75],
        [80, 95, 55, 70, 85, 45, 60, 190, 0, 0, 0, 4, 4, 0, 0, 0, 0, 0, 1, 0, 0, 0, 115, 105, 90, 85, 70],
        [0, 0, 0, 2, 0, 0, 0, 180, 95, 90, 85, 110, 120, 65, 60, 0, 0, 0, 3, 0, 0, 0, 110, 100, 95, 80, 75],
        [0, 0, 0, 0, 0, 0, 0, 170, 0, 0, 0, 40, 45, 0, 0, 150, 130, 125, 90, 80, 70, 75, 115, 105, 90, 85, 75],
    ],
    dtype=np.float32,
)


def test_geneformer_v1_10m_pretrained_parity_and_pbmc_biology():
    """Exact parity vs official `ctheodoris/Geneformer` (`Geneformer-V1-10M`) + PBMC tests."""
    tok = GeneformerTokenizer.from_pretrained("ctheodoris/Geneformer", model_version="V1")
    batch = tok(PBMC_COUNTS, PBMC_GENES, padding=True, return_tensors="np")

    pt_mlm = transformers.BertForMaskedLM.from_pretrained(
        "ctheodoris/Geneformer", subfolder="Geneformer-V1-10M"
    ).eval()
    k_mlm = GeneformerForMaskedLM.from_hf(
        "ctheodoris/Geneformer", subfolder="Geneformer-V1-10M"
    )

    with torch.no_grad():
        pt_out = pt_mlm(
            input_ids=torch.tensor(batch["input_ids"], dtype=torch.long),
            attention_mask=torch.tensor(batch["attention_mask"], dtype=torch.long),
            output_hidden_states=True,
        )
        pt_hidden = pt_out.hidden_states[-1].numpy()
        pt_logits = pt_out.logits.numpy()

    k_out = k_mlm(batch, training=False)
    k_hidden = ops.convert_to_numpy(k_out["last_hidden_state"])
    k_logits = ops.convert_to_numpy(k_out["logits"])

    assert np.max(np.abs(pt_hidden - k_hidden)) < 1e-4
    assert np.max(np.abs(pt_logits - k_logits)) < 2e-4

    # Biological sanity: same-lineage T cells cluster tighter than T vs B/Monocyte
    emb = ops.convert_to_numpy(
        k_mlm.bert.embed_cells(batch, layer_index=-2, pooling="mean", normalize=True)
    )
    sim_t_t = float(emb[0] @ emb[1])
    sim_t_b = float(emb[0] @ emb[2])
    sim_t_mono = float(emb[0] @ emb[3])
    assert sim_t_t > sim_t_b + 0.15
    assert sim_t_t > sim_t_mono + 0.15

    # In-silico T-cell receptor knockout shifts T cells strongly, leaves B/Mono unchanged
    cell_lists = [tok.encode_cell(PBMC_COUNTS[i], PBMC_GENES) for i in range(4)]
    pert = k_mlm.bert.in_silico_perturbation(
        cell_lists, tok, delete_genes=["CD3D", "CD3E", "TRAC"]
    )
    assert pert["cosine_shift"][0] > 0.01
    assert pert["cosine_shift"][1] > 0.01
    assert pert["cosine_shift"][2] < 1e-5
    assert pert["cosine_shift"][3] < 1e-5


def test_geneformer_classification_heads_parity():
    """Exact parity vs HF BertForSequenceClassification & BertForTokenClassification."""
    hf_cfg = transformers.BertConfig(
        vocab_size=128,
        hidden_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=96,
        max_position_embeddings=64,
        hidden_act="relu",
        layer_norm_eps=1e-12,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        num_labels=4,
    )
    input_ids = np.array([[2, 10, 20, 30, 0, 0], [3, 11, 21, 31, 41, 51]], dtype=np.int32)
    mask = np.array([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=np.int32)

    for pt_cls, k_cls in [
        (transformers.BertForSequenceClassification, GeneformerForSequenceClassification),
        (transformers.BertForTokenClassification, GeneformerForTokenClassification),
    ]:
        torch.manual_seed(0)
        pt_m = pt_cls(hf_cfg).eval()
        k_m = k_cls(GeneformerConfig.from_hf(hf_cfg))
        k_m({"input_ids": input_ids, "attention_mask": mask}, training=False)
        convert_geneformer_weights_from_hf(pt_m.state_dict(), k_m)

        with torch.no_grad():
            pt_logits = pt_m(
                input_ids=torch.tensor(input_ids, dtype=torch.long),
                attention_mask=torch.tensor(mask, dtype=torch.long),
            ).logits.numpy()
        k_logits = ops.convert_to_numpy(
            k_m({"input_ids": input_ids, "attention_mask": mask}, training=False)["logits"]
        )
        assert np.max(np.abs(pt_logits - k_logits)) < 1e-5
