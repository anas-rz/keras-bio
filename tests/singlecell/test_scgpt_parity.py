"""Numerical parity & PBMC clustering tests vs official 51M `tdc/scGPT` (`scGPT_human`)."""

import numpy as np
import pytest
from keras import ops

from keras_bio.singlecell.scgpt import (
    ScGPTConfig,
    ScGPTForExpressionPrediction,
    ScGPTTokenizer,
    convert_scgpt_weights_from_pt,
)

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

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


def _build_pytorch_scgpt_ref(vocab_size=60697, d_model=512, nhead=8, d_hid=512, nlayers=12):
    import torch.nn as nn

    class RefScGPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.gene_encoder = nn.Module()
            self.gene_encoder.embedding = nn.Embedding(vocab_size, d_model)
            self.gene_encoder.enc_norm = nn.LayerNorm(d_model)
            self.value_encoder = nn.Module()
            self.value_encoder.linear1 = nn.Linear(1, d_model)
            self.value_encoder.linear2 = nn.Linear(d_model, d_model)
            self.value_encoder.norm = nn.LayerNorm(d_model)
            enc_layer = nn.TransformerEncoderLayer(
                d_model, nhead, d_hid, dropout=0.0, activation="relu", batch_first=True, norm_first=False
            )
            self.transformer = nn.TransformerEncoder(
                enc_layer, num_layers=nlayers, enable_nested_tensor=False
            )
            self.expr_decoder = nn.Module()
            self.expr_decoder.fc = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.LeakyReLU(),
                nn.Linear(d_model, d_model),
                nn.LeakyReLU(),
                nn.Linear(d_model, 1),
            )

        def forward(self, gene_ids, values, pad_mask):
            g = self.gene_encoder.enc_norm(self.gene_encoder.embedding(gene_ids))
            v = self.value_encoder.norm(
                self.value_encoder.linear2(
                    torch.relu(self.value_encoder.linear1(torch.clamp(values.unsqueeze(-1), max=512.0)))
                )
            )
            h = self.transformer(g + v, src_key_padding_mask=pad_mask)
            pred = self.expr_decoder.fc(h).squeeze(-1)
            return h, pred

    return RefScGPT().eval()


def test_scgpt_human_51m_pretrained_parity_and_pbmc_clustering():
    """Exact parity vs official 51M `tdc/scGPT` (`scGPT_human`) + PBMC cell clustering."""
    from huggingface_hub import hf_hub_download

    tok = ScGPTTokenizer.from_pretrained("kaichenxu/cape_scgpt")
    batch = tok(PBMC_COUNTS, PBMC_GENES, include_zero_genes=False, append_cls=True)

    sd = safetensors_torch.load_file(hf_hub_download("tdc/scGPT", "model.safetensors"))
    pt_model = _build_pytorch_scgpt_ref()
    pt_model.load_state_dict(sd, strict=True)

    k_model = ScGPTForExpressionPrediction.from_hf("tdc/scGPT")

    with torch.no_grad():
        pt_h, pt_pred = pt_model(
            torch.tensor(batch["gene_ids"], dtype=torch.long),
            torch.tensor(batch["values"], dtype=torch.float32),
            torch.tensor(batch["attention_mask"] == 0, dtype=torch.bool),
        )
        pt_h_np, pt_pred_np = pt_h.numpy(), pt_pred.numpy()

    k_out = k_model(batch, training=False)
    k_h_np = ops.convert_to_numpy(k_out["last_hidden_state"])
    k_pred_np = ops.convert_to_numpy(k_out["expr_pred"])

    assert np.max(np.abs(pt_h_np - k_h_np)) < 1e-4
    assert np.max(np.abs(pt_pred_np - k_pred_np)) < 1e-4

    # Biological PBMC clustering via L2-normalized CLS cell embeddings
    emb = ops.convert_to_numpy(k_model.scgpt.embed_cells(batch, normalize=True))
    sim_t_t = float(emb[0] @ emb[1])
    sim_t_b = float(emb[0] @ emb[2])
    sim_t_mono = float(emb[0] @ emb[3])
    assert sim_t_t > sim_t_b + 0.10
    assert sim_t_t > sim_t_mono + 0.10


def test_scgpt_bowang_wqkv_key_normalization_parity():
    """Verify weight converter handles original bowang-lab `encoder.`/`Wqkv.`/`decoder.` keys."""
    torch.manual_seed(0)
    pt_ref = _build_pytorch_scgpt_ref(vocab_size=32, d_model=32, nhead=4, d_hid=32, nlayers=2)

    # Rename keys to original bowang-lab FlashAttention checkpoint naming
    bowang_sd = {}
    for k, v in pt_ref.state_dict().items():
        nk = k.replace("gene_encoder.", "encoder.")
        nk = nk.replace("transformer.", "transformer_encoder.")
        nk = nk.replace("expr_decoder.", "decoder.")
        nk = nk.replace(".self_attn.in_proj_weight", ".self_attn.Wqkv.weight")
        nk = nk.replace(".self_attn.in_proj_bias", ".self_attn.Wqkv.bias")
        bowang_sd[nk] = v

    cfg = ScGPTConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        dropout=0.0,
    )
    k_model = ScGPTForExpressionPrediction(cfg)
    batch = {
        "gene_ids": np.array([[30, 1, 2, 3, 29], [30, 4, 5, 6, 7]], dtype=np.int32),
        "values": np.array([[0.0, 5.0, 9.0, 2.0, -2.0], [0.0, 1.0, 8.0, 4.0, 6.0]], dtype=np.float32),
        "attention_mask": np.array([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=np.int32),
    }
    k_model(batch, training=False)
    convert_scgpt_weights_from_pt(bowang_sd, k_model)

    with torch.no_grad():
        _, pt_pred = pt_ref(
            torch.tensor(batch["gene_ids"], dtype=torch.long),
            torch.tensor(batch["values"], dtype=torch.float32),
            torch.tensor(batch["attention_mask"] == 0, dtype=torch.bool),
        )
    k_pred = ops.convert_to_numpy(k_model(batch, training=False)["expr_pred"])
    assert np.max(np.abs(pt_pred.numpy() - k_pred)) < 1e-5
