"""Multi-backend tests for keras_bio.hub (pull/push/pretrained=True) and keras_bio.peft (LoRA)."""

import json
import os
import sys
import types

import keras
from keras import ops
import numpy as np
import pytest

import keras_bio
from keras_bio.design.ligand_mpnn import LigandMPNNConfig, LigandMPNNModel
from keras_bio.hub import (
    DEFAULT_HF_NAMESPACE,
    PRETRAINED_REGISTRY,
    from_pretrained,
    get_hf_namespace,
    list_presets,
    pull,
    push_to_hub,
    resolve_repo_id,
)
from keras_bio.molecules.chemberta import (
    ChemBERTaConfig,
    ChemBERTaForMaskedLM,
    ChemBERTaForSequenceClassification,
)
from keras_bio.peft import LoraConfig, has_active_lora
from keras_bio.protein.esm2 import (
    ESM2Config,
    ESM2ForMaskedLM,
    ESM2ForSequenceClassification,
    ESM2Model,
)


def _tiny_esm2_config() -> ESM2Config:
    return ESM2Config(
        vocab_size=33,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )


def _tiny_chemberta_config() -> ChemBERTaConfig:
    return ChemBERTaConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=32,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )


def test_registry_and_anasrz_namespace(monkeypatch):
    """Default namespace is `anasrz`, presets resolve cleanly, and env override works."""
    assert DEFAULT_HF_NAMESPACE == "anasrz"
    assert get_hf_namespace() == "anasrz"
    assert resolve_repo_id("esm2_t6_8m") == "anasrz/keras-bio-esm2-t6-8m"
    assert resolve_repo_id("esm2_t6_8M_UR50D") == "anasrz/keras-bio-esm2-t6-8m"
    assert resolve_repo_id("ligandmpnn_v_32_010_25") == "anasrz/keras-bio-ligandmpnn-v-32-010-25"
    assert resolve_repo_id("alice/custom-repo") == "alice/custom-repo"

    presets = list_presets()
    assert len(presets) == len(PRETRAINED_REGISTRY)
    assert all(repo.startswith("anasrz/") for repo in presets.values())

    monkeypatch.setenv("KERAS_BIO_HF_NAMESPACE", "my_bio_org")
    assert get_hf_namespace() == "my_bio_org"
    assert resolve_repo_id("scgpt_human") == "my_bio_org/keras-bio-scgpt-human"


def test_save_and_pull_pretrained_roundtrip_and_backbone_transfer(tmp_path):
    """Tests save_pretrained -> from_pretrained, hub.pull, pretrained=dir, and backbone -> head transfer."""
    cfg = _tiny_esm2_config()
    mlm = ESM2ForMaskedLM(cfg)
    input_ids = np.array([[0, 5, 6, 7, 8, 2], [0, 9, 10, 11, 2, 1]], dtype=np.int32)
    attn_mask = np.array([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0]], dtype=np.int32)
    ref_logits = ops.convert_to_numpy(
        mlm({"input_ids": input_ids, "attention_mask": attn_mask}, training=False)["logits"]
    )
    ref_hidden = ops.convert_to_numpy(
        mlm.esm({"input_ids": input_ids, "attention_mask": attn_mask}, training=False)[
            "last_hidden_state"
        ]
    )

    save_dir = str(tmp_path / "esm2_mlm_ckpt")
    mlm.save_pretrained(save_dir, repo_id="anasrz/keras-bio-esm2-tiny")
    assert os.path.isfile(os.path.join(save_dir, "config.json"))
    assert os.path.isfile(os.path.join(save_dir, "model.weights.h5"))
    assert os.path.isfile(os.path.join(save_dir, "README.md"))

    # 1. Exact class reload via .from_pretrained(...)
    reloaded_cls = ESM2ForMaskedLM.from_pretrained(save_dir)
    out1 = ops.convert_to_numpy(
        reloaded_cls({"input_ids": input_ids, "attention_mask": attn_mask}, training=False)[
            "logits"
        ]
    )
    np.testing.assert_allclose(ref_logits, out1, atol=1e-6)

    # 2. Auto class inference via keras_bio.hub.pull(...) (no class import needed!)
    reloaded_pull = pull(save_dir)
    assert isinstance(reloaded_pull, ESM2ForMaskedLM)
    out2 = ops.convert_to_numpy(
        reloaded_pull({"input_ids": input_ids, "attention_mask": attn_mask}, training=False)[
            "logits"
        ]
    )
    np.testing.assert_allclose(ref_logits, out2, atol=1e-6)

    # 3. Constructor `pretrained=...`
    reloaded_ctor = ESM2ForMaskedLM(pretrained=save_dir)
    out3 = ops.convert_to_numpy(
        reloaded_ctor({"input_ids": input_ids, "attention_mask": attn_mask}, training=False)[
            "logits"
        ]
    )
    np.testing.assert_allclose(ref_logits, out3, atol=1e-6)

    # 4. Seamless backbone-to-task-head transfer: MLM weights -> SequenceClassification(num_labels=4)
    clf = ESM2ForSequenceClassification(num_labels=4, pretrained=save_dir)
    clf_hidden = ops.convert_to_numpy(
        clf.esm({"input_ids": input_ids, "attention_mask": attn_mask}, training=False)[
            "last_hidden_state"
        ]
    )
    np.testing.assert_allclose(ref_hidden, clf_hidden, atol=1e-6)
    clf_logits = ops.convert_to_numpy(
        clf({"input_ids": input_ids, "attention_mask": attn_mask}, training=False)["logits"]
    )
    assert clf_logits.shape == (2, 4)

    # 5. Seamless MLM weights -> bare ESM2Model backbone
    bare = ESM2Model(pretrained=save_dir)
    bare_hidden = ops.convert_to_numpy(
        bare({"input_ids": input_ids, "attention_mask": attn_mask}, training=False)[
            "last_hidden_state"
        ]
    )
    np.testing.assert_allclose(ref_hidden, bare_hidden, atol=1e-6)


def test_lora_finetune_adapter_save_pull_and_merge(tmp_path):
    """Full end-to-end LoRA fine-tuning, adapter-only save/pull, and merge_lora across all backends."""
    # Save a base ChemBERTa MLM checkpoint locally (simulating anasrz/keras-bio-chemberta-77m-mlm)
    base_dir = str(tmp_path / "base_chemberta")
    base_mlm = ChemBERTaForMaskedLM(_tiny_chemberta_config())
    base_mlm.save_pretrained(base_dir, repo_id="anasrz/keras-bio-chemberta-tiny")

    # Load into sequence classifier (3 classes) & enable LoRA + trainable classification head
    clf = ChemBERTaForSequenceClassification(num_labels=3, pretrained=base_dir)
    stats = clf.enable_lora(
        rank=4,
        alpha=8.0,
        target_modules="attention",
        modules_to_save=("classifier",),
    )
    assert has_active_lora(clf)
    assert len(stats["matched_layers"]) > 0
    assert stats["trainable_params"] < stats["total_params"]
    assert stats["trainable_pct"] < 50.0

    # Grab the first LoRA-enabled Dense layer to verify frozen base kernel + updated LoRA B
    from keras_bio.peft import iter_model_layers

    lora_dense = next(
        layer
        for _, layer in iter_model_layers(clf)
        if getattr(layer, "lora_enabled", False)
    )
    base_q_before = ops.convert_to_numpy(lora_dense._kernel).copy()

    # Train for 2 steps with standard Keras compile + fit (verifies TF/Torch/JAX grad flow!)
    rng = np.random.default_rng(7)
    x_ids = rng.integers(3, 50, size=(8, 12), dtype=np.int32)
    x_mask = np.ones((8, 12), dtype=np.int32)
    y = rng.integers(0, 3, size=(8,), dtype=np.int32)

    inp_ids = keras.Input(shape=(12,), dtype="int32", name="input_ids")
    inp_mask = keras.Input(shape=(12,), dtype="int32", name="attention_mask")
    logits_out = clf({"input_ids": inp_ids, "attention_mask": inp_mask})["logits"]
    train_model = keras.Model({"input_ids": inp_ids, "attention_mask": inp_mask}, logits_out)
    train_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-2),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    )
    train_model.fit({"input_ids": x_ids, "attention_mask": x_mask}, y, batch_size=4, epochs=2, verbose=0)

    # Base frozen kernel must be 100% untouched; LoRA B must have non-zero updates
    base_q_after = ops.convert_to_numpy(lora_dense._kernel)
    lora_b_after = ops.convert_to_numpy(lora_dense.lora_kernel_b)
    np.testing.assert_allclose(base_q_before, base_q_after, atol=0.0)
    assert float(np.max(np.abs(lora_b_after))) > 1e-5

    tuned_logits = ops.convert_to_numpy(
        clf({"input_ids": x_ids, "attention_mask": x_mask}, training=False)["logits"]
    )

    # Save adapter-only checkpoint (compact!) and reload via hub.pull (auto-loads base + adapter!)
    adapter_dir = str(tmp_path / "alice_chemberta_lora")
    clf.save_pretrained(adapter_dir, adapter_only=True, base_model_id=base_dir)
    assert os.path.isfile(os.path.join(adapter_dir, "adapter_config.json"))
    assert os.path.isfile(os.path.join(adapter_dir, "adapter.weights.h5"))
    assert not os.path.isfile(os.path.join(adapter_dir, "model.weights.h5"))

    # Reload via hub.pull (auto-resolves base_dir + attaches LoRA + classifier head)
    pulled_lora = pull(adapter_dir)
    assert isinstance(pulled_lora, ChemBERTaForSequenceClassification)
    assert has_active_lora(pulled_lora)
    pulled_logits = ops.convert_to_numpy(
        pulled_lora({"input_ids": x_ids, "attention_mask": x_mask}, training=False)["logits"]
    )
    np.testing.assert_allclose(tuned_logits, pulled_logits, atol=1e-5)

    # Reload via constructor `pretrained=adapter_dir`
    ctor_lora = ChemBERTaForSequenceClassification(pretrained=adapter_dir)
    ctor_logits = ops.convert_to_numpy(
        ctor_lora({"input_ids": x_ids, "attention_mask": x_mask}, training=False)["logits"]
    )
    np.testing.assert_allclose(tuned_logits, ctor_logits, atol=1e-5)

    # Merge LoRA permanently -> outputs must stay identical (`atol=1e-5`), zero active LoRA
    merged_count = clf.merge_lora()
    assert merged_count == len(stats["matched_layers"])
    assert not has_active_lora(clf)
    merged_logits = ops.convert_to_numpy(
        clf({"input_ids": x_ids, "attention_mask": x_mask}, training=False)["logits"]
    )
    np.testing.assert_allclose(tuned_logits, merged_logits, atol=1e-5)

    # Save merged full model and verify standalone reload
    merged_dir = str(tmp_path / "merged_chemberta")
    clf.save_pretrained(merged_dir)
    reloaded_merged = from_pretrained(merged_dir)
    assert not has_active_lora(reloaded_merged)
    reloaded_merged_logits = ops.convert_to_numpy(
        reloaded_merged({"input_ids": x_ids, "attention_mask": x_mask}, training=False)["logits"]
    )
    np.testing.assert_allclose(tuned_logits, reloaded_merged_logits, atol=1e-5)


def test_ligand_mpnn_hub_and_lora_and_mocked_push_to_hub(tmp_path, monkeypatch):
    """Tests LigandMPNN LoRA + save/pull + mocked `push_to_hub` for both `anasrz` and community repos."""
    cfg = LigandMPNNConfig(
        hidden_dim=32,
        node_features=32,
        edge_features=32,
        num_encoder_layers=2,
        num_decoder_layers=2,
        num_context_layers=2,
        k_neighbors=6,
        atom_context_num=4,
        dropout=0.0,
    )
    model = LigandMPNNModel(cfg)
    model.build()
    stats = model.enable_lora(rank=4, alpha=8.0, target_modules="attention")
    assert stats["trainable_params"] > 0
    assert stats["trainable_pct"] < 30.0

    # Mock `huggingface_hub.HfApi` so push_to_hub is thoroughly verified offline
    uploaded_records = []

    class _FakeHfApi:
        def __init__(self, token=None):
            self.token = token

        def create_repo(self, repo_id, repo_type="model", private=False, exist_ok=True):
            uploaded_records.append(("create_repo", repo_id, private))

        def upload_folder(
            self, folder_path, repo_id, repo_type="model", path_in_repo=None,
            commit_message=None, revision=None,
        ):
            files = sorted(os.listdir(folder_path))
            uploaded_records.append(("upload_folder", repo_id, files))

    fake_hf_mod = types.ModuleType("huggingface_hub")
    fake_hf_mod.HfApi = _FakeHfApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_mod)

    # 1. Push LoRA adapter to a community user's repo
    url_adapter = model.push_to_hub("alice/ligandmpnn-enzyme-lora", adapter_only=True, private=True)
    assert url_adapter == "https://huggingface.co/alice/ligandmpnn-enzyme-lora"
    assert uploaded_records[0] == ("create_repo", "alice/ligandmpnn-enzyme-lora", True)
    assert set(uploaded_records[1][2]) == {"README.md", "adapter.weights.h5", "adapter_config.json"}

    # 2. Push bare repo name -> automatically uses default namespace `anasrz`
    url_full = push_to_hub(model, "keras-bio-ligandmpnn-test")
    assert url_full == "https://huggingface.co/anasrz/keras-bio-ligandmpnn-test"
    assert uploaded_records[2] == ("create_repo", "anasrz/keras-bio-ligandmpnn-test", False)
    assert set(uploaded_records[3][2]) == {"README.md", "config.json", "model.weights.h5"}
