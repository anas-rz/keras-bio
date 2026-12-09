"""Quickstart: keras-bio Hub API (pull/push/pretrained=True) & multi-backend LoRA fine-tuning.

Demonstrates:
1. Inspecting default pretrained presets hosted under `anasrz/keras-bio-*`.
2. Saving a pretrained checkpoint (`save_pretrained`) and loading it via
   `Model(pretrained=...)`, `Model.from_pretrained(...)`, and `keras_bio.hub.pull(...)`.
3. Seamless backbone-to-task-head loading (`ESM2ForMaskedLM` -> `ESM2ForSequenceClassification`).
4. Multi-backend native Keras 3 LoRA fine-tuning (`enable_lora`), compact adapter
   saving/reloading (`adapter_only=True`), and zero-overhead `merge_lora()`.

To pull real pretrained weights from Hugging Face (`anasrz/keras-bio-*`) or push
your fine-tuned model/LoRA adapter to your own Hugging Face repo:

    model = ESM2ForSequenceClassification(num_labels=2, pretrained=True)
    model.enable_lora(rank=8, alpha=16, modules_to_save=["classifier"])
    # ... train with model.fit(...) ...
    model.push_to_hub("your-username/my-esm2-lora", adapter_only=True)
"""

import os
import tempfile

import keras
from keras import ops
import numpy as np

import keras_bio
from keras_bio.protein.esm2 import (
    ESM2Config,
    ESM2ForMaskedLM,
    ESM2ForSequenceClassification,
)


def main():
    print(f"Running Hub + LoRA quickstart on backend: {keras.backend.backend()}")

    presets = keras_bio.list_presets()
    print(f"Registered pretrained presets ({len(presets)}), default namespace: {keras_bio.hub.get_hf_namespace()}")
    for key in ("esm2_t6_8m", "ligandmpnn_v_32_010_25", "chemberta_77m_mlm", "geneformer_v1_10m"):
        print(f"  {key:24s} -> {presets[key]}")

    # Use a compact ESM-2 config so the quickstart runs offline in < 2 seconds
    cfg = ESM2Config(
        vocab_size=33,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    rng = np.random.default_rng(42)
    x_ids = rng.integers(4, 24, size=(4, 10), dtype=np.int32)
    x_mask = np.ones((4, 10), dtype=np.int32)
    y = rng.integers(0, 2, size=(4,), dtype=np.int32)

    with tempfile.TemporaryDirectory() as tmpdir:
        base_dir = os.path.join(tmpdir, "base_esm2_mlm")
        adapter_dir = os.path.join(tmpdir, "esm2_classifier_lora")

        # 1. Save a base MLM checkpoint (same layout stored on anasrz/keras-bio-*)
        base_mlm = ESM2ForMaskedLM(cfg)
        base_mlm.save_pretrained(base_dir, repo_id="anasrz/keras-bio-esm2-tiny")

        # 2. Load base backbone into a 2-class classifier via `pretrained=...`
        clf = ESM2ForSequenceClassification(num_labels=2, pretrained=base_dir)

        # 3. Enable multi-backend LoRA on attention projections + keep classifier head trainable
        stats = clf.enable_lora(rank=4, alpha=8.0, target_modules="attention", modules_to_save=("classifier",))
        print(
            f"LoRA enabled on {len(stats['matched_layers'])} layers | "
            f"trainable={stats['trainable_params']:,} / {stats['total_params']:,} "
            f"({stats['trainable_pct']:.1f}%)"
        )

        # 4. Run 2 epochs of fine-tuning
        inp_ids = keras.Input(shape=(10,), dtype="int32", name="input_ids")
        inp_mask = keras.Input(shape=(10,), dtype="int32", name="attention_mask")
        train_model = keras.Model(
            {"input_ids": inp_ids, "attention_mask": inp_mask},
            clf({"input_ids": inp_ids, "attention_mask": inp_mask})["logits"],
        )
        train_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-2),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        )
        train_model.fit({"input_ids": x_ids, "attention_mask": x_mask}, y, batch_size=2, epochs=2, verbose=0)

        # 5. Save ONLY the compact LoRA adapter + classifier head
        clf.save_pretrained(adapter_dir, adapter_only=True, base_model_id=base_dir)
        base_kb = os.path.getsize(os.path.join(base_dir, "model.weights.h5")) / 1024
        adapter_kb = os.path.getsize(os.path.join(adapter_dir, "adapter.weights.h5")) / 1024
        print(f"Checkpoint size: full={base_kb:.1f} KB vs LoRA adapter={adapter_kb:.1f} KB")

        # 6. Pull adapter back in 1 line (auto-loads base + applies LoRA) & verify exact parity
        pulled = keras_bio.pull(adapter_dir)
        logits_orig = ops.convert_to_numpy(clf({"input_ids": x_ids, "attention_mask": x_mask}, training=False)["logits"])
        logits_pull = ops.convert_to_numpy(pulled({"input_ids": x_ids, "attention_mask": x_mask}, training=False)["logits"])
        print(f"Pulled adapter max diff: {np.max(np.abs(logits_orig - logits_pull)):.2e}")

        # 7. Merge LoRA into base kernels for zero-overhead inference
        n_merged = clf.merge_lora()
        logits_merged = ops.convert_to_numpy(clf({"input_ids": x_ids, "attention_mask": x_mask}, training=False)["logits"])
        print(f"Merged {n_merged} LoRA layers | max diff vs unmerged: {np.max(np.abs(logits_orig - logits_merged)):.2e}")


if __name__ == "__main__":
    main()
