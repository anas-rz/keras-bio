#!/usr/bin/env python3
"""One-command publisher to convert & upload keras-bio pretrained weights to Hugging Face.

Converts official upstream PyTorch/HF checkpoints into native, backend-agnostic
Keras 3 checkpoints (`config.json`, `model.weights.h5`, `README.md`) and uploads
them to your Hugging Face namespace (default: `anasrz`).

Examples:
    # List all available presets and their target `anasrz/keras-bio-*` repos
    python scripts/publish_weights_to_hf.py --list

    # Dry-run locally (convert + verify roundtrip reload without uploading)
    python scripts/publish_weights_to_hf.py --presets esm2_t6_8m ligandmpnn_v_32_010_25 --dry-run

    # Publish selected presets to https://huggingface.co/anasrz/keras-bio-*
    huggingface-cli login
    python scripts/publish_weights_to_hf.py --presets esm2_t6_8m chemberta_77m_mlm ligandmpnn_v_32_010_25

    # Publish ALL registered presets to anasrz
    python scripts/publish_weights_to_hf.py --all
"""

import argparse
import os
import sys
import tempfile

from keras import ops
import numpy as np

from keras_bio.hub import (
    PRETRAINED_REGISTRY,
    from_pretrained,
    get_hf_namespace,
    push_to_hub,
    save_pretrained,
)


def _load_upstream_model(preset: str):
    """Loads the upstream pretrained checkpoint into a Keras 3 model using keras-bio converters."""
    info = PRETRAINED_REGISTRY[preset]
    fam = info["family"]
    upstream = info["upstream"]

    if fam == "prot_t5":
        from keras_bio.protein.prot_t5 import ProtT5EncoderModel

        return ProtT5EncoderModel.from_hf(upstream)

    if fam == "esm2":
        from keras_bio.protein.esm2 import ESM2ForMaskedLM, load_esm2_from_hf

        return load_esm2_from_hf(ESM2ForMaskedLM, upstream)

    if fam == "progen2":
        from keras_bio.protein.progen2 import ProGen2ForCausalLM, load_progen2_from_hf

        return load_progen2_from_hf(ProGen2ForCausalLM, upstream)

    if fam == "dnabert":
        from keras_bio.dna.dnabert import DNABERTForMaskedLM, load_dnabert_from_hf

        return load_dnabert_from_hf(DNABERTForMaskedLM, upstream)

    if fam == "hyena":
        from keras_bio.dna.hyena import HyenaDNAForCausalLM, load_hyenadna_from_hf

        return load_hyenadna_from_hf(HyenaDNAForCausalLM, upstream)

    if fam == "esmfold":
        from keras_bio.structure.esmfold import load_esmfold_from_hf

        return load_esmfold_from_hf(upstream)

    if fam == "protein_mpnn":
        from keras_bio.design.protein_mpnn import load_protein_mpnn_from_pt

        return load_protein_mpnn_from_pt(preset)

    if fam == "ligand_mpnn":
        from keras_bio.design.ligand_mpnn import load_ligand_mpnn_from_pt

        return load_ligand_mpnn_from_pt(preset)

    if fam == "chemberta":
        from keras_bio.molecules.chemberta import (
            ChemBERTaForMaskedLM,
            ChemBERTaForMultiTaskRegression,
            load_chemberta_from_hf,
        )

        cls = (
            ChemBERTaForMultiTaskRegression
            if info["model_class"] == "ChemBERTaForMultiTaskRegression"
            else ChemBERTaForMaskedLM
        )
        return load_chemberta_from_hf(cls, upstream)

    if fam == "molformer":
        from keras_bio.molecules.molformer import (
            MolFormerForMaskedLM,
            load_molformer_from_hf,
        )

        return load_molformer_from_hf(MolFormerForMaskedLM, upstream)

    if fam == "geneformer":
        from keras_bio.singlecell.geneformer import (
            GeneformerForMaskedLM,
            load_geneformer_from_hf,
        )

        return load_geneformer_from_hf(GeneformerForMaskedLM, preset)

    if fam == "scgpt":
        from keras_bio.singlecell.scgpt import (
            ScGPTForExpressionPrediction,
            load_scgpt_from_hf,
        )

        return load_scgpt_from_hf(ScGPTForExpressionPrediction, upstream)

    raise ValueError(f"Unsupported family: {fam!r}")


def _verify_roundtrip(model, local_dir: str) -> None:
    """Reloads `local_dir` into a fresh model and verifies exact weight parity (`atol=1e-6`)."""
    reloaded = from_pretrained(local_dir)
    assert type(reloaded) is type(model), (
        f"Class mismatch on reload: {type(reloaded)} vs {type(model)}"
    )
    assert len(reloaded.weights) == len(model.weights), (
        f"Weight count mismatch: {len(reloaded.weights)} vs {len(model.weights)}"
    )
    max_diff = 0.0
    for w1, w2 in zip(model.weights, reloaded.weights):
        a1 = ops.convert_to_numpy(w1)
        a2 = ops.convert_to_numpy(w2)
        diff = float(np.max(np.abs(a1 - a2)))
        if diff > max_diff:
            max_diff = diff
    if max_diff > 1e-6:
        raise RuntimeError(f"Roundtrip weight mismatch: max_diff={max_diff:.3e}")
    print(f"  [OK] Roundtrip verified ({len(model.weights)} tensors, max_diff={max_diff:.2e})")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert and publish native Keras 3 weights to Hugging Face Hub."
    )
    parser.add_argument(
        "--namespace",
        default=get_hf_namespace(),
        help="Target Hugging Face username/org (default: anasrz).",
    )
    parser.add_argument(
        "--presets",
        nargs="+",
        default=None,
        help="Preset names to publish (see --list).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Publish all registered presets.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all registered presets and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Convert and verify locally without uploading to Hugging Face.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create target Hugging Face repos as private.",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Optional Hugging Face write token (defaults to HF_TOKEN / cached login).",
    )
    args = parser.parse_args()

    if args.list or (not args.presets and not args.all):
        print(f"Registered keras-bio presets (namespace='{args.namespace}'):\n")
        for preset, info in PRETRAINED_REGISTRY.items():
            repo_id = f"{args.namespace}/{info['repo_slug']}"
            print(
                f"  {preset:26s} -> {repo_id:44s} "
                f"[{info['license']}] (upstream: {info['upstream']})"
            )
        return 0

    targets = list(PRETRAINED_REGISTRY.keys()) if args.all else args.presets
    for p in targets:
        if p not in PRETRAINED_REGISTRY:
            print(f"ERROR: Unknown preset {p!r}. Run with --list to see valid names.", file=sys.stderr)
            return 1

    for preset in targets:
        info = PRETRAINED_REGISTRY[preset]
        repo_id = f"{args.namespace}/{info['repo_slug']}"
        print(f"\n=== [{preset}] -> {repo_id} ===")
        print(f"  Converting from upstream: {info['upstream']} ...")
        model = _load_upstream_model(preset)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_pretrained(
                model,
                tmpdir,
                repo_id=repo_id,
                license_name=info["license"],
                description=f"{info['description']} Converted from `{info['upstream']}` to native Keras 3.",
                extra_metadata={"preset": preset, "upstream_source": info["upstream"]},
            )
            _verify_roundtrip(model, tmpdir)

            if args.dry_run:
                size_mb = os.path.getsize(os.path.join(tmpdir, "model.weights.h5")) / (1024 * 1024)
                print(f"  [DRY-RUN] Skipping upload (model.weights.h5 = {size_mb:.2f} MB)")
            else:
                url = push_to_hub(
                    model,
                    repo_id,
                    private=args.private,
                    token=args.token,
                    license_name=info["license"],
                    description=f"{info['description']} Converted from `{info['upstream']}` to native Keras 3.",
                    extra_metadata={"preset": preset, "upstream_source": info["upstream"]},
                )
                print(f"  [UPLOADED] {url}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
