#!/usr/bin/env python3
"""One-command script to convert and upload ALL keras-bio pretrained weights to Hugging Face.

Converts official upstream PyTorch/HF checkpoints into native, backend-agnostic
Keras 3 checkpoints (`config.json`, `model.weights.h5`, `README.md`), verifies
exact `atol=1e-6` roundtrip reload, and uploads them to your Hugging Face
namespace (default: `anasrz`).

Quickstart:
    # 1. Authenticate once with a Hugging Face Write token
    huggingface-cli login
    #    (or export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxx)

    # 2. Preview all 22 presets & their target repos
    python scripts/publish_weights_to_hf.py --list

    # 3. Upload ALL 22 presets to https://huggingface.co/anasrz/keras-bio-*
    #    (automatically skips already-uploaded repos so interrupted runs resume cleanly)
    python scripts/publish_weights_to_hf.py --all

    # 4. Or upload specific presets / families
    python scripts/publish_weights_to_hf.py --presets esm2_t6_8m ligandmpnn_v_32_010_25
    python scripts/publish_weights_to_hf.py --family molecules

    # 5. Dry-run locally without uploading
    python scripts/publish_weights_to_hf.py --presets esm2_t6_8m --dry-run
"""

import argparse
import gc
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import List, Tuple

from keras import ops
import numpy as np

from keras_bio.hub import (
    PRETRAINED_REGISTRY,
    from_pretrained,
    get_hf_namespace,
    push_to_hub,
    save_pretrained,
)

# Order smallest-to-largest so fast checkpoints upload first during `--all` runs
_RECOMMENDED_UPLOAD_ORDER = [
    "hyenadna_tiny_1k",
    "v_48_020",
    "s_48_020",
    "ligandmpnn_v_32_010_25",
    "ligandmpnn_v_32_020_25",
    "chemberta_77m_mlm",
    "chemberta_77m_mtr",
    "esm2_t6_8m",
    "hyenadna_small_32k",
    "geneformer_v1_10m",
    "esm2_t12_35m",
    "chemberta_zinc_base_v1",
    "molformer_xl_both_10pct",
    "scgpt_human",
    "dnabert_3",
    "dnabert_6",
    "esm2_t30_150m",
    "progen2_small",
    "esm2_t33_650m",
    "progen2_medium",
    "prot_t5_xl_uniref50",
    "esmfold_v1",
]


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

        if ":" in upstream:
            hf_id, subfolder = upstream.split(":", 1)
        else:
            hf_id, subfolder = upstream, None
        return load_geneformer_from_hf(
            GeneformerForMaskedLM, hf_id=hf_id, subfolder=subfolder
        )

    if fam == "scgpt":
        from keras_bio.singlecell.scgpt import (
            ScGPTForExpressionPrediction,
            load_scgpt_from_hf,
        )

        return load_scgpt_from_hf(ScGPTForExpressionPrediction, hf_id=upstream)

    raise ValueError(f"Unsupported family: {fam!r}")


def _verify_roundtrip(model, local_dir: str) -> None:
    """Reloads `local_dir` into a fresh model and verifies exact weight parity (`atol=1e-6`)."""
    reloaded = from_pretrained(local_dir)
    if type(reloaded) is not type(model):
        raise RuntimeError(
            f"Class mismatch on reload: {type(reloaded)} vs {type(model)}"
        )
    if len(reloaded.weights) != len(model.weights):
        raise RuntimeError(
            f"Weight count mismatch: {len(reloaded.weights)} vs {len(model.weights)}"
        )
    max_diff = 0.0
    for w1, w2 in zip(model.weights, reloaded.weights):
        diff = float(np.max(np.abs(ops.convert_to_numpy(w1) - ops.convert_to_numpy(w2))))
        if diff > max_diff:
            max_diff = diff
    if max_diff > 1e-6:
        raise RuntimeError(f"Roundtrip weight mismatch: max_diff={max_diff:.3e}")
    print(f"  [OK] Roundtrip verified ({len(model.weights)} tensors, max_diff={max_diff:.2e})")


def _remote_weights_exist(repo_id: str, token: str | None) -> bool:
    """Returns True if `model.weights.h5` is already present in `repo_id` on Hugging Face."""
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        return bool(api.file_exists(repo_id=repo_id, filename="model.weights.h5", repo_type="model"))
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert and upload native Keras 3 weights to Hugging Face Hub."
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
        help="Specific preset names to upload (see --list).",
    )
    parser.add_argument(
        "--family",
        default=None,
        help="Upload all presets in one family (e.g. esm2, chemberta, ligand_mpnn, geneformer).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Upload all 22 registered presets (smallest to largest).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all registered presets and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Convert and verify roundtrip locally without uploading.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-upload even if `model.weights.h5` already exists on Hugging Face.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately on the first error instead of continuing remaining presets.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create target Hugging Face repos as private.",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Hugging Face Write token (defaults to HF_TOKEN env var or `huggingface-cli login`).",
    )
    parser.add_argument(
        "--cleanup-cache",
        action="store_true",
        help="Run each preset in an isolated subprocess with a temporary HF download cache "
        "(guarantees full RAM & disk reclamation between models).",
    )
    parser.add_argument(
        "--_worker",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    ordered_all = [p for p in _RECOMMENDED_UPLOAD_ORDER if p in PRETRAINED_REGISTRY]
    for p in PRETRAINED_REGISTRY:
        if p not in ordered_all:
            ordered_all.append(p)

    if args.list or (not args.presets and not args.all and not args.family):
        print(f"Registered keras-bio presets (namespace='{args.namespace}', total={len(ordered_all)}):\n")
        for idx, preset in enumerate(ordered_all, 1):
            info = PRETRAINED_REGISTRY[preset]
            repo_id = f"{args.namespace}/{info['repo_slug']}"
            print(
                f"  {idx:2d}. {preset:25s} -> {repo_id:43s} "
                f"[{info['license']:12s}] ({info['upstream']})"
            )
        return 0

    if args.all:
        targets = ordered_all
    elif args.family:
        targets = [p for p in ordered_all if PRETRAINED_REGISTRY[p]["family"] == args.family]
        if not targets:
            fams = sorted({v["family"] for v in PRETRAINED_REGISTRY.values()})
            print(f"ERROR: Unknown family {args.family!r}. Available: {fams}", file=sys.stderr)
            return 1
    else:
        targets = list(args.presets)
        for p in targets:
            if p not in PRETRAINED_REGISTRY:
                print(f"ERROR: Unknown preset {p!r}. Run with --list to see valid names.", file=sys.stderr)
                return 1

    # Verify HF auth upfront when actually uploading
    if not args.dry_run:
        try:
            from huggingface_hub import HfApi

            who = HfApi(token=args.token).whoami()
            print(f"Authenticated on Hugging Face as: {who.get('name', 'unknown')}")
        except Exception as exc:
            print(
                "ERROR: Not logged into Hugging Face (or missing `huggingface_hub`).\n"
                "Run:\n"
                "  pip install huggingface_hub\n"
                "  huggingface-cli login\n"
                f"Details: {exc}",
                file=sys.stderr,
            )
            return 1

    # In --cleanup-cache mode (parent process), run each preset in an isolated
    # subprocess with a temp HF_HUB_CACHE so OS reclaims 100% of RAM & disk between models.
    if args.cleanup_cache and not args._worker:
        results: List[Tuple[str, str, str]] = []
        for idx, preset in enumerate(targets, 1):
            info = PRETRAINED_REGISTRY[preset]
            repo_id = f"{args.namespace}/{info['repo_slug']}"
            print(f"\n[{idx}/{len(targets)}] {preset} -> {repo_id}", flush=True)
            if not args.dry_run and not args.force and _remote_weights_exist(repo_id, args.token):
                print("  [SKIP] Already uploaded (use --force to overwrite)", flush=True)
                results.append((preset, repo_id, "SKIPPED"))
                continue

            with tempfile.TemporaryDirectory(prefix=f"kb_pub_{preset}_") as tmp_cache:
                env = os.environ.copy()
                env["HF_HUB_CACHE"] = tmp_cache
                env["TRANSFORMERS_CACHE"] = tmp_cache
                cmd = [
                    sys.executable,
                    os.path.abspath(__file__),
                    "--namespace",
                    args.namespace,
                    "--presets",
                    preset,
                    "--_worker",
                ]
                if args.dry_run:
                    cmd.append("--dry-run")
                if args.force:
                    cmd.append("--force")
                if args.private:
                    cmd.append("--private")
                if args.token:
                    cmd.extend(["--token", args.token])
                proc = subprocess.run(cmd, env=env)
                if proc.returncode == 0:
                    results.append((preset, repo_id, "OK"))
                else:
                    results.append((preset, repo_id, f"FAILED (exit {proc.returncode})"))
                    if args.fail_fast:
                        return 1
        print("\n================ UPLOAD SUMMARY ================", flush=True)
        failed = 0
        for preset, repo_id, status in results:
            print(f"  {preset:25s} | {repo_id:43s} | {status}", flush=True)
            if status.startswith("FAILED"):
                failed += 1
        print("================================================", flush=True)
        return 1 if failed else 0

    results: List[Tuple[str, str, str]] = []
    for idx, preset in enumerate(targets, 1):
        info = PRETRAINED_REGISTRY[preset]
        repo_id = f"{args.namespace}/{info['repo_slug']}"
        print(f"\n[{idx}/{len(targets)}] {preset} -> {repo_id}")

        if not args.dry_run and not args.force and _remote_weights_exist(repo_id, args.token):
            print("  [SKIP] Already uploaded (use --force to overwrite)")
            results.append((preset, repo_id, "SKIPPED"))
            continue

        t0 = time.time()
        model = None
        try:
            print(f"  Converting from upstream: {info['upstream']} ...")
            model = _load_upstream_model(preset)

            with tempfile.TemporaryDirectory(prefix=f"kb_export_{preset}_") as tmpdir:
                save_pretrained(
                    model,
                    tmpdir,
                    repo_id=repo_id,
                    license_name=info["license"],
                    description=(
                        f"{info['description']} Converted from `{info['upstream']}` "
                        "to native multi-backend Keras 3 (TensorFlow, PyTorch, JAX)."
                    ),
                    extra_metadata={"preset": preset, "upstream_source": info["upstream"]},
                )
                _verify_roundtrip(model, tmpdir)
                size_mb = os.path.getsize(os.path.join(tmpdir, "model.weights.h5")) / (1024 * 1024)

                # Free model RAM & temporary upstream cache BEFORE uploading
                del model
                model = None
                gc.collect()
                if args._worker and os.environ.get("HF_HUB_CACHE", "").startswith(
                    tempfile.gettempdir()
                ):
                    shutil.rmtree(os.environ["HF_HUB_CACHE"], ignore_errors=True)

                if args.dry_run:
                    dt = time.time() - t0
                    print(f"  [DRY-RUN] Ready ({size_mb:.2f} MB, {dt:.1f}s)")
                    results.append((preset, repo_id, f"DRY-RUN ({size_mb:.1f} MB)"))
                else:
                    from huggingface_hub import HfApi

                    api = HfApi(token=args.token)
                    api.create_repo(
                        repo_id=repo_id,
                        repo_type="model",
                        private=args.private,
                        exist_ok=True,
                    )
                    api.upload_folder(
                        folder_path=tmpdir,
                        repo_id=repo_id,
                        repo_type="model",
                        commit_message=f"Upload keras-bio native weights ({preset})",
                    )
                    url = f"https://huggingface.co/{repo_id}"
                    dt = time.time() - t0
                    print(f"  [UPLOADED] {url} ({size_mb:.2f} MB, {dt:.1f}s)")
                    results.append((preset, repo_id, f"UPLOADED ({size_mb:.1f} MB)"))
        except Exception as exc:
            print(f"  [FAILED] {preset}: {exc}", file=sys.stderr)
            results.append((preset, repo_id, f"FAILED: {exc}"))
            if args.fail_fast:
                return 1
        finally:
            del model
            gc.collect()

    print("\n================ UPLOAD SUMMARY ================")
    failed = 0
    for preset, repo_id, status in results:
        print(f"  {preset:25s} | {repo_id:43s} | {status}")
        if status.startswith("FAILED"):
            failed += 1
    print("================================================")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
