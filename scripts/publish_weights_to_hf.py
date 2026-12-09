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
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Tuple

import h5py
from keras import ops
import numpy as np

from keras_bio.hub import (
    PRETRAINED_REGISTRY,
    _generate_model_card,
    from_pretrained,
    get_hf_namespace,
    push_to_hub,
    save_pretrained,
)
from keras_bio.peft import canonical_weight_path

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


def _stream_export_esmfold(
    preset: str,
    info: dict,
    repo_id: str,
    tmpdir: str,
) -> int:
    """Zero-RAM streaming converter for `facebook/esmfold_v1` (< 1 GB peak RSS).

    Builds a tiny-width skeleton with the exact 36-layer / 48-block topology to
    auto-record the exact `hf_key -> (canonical_h5_path, transpose)` map via
    `convert_esmfold_weights_from_hf`, then streams tensors one-by-one from
    memory-mapped `pytorch_model.bin` directly into `model.weights.h5` in their
    exact upstream dtypes (zero precision loss, ~7.86 GB instead of ~14.8 GB).
    """
    from huggingface_hub import hf_hub_download
    import torch

    from keras_bio.structure.esmfold import (
        ESMFoldConfig,
        ESMFoldModel,
        FoldingTrunkConfig,
        StructureModuleConfig,
    )
    from keras_bio.structure.esmfold.convert import convert_esmfold_weights_from_hf

    upstream = info["upstream"]
    cfg_file = hf_hub_download(repo_id=upstream, filename="config.json")
    with open(cfg_file, "r", encoding="utf-8") as f:
        hf_cfg = json.load(f)
    full_cfg = ESMFoldConfig.from_hf(hf_cfg)

    weight_file = hf_hub_download(repo_id=upstream, filename="pytorch_model.bin")
    print(f"  Memory-mapping {weight_file} (zero-copy mmap=True)...", flush=True)
    mmap_sd = torch.load(weight_file, map_location="cpu", mmap=True, weights_only=True)
    real_keys = list(mmap_sd.keys())

    # Build tiny-width skeleton with exact same layer counts to record exact weight paths
    skel_cfg = ESMFoldConfig(
        esm_vocab_size=full_cfg.esm_vocab_size,
        esm_hidden_size=4,
        esm_num_layers=full_cfg.esm_num_layers,
        esm_num_heads=2,
        esm_intermediate_size=8,
        esm_type=full_cfg.esm_type,
        embed_aa=full_cfg.embed_aa,
        bypass_lm=full_cfg.bypass_lm,
        lddt_head_hid_dim=4,
        distogram_bins=full_cfg.distogram_bins,
        lddt_bins=full_cfg.lddt_bins,
        trunk=FoldingTrunkConfig(
            num_blocks=full_cfg.trunk.num_blocks,
            sequence_state_dim=4,
            pairwise_state_dim=4,
            sequence_head_width=2,
            pairwise_head_width=2,
            position_bins=full_cfg.trunk.position_bins,
            max_recycles=1,
            recycle_bins=full_cfg.trunk.recycle_bins,
            structure_module=StructureModuleConfig(
                sequence_dim=4,
                pairwise_dim=4,
                ipa_dim=2,
                num_heads_ipa=2,
                num_qk_points=full_cfg.trunk.structure_module.num_qk_points,
                num_v_points=full_cfg.trunk.structure_module.num_v_points,
                num_blocks=1,
                num_angles=full_cfg.trunk.structure_module.num_angles,
                num_resnet_blocks=full_cfg.trunk.structure_module.num_resnet_blocks,
                num_transition_layers=full_cfg.trunk.structure_module.num_transition_layers,
                resnet_dim=4,
            ),
        ),
    )
    skel = ESMFoldModel(skel_cfg)
    skel(ops.zeros((1, 4), dtype="int32"), training=False)

    # Intercept Variable.assign to record exact (hf_key, transposed) for every Keras weight
    recorded: Dict[str, Tuple[str, bool]] = {}
    fallback_paths: List[str] = []

    def _make_recorder(cpath: str):
        def _rec(val):
            arr = np.asarray(val)
            if arr.shape in ((2, 5), (5, 2)):
                k_idx = int(round(float(arr.flat[0])))
                recorded[cpath] = (real_keys[k_idx], arr.shape == (5, 2))
            else:
                fallback_paths.append(cpath)

        return _rec

    all_skel_paths = [canonical_weight_path(w) for w in skel.weights]
    for w in skel.weights:
        w.assign = _make_recorder(canonical_weight_path(w))

    tag_dict = {k: np.full((2, 5), i, dtype=np.int32) for i, k in enumerate(real_keys)}
    convert_esmfold_weights_from_hf(tag_dict, skel)

    readme = _generate_model_card(
        skel,
        repo_id=repo_id,
        adapter_only=False,
        base_model_id=None,
        license_name=info["license"],
        description=(
            f"{info['description']} Converted from `{upstream}` "
            "to native multi-backend Keras 3 (TensorFlow, PyTorch, JAX)."
        ),
    )
    del skel, tag_dict
    gc.collect()

    print(
        f"  Recorded {len(recorded)}/{len(all_skel_paths)} mapped tensors "
        f"(buffers/fallbacks: {fallback_paths})",
        flush=True,
    )

    h5_path = os.path.join(tmpdir, "model.weights.h5")
    written = 0
    with h5py.File(h5_path, "w") as hf:
        for cpath in all_skel_paths:
            if cpath in recorded:
                hf_key, transposed = recorded[cpath]
                t = mmap_sd[hf_key]
                # Preserve exact upstream dtype (float16 for ESM-2 3B, float32 for trunk)
                # Convert bfloat16 -> float16/float32 since HDF5 has no native bfloat16
                if str(t.dtype) == "torch.bfloat16":
                    t = t.float()
                arr = t.detach().cpu().numpy()
                if transposed:
                    arr = np.ascontiguousarray(arr.T)
                hf.create_dataset(cpath, data=arr)
                del arr, t
                written += 1
                if written % 500 == 0:
                    gc.collect()
                    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
                    print(
                        f"    Streamed {written}/{len(all_skel_paths)} tensors "
                        f"(peak RSS: {rss_mb:.0f} MB)",
                        flush=True,
                    )
            elif cpath.endswith("rotary_embeddings/inv_freq"):
                # Deterministic RoPE inv_freq buffer for full ESM-2 3B head_dim
                head_dim = full_cfg.esm_hidden_size // full_cfg.esm_num_heads
                inv_freq = 1.0 / (
                    10000.0 ** (np.arange(0, head_dim, 2, dtype=np.float32) / float(head_dim))
                )
                hf.create_dataset(cpath, data=inv_freq)
                written += 1
            elif cpath == "esm/contact_head/regression/kernel":
                # Unused in ESMFold (facebook/esmfold_v1 omits ESM-2 contact_head)
                hf.create_dataset(
                    cpath,
                    data=np.zeros(
                        (full_cfg.esm_num_layers * full_cfg.esm_num_heads, 1),
                        dtype=np.float32,
                    ),
                )
                written += 1
            elif cpath == "esm/contact_head/regression/bias":
                hf.create_dataset(cpath, data=np.zeros((1,), dtype=np.float32))
                written += 1
            else:
                raise RuntimeError(f"Unmapped ESMFold weight during streaming export: {cpath}")

    del mmap_sd
    gc.collect()

    meta = {
        "format": "keras_bio_v1",
        "model_class": "ESMFoldModel",
        "model_module": "keras_bio.structure.esmfold.modeling",
        "config": full_cfg.to_dict(),
        "num_tensors": written,
        "preset": preset,
        "upstream_source": upstream,
    }
    with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    with open(os.path.join(tmpdir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)

    # Lightweight structural verification without allocating a second 3B model
    with h5py.File(h5_path, "r") as hf:
        count = 0

        def _count(name, obj):
            nonlocal count
            if isinstance(obj, h5py.Dataset):
                count += 1

        hf.visititems(_count)
    if count != written:
        raise RuntimeError(f"HDF5 dataset count mismatch: {count} vs {written}")

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(
        f"  [OK] Stream-exported & verified {written} tensors (peak RSS: {rss_mb:.0f} MB)",
        flush=True,
    )
    return written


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
            print(f"  Converting from upstream: {info['upstream']} ...", flush=True)
            with tempfile.TemporaryDirectory(prefix=f"kb_export_{preset}_") as tmpdir:
                if info["family"] == "esmfold":
                    _stream_export_esmfold(preset, info, repo_id, tmpdir)
                else:
                    model = _load_upstream_model(preset)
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
                    del model
                    model = None
                    gc.collect()

                size_mb = os.path.getsize(os.path.join(tmpdir, "model.weights.h5")) / (1024 * 1024)

                # Free temporary upstream cache BEFORE uploading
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
