"""Hugging Face Hub & Pretrained Weights API for keras-bio.

Provides:
- `PRETRAINED_REGISTRY`: Default native Keras 3 weights hosted on Hugging Face
  under `anasrz/keras-bio-*` (overridable via `KERAS_BIO_HF_NAMESPACE`).
- `from_pretrained` / `pull_from_hub`: Pull full models OR lightweight LoRA
  adapters directly from `anasrz/...`, any community Hugging Face repo
  (`"username/repo"`), or a local directory — with zero PyTorch or conversion
  needed at runtime.
- `save_pretrained` / `push_to_hub`: Save & publish full fine-tuned models or
  compact LoRA adapters (`adapter_only=True`) with auto-generated model cards
  to any Hugging Face repository.
- `KerasBioHubMixin`: Mixed into all `keras-bio` models to enable
  `Model(pretrained=True)`, `Model.from_pretrained(...)`, `model.enable_lora(...)`,
  `model.merge_lora()`, `model.save_pretrained(...)`, and `model.push_to_hub(...)`.
"""

import dataclasses
from functools import wraps
import importlib
import inspect
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type, Union
import urllib.error
import urllib.request

import h5py
import keras
from keras import layers, ops
import numpy as np

from keras_bio.peft import (
    DEFAULT_HEAD_MODULES,
    LoraConfig,
    apply_lora,
    canonical_weight_path,
    count_trainable_params,
    freeze_backbone,
    has_active_lora,
    iter_model_layers,
    load_lora_weights,
    merge_lora,
    save_lora_weights,
    unfreeze_all,
)

DEFAULT_HF_NAMESPACE = "anasrz"

# Known backbone sublayer wrapper prefixes for seamless backbone <-> task-head weight transfer
_BACKBONE_PREFIXES = (
    "esm/",
    "esm2/",
    "roberta/",
    "molformer/",
    "bert/",
    "dnabert/",
    "backbone/",
    "geneformer/",
    "scgpt/",
    "progen2/",
    "encoder/",
)


def get_hf_namespace() -> str:
    """Returns the active default Hugging Face namespace (defaults to `'anasrz'`)."""
    return os.environ.get("KERAS_BIO_HF_NAMESPACE", DEFAULT_HF_NAMESPACE).strip("/")


# Canonical pretrained preset registry.
# `repo_slug` is combined with `get_hf_namespace()` -> e.g. `anasrz/keras-bio-esm2-t6-8m`.
PRETRAINED_REGISTRY: Dict[str, Dict[str, Any]] = {
    # --- Protein ---
    "prot_t5_xl_uniref50": {
        "family": "prot_t5",
        "repo_slug": "keras-bio-prot-t5-xl-uniref50",
        "model_module": "keras_bio.protein.prot_t5.modeling",
        "model_class": "ProtT5EncoderModel",
        "upstream": "Rostlab/prot_t5_xl_half_uniref50-enc",
        "license": "mit",
        "description": "ProtT5-XL UniRef50 protein language model encoder.",
    },
    "esm2_t6_8m": {
        "family": "esm2",
        "repo_slug": "keras-bio-esm2-t6-8m",
        "model_module": "keras_bio.protein.esm2.modeling",
        "model_class": "ESM2ForMaskedLM",
        "upstream": "facebook/esm2_t6_8M_UR50D",
        "license": "mit",
        "description": "ESM-2 8M parameter protein masked language model.",
    },
    "esm2_t12_35m": {
        "family": "esm2",
        "repo_slug": "keras-bio-esm2-t12-35m",
        "model_module": "keras_bio.protein.esm2.modeling",
        "model_class": "ESM2ForMaskedLM",
        "upstream": "facebook/esm2_t12_35M_UR50D",
        "license": "mit",
        "description": "ESM-2 35M parameter protein masked language model.",
    },
    "esm2_t30_150m": {
        "family": "esm2",
        "repo_slug": "keras-bio-esm2-t30-150m",
        "model_module": "keras_bio.protein.esm2.modeling",
        "model_class": "ESM2ForMaskedLM",
        "upstream": "facebook/esm2_t30_150M_UR50D",
        "license": "mit",
        "description": "ESM-2 150M parameter protein masked language model.",
    },
    "esm2_t33_650m": {
        "family": "esm2",
        "repo_slug": "keras-bio-esm2-t33-650m",
        "model_module": "keras_bio.protein.esm2.modeling",
        "model_class": "ESM2ForMaskedLM",
        "upstream": "facebook/esm2_t33_650M_UR50D",
        "license": "mit",
        "description": "ESM-2 650M parameter protein masked language model.",
    },
    "progen2_small": {
        "family": "progen2",
        "repo_slug": "keras-bio-progen2-small",
        "model_module": "keras_bio.protein.progen2.modeling",
        "model_class": "ProGen2ForCausalLM",
        "upstream": "hugohrban/progen2-small",
        "license": "bsd-3-clause",
        "description": "ProGen2-small autoregressive protein language model (151M).",
    },
    "progen2_medium": {
        "family": "progen2",
        "repo_slug": "keras-bio-progen2-medium",
        "model_module": "keras_bio.protein.progen2.modeling",
        "model_class": "ProGen2ForCausalLM",
        "upstream": "hugohrban/progen2-medium",
        "license": "bsd-3-clause",
        "description": "ProGen2-medium autoregressive protein language model (764M).",
    },
    # --- DNA ---
    "dnabert_6": {
        "family": "dnabert",
        "repo_slug": "keras-bio-dnabert-6",
        "model_module": "keras_bio.dna.dnabert.modeling",
        "model_class": "DNABERTForMaskedLM",
        "upstream": "zhihan1996/DNA_bert_6",
        "license": "mit",
        "description": "DNABERT 6-mer genomic masked language model.",
    },
    "dnabert_3": {
        "family": "dnabert",
        "repo_slug": "keras-bio-dnabert-3",
        "model_module": "keras_bio.dna.dnabert.modeling",
        "model_class": "DNABERTForMaskedLM",
        "upstream": "zhihan1996/DNA_bert_3",
        "license": "mit",
        "description": "DNABERT 3-mer genomic masked language model.",
    },
    "hyenadna_tiny_1k": {
        "family": "hyena",
        "repo_slug": "keras-bio-hyenadna-tiny-1k",
        "model_module": "keras_bio.dna.hyena.modeling",
        "model_class": "HyenaDNAForCausalLM",
        "upstream": "LongSafari/hyenadna-tiny-1k-seqlen-hf",
        "license": "apache-2.0",
        "description": "HyenaDNA tiny 1k-context long-range genomic model.",
    },
    "hyenadna_small_32k": {
        "family": "hyena",
        "repo_slug": "keras-bio-hyenadna-small-32k",
        "model_module": "keras_bio.dna.hyena.modeling",
        "model_class": "HyenaDNAForCausalLM",
        "upstream": "LongSafari/hyenadna-small-32k-seqlen-hf",
        "license": "apache-2.0",
        "description": "HyenaDNA small 32k-context long-range genomic model.",
    },
    # --- Structure ---
    "esmfold_v1": {
        "family": "esmfold",
        "repo_slug": "keras-bio-esmfold-v1",
        "model_module": "keras_bio.structure.esmfold.modeling",
        "model_class": "ESMFoldModel",
        "upstream": "facebook/esmfold_v1",
        "license": "cc-by-nc-4.0",
        "description": "ESMFold v1 end-to-end single-sequence 3D protein structure predictor.",
    },
    # --- Design ---
    "v_48_020": {
        "family": "protein_mpnn",
        "repo_slug": "keras-bio-proteinmpnn-v-48-020",
        "model_module": "keras_bio.design.protein_mpnn.modeling",
        "model_class": "ProteinMPNNModel",
        "upstream": "dauparas/ProteinMPNN:v_48_020",
        "license": "mit",
        "description": "ProteinMPNN vanilla backbone inverse folding model (0.20A noise).",
    },
    "s_48_020": {
        "family": "protein_mpnn",
        "repo_slug": "keras-bio-proteinmpnn-s-48-020",
        "model_module": "keras_bio.design.protein_mpnn.modeling",
        "model_class": "ProteinMPNNModel",
        "upstream": "dauparas/ProteinMPNN:s_48_020",
        "license": "mit",
        "description": "ProteinMPNN soluble-protein inverse folding model (0.20A noise).",
    },
    "ligandmpnn_v_32_010_25": {
        "family": "ligand_mpnn",
        "repo_slug": "keras-bio-ligandmpnn-v-32-010-25",
        "model_module": "keras_bio.design.ligand_mpnn.modeling",
        "model_class": "LigandMPNNModel",
        "upstream": "dauparas/LigandMPNN:ligandmpnn_v_32_010_25",
        "license": "mit",
        "description": "LigandMPNN atomic-context enzyme/ligand/metal inverse folding model.",
    },
    "ligandmpnn_v_32_020_25": {
        "family": "ligand_mpnn",
        "repo_slug": "keras-bio-ligandmpnn-v-32-020-25",
        "model_module": "keras_bio.design.ligand_mpnn.modeling",
        "model_class": "LigandMPNNModel",
        "upstream": "dauparas/LigandMPNN:ligandmpnn_v_32_020_25",
        "license": "mit",
        "description": "LigandMPNN atomic-context inverse folding model (0.20A noise).",
    },
    # --- Molecules ---
    "chemberta_77m_mlm": {
        "family": "chemberta",
        "repo_slug": "keras-bio-chemberta-77m-mlm",
        "model_module": "keras_bio.molecules.chemberta.modeling",
        "model_class": "ChemBERTaForMaskedLM",
        "upstream": "DeepChem/ChemBERTa-77M-MLM",
        "license": "mit",
        "description": "ChemBERTa-77M-MLM SMILES molecular masked language model.",
    },
    "chemberta_77m_mtr": {
        "family": "chemberta",
        "repo_slug": "keras-bio-chemberta-77m-mtr",
        "model_module": "keras_bio.molecules.chemberta.modeling",
        "model_class": "ChemBERTaForMultiTaskRegression",
        "upstream": "DeepChem/ChemBERTa-77M-MTR",
        "license": "mit",
        "description": "ChemBERTa-77M-MTR multi-task molecular property regression model.",
    },
    "chemberta_zinc_base_v1": {
        "family": "chemberta",
        "repo_slug": "keras-bio-chemberta-zinc-base-v1",
        "model_module": "keras_bio.molecules.chemberta.modeling",
        "model_class": "ChemBERTaForMaskedLM",
        "upstream": "seyonec/ChemBERTa-zinc-base-v1",
        "license": "mit",
        "description": "ChemBERTa ZINC-base v1 molecular language model.",
    },
    "molformer_xl_both_10pct": {
        "family": "molformer",
        "repo_slug": "keras-bio-molformer-xl-both-10pct",
        "model_module": "keras_bio.molecules.molformer.modeling",
        "model_class": "MolFormerForMaskedLM",
        "upstream": "ibm/MoLFormer-XL-both-10pct",
        "license": "apache-2.0",
        "description": "IBM MoLFormer-XL linear-attention + RoPE molecular foundation model.",
    },
    # --- Single-Cell Omics ---
    "geneformer_v1_10m": {
        "family": "geneformer",
        "repo_slug": "keras-bio-geneformer-v1-10m",
        "model_module": "keras_bio.singlecell.geneformer.modeling",
        "model_class": "GeneformerForMaskedLM",
        "upstream": "ctheodoris/Geneformer:Geneformer-V1-10M",
        "license": "apache-2.0",
        "description": "Geneformer V1-10M single-cell transcriptomics foundation model.",
    },
    "scgpt_human": {
        "family": "scgpt",
        "repo_slug": "keras-bio-scgpt-human",
        "model_module": "keras_bio.singlecell.scgpt.modeling",
        "model_class": "ScGPTForExpressionPrediction",
        "upstream": "tdc/scGPT",
        "license": "mit",
        "description": "scGPT whole-human single-cell foundation model (51M).",
    },
}

# Helpful case/format aliases so users can pass official preset names interchangeably
_PRESET_ALIASES: Dict[str, str] = {
    "esm2_t6_8m_ur50d": "esm2_t6_8m",
    "esm2_t12_35m_ur50d": "esm2_t12_35m",
    "esm2_t30_150m_ur50d": "esm2_t30_150m",
    "esm2_t33_650m_ur50d": "esm2_t33_650m",
    "dna_bert_6": "dnabert_6",
    "dna_bert_3": "dnabert_3",
    "hyenadna-tiny-1k-seqlen-hf": "hyenadna_tiny_1k",
    "hyenadna-small-32k-seqlen-hf": "hyenadna_small_32k",
    "protein_mpnn": "v_48_020",
    "ligand_mpnn": "ligandmpnn_v_32_010_25",
    "molformer": "molformer_xl_both_10pct",
    "chemberta": "chemberta_77m_mlm",
    "geneformer": "geneformer_v1_10m",
    "scgpt": "scgpt_human",
    "prott5": "prot_t5_xl_uniref50",
    "esmfold": "esmfold_v1",
}


def list_presets(family: Optional[str] = None) -> Dict[str, str]:
    """Lists available pretrained presets mapped to their default Hugging Face repo IDs."""
    ns = get_hf_namespace()
    out: Dict[str, str] = {}
    for preset, info in PRETRAINED_REGISTRY.items():
        if family is not None and info["family"] != family:
            continue
        out[preset] = f"{ns}/{info['repo_slug']}"
    return out


def resolve_repo_id(preset_or_repo: str) -> str:
    """Resolves a short preset name to `{namespace}/{repo_slug}`, or returns a repo ID/path as-is."""
    if os.path.isdir(preset_or_repo):
        return preset_or_repo
    norm = preset_or_repo.strip()
    key = norm.lower().replace("-", "_")
    if key in _PRESET_ALIASES:
        key = _PRESET_ALIASES[key]
    if key in PRETRAINED_REGISTRY:
        return f"{get_hf_namespace()}/{PRETRAINED_REGISTRY[key]['repo_slug']}"
    return norm


def _default_cache_dir(cache_dir: Optional[str] = None) -> Path:
    if cache_dir:
        return Path(cache_dir)
    env_dir = os.environ.get("KERAS_BIO_HUB_CACHE")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".keras" / "keras_bio" / "hub"


def download_hub_file(
    repo_or_dir: str,
    filename: str,
    *,
    revision: str = "main",
    subfolder: Optional[str] = None,
    token: Optional[str] = None,
    cache_dir: Optional[str] = None,
    required: bool = True,
) -> Optional[str]:
    """Resolves `filename` from a local directory or downloads it from Hugging Face Hub.

    Uses `huggingface_hub.hf_hub_download` when available (supporting private
    repos & auth tokens), falling back to stdlib `urllib.request` with local
    disk caching under `~/.keras/keras_bio/hub/`.
    """
    rel_name = f"{subfolder.strip('/')}/{filename}" if subfolder else filename

    # 1. Local directory
    if os.path.isdir(repo_or_dir):
        local_path = os.path.join(repo_or_dir, rel_name)
        if os.path.isfile(local_path):
            return local_path
        if required:
            raise FileNotFoundError(f"File '{rel_name}' not found in local directory {repo_or_dir!r}.")
        return None

    repo_id = resolve_repo_id(repo_or_dir)

    # 2. Try huggingface_hub if installed (best for private repos, ETags, auth)
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError

        try:
            return hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                subfolder=subfolder,
                revision=revision,
                token=token,
                cache_dir=cache_dir,
            )
        except (EntryNotFoundError, HfHubHTTPError) as exc:
            if not required:
                return None
            raise FileNotFoundError(
                f"Could not download '{rel_name}' from Hugging Face repo '{repo_id}' "
                f"(revision='{revision}'). Ensure weights have been published to '{repo_id}' "
                f"or pass a valid local directory / HF repo ID. Underlying error: {exc}"
            ) from exc
    except ImportError:
        pass

    # 3. Pure-stdlib fallback (zero external dependencies)
    safe_repo = repo_id.replace("/", "__")
    dest = _default_cache_dir(cache_dir) / safe_repo / revision / rel_name
    if dest.is_file():
        return str(dest)

    url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{rel_name}"
    req = urllib.request.Request(url, headers={"User-Agent": "keras-bio/0.1.0"})
    auth_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if auth_token:
        req.add_header("Authorization", f"Bearer {auth_token}")

    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_dest = str(dest) + ".part"
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_dest, "wb") as out:
            shutil.copyfileobj(resp, out)
        os.replace(tmp_dest, dest)
        return str(dest)
    except urllib.error.HTTPError as exc:
        if not required and exc.code in (404, 401, 403):
            return None
        raise FileNotFoundError(
            f"HTTP {exc.code} downloading '{url}'. Ensure '{repo_id}' exists on Hugging Face."
        ) from exc
    except Exception as exc:
        if not required:
            return None
        raise


def _ensure_model_built(model: keras.Model) -> None:
    """Materializes all model weights cleanly across all keras-bio architectures."""
    if model.weights:
        return
    try:
        model.build()
        if model.weights:
            return
    except TypeError:
        pass
    except Exception:
        pass

    # Architecture-specific fallback dummy passes for models whose build() expects an input_shape
    cls_name = type(model).__name__
    cfg = getattr(model, "config", None)

    if cls_name == "ProteinMPNNModel":
        L = 8
        model(
            ops.zeros((1, L, 4, 3), dtype="float32"),
            S=ops.zeros((1, L), dtype="int32"),
            mask=ops.ones((1, L), dtype="float32"),
            training=False,
        )
    elif cls_name == "SE3FrameDiffusionModel":
        L = 8
        model(
            {
                "trans_t": ops.zeros((1, L, 3), dtype="float32"),
                "rot_t": ops.broadcast_to(ops.eye(3, dtype="float32")[None, None, :, :], (1, L, 3, 3)),
                "t": ops.ones((1,), dtype="float32") * 0.5,
                "mask": ops.ones((1, L), dtype="float32"),
            },
            training=False,
        )
    elif cls_name in ("EGNNModel", "SchNetModel"):
        N = 6
        model(
            {
                "atom_types": ops.ones((1, N), dtype="int32"),
                "coords": ops.zeros((1, N, 3), dtype="float32"),
                "node_mask": ops.ones((1, N), dtype="float32"),
            },
            training=False,
        )
    elif cls_name == "MPNNModel":
        N = 6
        model(
            {
                "atom_features": ops.zeros((1, N, getattr(cfg, "node_feature_dim", 16)), dtype="float32"),
                "bond_features": ops.zeros((1, N, N, getattr(cfg, "edge_feature_dim", 6)), dtype="float32"),
                "adjacency": ops.ones((1, N, N), dtype="float32"),
                "node_mask": ops.ones((1, N), dtype="float32"),
            },
            training=False,
        )
    elif cls_name == "ESMFoldModel":
        L = 4
        model(ops.zeros((1, L), dtype="int32"), training=False)
    elif cls_name.startswith("ScGPT"):
        model.build({"gene_ids": (None, 8), "values": (None, 8)})
    elif cls_name.startswith("ProtT5"):
        dummy = {
            "input_ids": ops.zeros((1, 4), dtype="int32"),
            "attention_mask": ops.ones((1, 4), dtype="int32"),
        }
        if cls_name in ("ProtT5Model", "ProtT5ForConditionalGeneration"):
            dummy["decoder_input_ids"] = ops.zeros((1, 4), dtype="int32")
        model(dummy, training=False)
    else:
        # Generic sequence model fallback
        model.build((None, 8))


def save_model_weights_h5(model: keras.Model, h5_path: str) -> int:
    """Saves all model weights to `h5_path` keyed by canonical root-stripped paths.

    If any `Dense` layer has active LoRA, saves the merged kernel so full-model
    exports are always standalone and zero-overhead.
    """
    _ensure_model_built(model)
    merged_by_weight_id: Dict[int, np.ndarray] = {}
    skip_weight_ids = set()

    for _, layer in iter_model_layers(model):
        if isinstance(layer, layers.Dense) and getattr(layer, "lora_enabled", False):
            merged_by_weight_id[id(layer._kernel)] = ops.convert_to_numpy(layer.kernel).astype(
                np.float32
            )
            skip_weight_ids.add(id(layer.lora_kernel_a))
            skip_weight_ids.add(id(layer.lora_kernel_b))

    saved = 0
    with h5py.File(h5_path, "w") as hf:
        seen_keys = set()
        for w in model.weights:
            if id(w) in skip_weight_ids or w.name in ("lora_kernel_a", "lora_kernel_b"):
                continue
            key = canonical_weight_path(w)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            arr = (
                merged_by_weight_id[id(w)]
                if id(w) in merged_by_weight_id
                else ops.convert_to_numpy(w)
            )
            hf.create_dataset(key, data=arr)
            saved += 1
    return saved


def _candidate_keys_for_weight(key: str) -> List[str]:
    """Generates exact + backbone-prefix-normalized lookup keys for backbone <-> head transfer."""
    cands = [key]
    for pref in _BACKBONE_PREFIXES:
        if key.startswith(pref):
            cands.append(key[len(pref) :])
        else:
            cands.append(pref + key)
    return cands


def load_model_weights_h5(
    model: keras.Model,
    h5_path: str,
    *,
    strict: bool = True,
) -> Dict[str, Any]:
    """Loads canonical weights from `h5_path` into `model`.

    Supports exact class loading (`strict=True`) and seamless backbone-to-task-head
    loading (`strict=False`, automatically matching backbone weights across
    e.g. `ESM2ForMaskedLM` -> `ESM2ForSequenceClassification` while keeping new
    head weights randomly initialized).
    """
    _ensure_model_built(model)

    stored: Dict[str, np.ndarray] = {}
    with h5py.File(h5_path, "r") as hf:
        def _collect(name: str, obj: Any) -> None:
            if isinstance(obj, h5py.Dataset):
                stored[name] = np.asarray(obj[()])

        hf.visititems(_collect)

    loaded_keys: List[str] = []
    missing_keys: List[str] = []
    shape_mismatches: List[str] = []

    for w in model.weights:
        if w.name in ("lora_kernel_a", "lora_kernel_b"):
            continue
        key = canonical_weight_path(w)
        matched_arr = None
        for cand in _candidate_keys_for_weight(key):
            if cand in stored:
                matched_arr = stored[cand]
                break

        if matched_arr is None:
            missing_keys.append(key)
            continue

        if tuple(matched_arr.shape) != tuple(w.shape):
            shape_mismatches.append(
                f"{key}: file {matched_arr.shape} vs model {tuple(w.shape)}"
            )
            continue

        w.assign(matched_arr.astype(str(w.dtype)))
        loaded_keys.append(key)

    if strict and (missing_keys or shape_mismatches):
        raise ValueError(
            f"Strict weight loading failed for {type(model).__name__} from {h5_path!r}. "
            f"Missing ({len(missing_keys)}): {missing_keys[:5]}; "
            f"Shape mismatches ({len(shape_mismatches)}): {shape_mismatches[:5]}"
        )
    if not loaded_keys:
        raise ValueError(
            f"No matching weights loaded into {type(model).__name__} from {h5_path!r}."
        )

    return {
        "loaded": len(loaded_keys),
        "missing": missing_keys,
        "shape_mismatches": shape_mismatches,
    }


def _generate_model_card(
    model: keras.Model,
    repo_id: Optional[str],
    adapter_only: bool,
    base_model_id: Optional[str],
    license_name: str = "apache-2.0",
    description: Optional[str] = None,
) -> str:
    cls_name = type(model).__name__
    mod_name = type(model).__module__
    target = repo_id or "<your-username>/<your-repo>"
    tags = ["keras", "keras-3", "keras-bio", "biology", "multi-backend"]
    if adapter_only:
        tags.append("lora")

    yaml_lines = [
        "---",
        "library_name: keras-bio",
        f"license: {license_name}",
        "tags:",
    ] + [f"  - {t}" for t in tags]
    if base_model_id:
        yaml_lines.append(f"base_model: {base_model_id}")
    yaml_lines.append("---")

    desc = description or (
        f"Native Keras 3 multi-backend {'LoRA adapter' if adapter_only else 'pretrained weights'} "
        f"for `{cls_name}` (runs on TensorFlow, PyTorch, and JAX)."
    )
    body = [
        "\n".join(yaml_lines),
        "",
        f"# {target}",
        "",
        desc,
        "",
        "## Quick Usage",
        "",
        "```python",
        f"from {mod_name} import {cls_name}",
        "",
        f'model = {cls_name}.from_pretrained("{target}")',
        "```",
        "",
        "Or pull automatically without importing the model class:",
        "",
        "```python",
        "import keras_bio",
        "",
        f'model = keras_bio.hub.pull("{target}")',
        "```",
        "",
    ]
    return "\n".join(body)


def save_pretrained(
    model: keras.Model,
    save_dir: str,
    *,
    adapter_only: bool = False,
    base_model_id: Optional[str] = None,
    repo_id: Optional[str] = None,
    license_name: str = "apache-2.0",
    description: Optional[str] = None,
    extra_files: Optional[Sequence[str]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Saves a `keras-bio` model (or LoRA adapter when `adapter_only=True`) to `save_dir`."""
    os.makedirs(save_dir, exist_ok=True)

    if adapter_only:
        save_lora_weights(
            model,
            save_dir,
            base_model_id=base_model_id,
            extra_metadata=extra_metadata,
        )
    else:
        _ensure_model_built(model)
        h5_path = os.path.join(save_dir, "model.weights.h5")
        num_tensors = save_model_weights_h5(model, h5_path)
        model_cfg = (
            model.config.to_dict()
            if hasattr(model, "config") and hasattr(model.config, "to_dict")
            else {}
        )
        meta: Dict[str, Any] = {
            "format": "keras_bio_v1",
            "model_class": type(model).__name__,
            "model_module": type(model).__module__,
            "config": model_cfg,
            "num_tensors": num_tensors,
        }
        if base_model_id or getattr(model, "_pretrained_source", None):
            meta["base_model_id"] = base_model_id or getattr(model, "_pretrained_source", None)
        if extra_metadata:
            meta.update(extra_metadata)
        with open(os.path.join(save_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    if extra_files:
        for src in extra_files:
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(save_dir, os.path.basename(src)))

    readme_path = os.path.join(save_dir, "README.md")
    if not os.path.isfile(readme_path):
        card = _generate_model_card(
            model,
            repo_id=repo_id,
            adapter_only=adapter_only,
            base_model_id=base_model_id or getattr(model, "_pretrained_source", None),
            license_name=license_name,
            description=description,
        )
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(card)

    return save_dir


def push_to_hub(
    model: keras.Model,
    repo_id: str,
    *,
    adapter_only: bool = False,
    private: bool = False,
    token: Optional[str] = None,
    commit_message: Optional[str] = None,
    revision: Optional[str] = None,
    subfolder: Optional[str] = None,
    base_model_id: Optional[str] = None,
    license_name: str = "apache-2.0",
    description: Optional[str] = None,
    extra_files: Optional[Sequence[str]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Uploads a full `keras-bio` model or LoRA adapter directly to Hugging Face Hub.

    Works for both official `anasrz/...` repos and any community user's repo
    (e.g. `model.push_to_hub("alice/my-finetuned-esm2", adapter_only=True)`).
    """
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise ImportError(
            "Pushing to Hugging Face Hub requires `huggingface_hub`. "
            "Install it with: pip install huggingface_hub"
        ) from exc

    # If user passes a bare repo name (no '/'), prepend default namespace
    if "/" not in repo_id:
        repo_id = f"{get_hf_namespace()}/{repo_id}"

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_pretrained(
            model,
            tmpdir,
            adapter_only=adapter_only,
            base_model_id=base_model_id,
            repo_id=repo_id,
            license_name=license_name,
            description=description,
            extra_files=extra_files,
            extra_metadata=extra_metadata,
        )
        msg = commit_message or (
            f"Upload keras-bio {'LoRA adapter' if adapter_only else 'model'} ({type(model).__name__})"
        )
        api.upload_folder(
            folder_path=tmpdir,
            repo_id=repo_id,
            repo_type="model",
            path_in_repo=subfolder,
            commit_message=msg,
            revision=revision,
        )

    return f"https://huggingface.co/{repo_id}"


def _import_model_class(module_name: str, class_name: str) -> Type[keras.Model]:
    mod = importlib.import_module(module_name)
    cls = getattr(mod, class_name, None)
    if cls is None:
        raise ImportError(f"Could not find class '{class_name}' in module '{module_name}'.")
    return cls


def _instantiate_with_config(
    model_cls: Type[keras.Model],
    cfg_dict: Dict[str, Any],
    override_kwargs: Dict[str, Any],
) -> Tuple[keras.Model, bool]:
    """Instantiates `model_cls` from `cfg_dict` + `override_kwargs`.

    Returns `(model, head_overridden)` where `head_overridden` is True if the
    caller requested a different `num_labels` / `num_classes` than saved in config.
    """
    config_cls = getattr(model_cls, "CONFIG_CLASS", None)
    kwargs = dict(override_kwargs)
    head_overridden = False

    # Inspect original __init__ to see which overrides belong on config vs __init__
    orig_init_fn = getattr(model_cls.__init__, "_keras_bio_orig_init", model_cls.__init__)
    sig = inspect.signature(orig_init_fn)
    init_params = set(sig.parameters.keys()) - {"self", "config", "args", "kwargs"}

    cfg_merged = dict(cfg_dict)
    init_kwargs: Dict[str, Any] = {}
    cfg_fields = set(config_cls.__dataclass_fields__.keys()) if (
        config_cls is not None and dataclasses.is_dataclass(config_cls)
    ) else set()

    for k, v in list(kwargs.items()):
        if k in ("num_labels", "num_classes"):
            if cfg_merged.get(k) is not None and cfg_merged.get(k) != v:
                head_overridden = True
            if k in cfg_fields:
                cfg_merged[k] = v
            if k in init_params:
                init_kwargs[k] = v
        elif k in init_params:
            init_kwargs[k] = v
        elif k in cfg_fields:
            cfg_merged[k] = v
        else:
            init_kwargs[k] = v

    if config_cls is not None:
        cfg_obj = config_cls.from_dict(cfg_merged)
        model = model_cls(cfg_obj, **init_kwargs)
    else:
        model = model_cls(**init_kwargs)
    return model, head_overridden


def from_pretrained(
    preset_or_repo_or_dir: str,
    model_cls: Optional[Type[keras.Model]] = None,
    *,
    revision: str = "main",
    subfolder: Optional[str] = None,
    token: Optional[str] = None,
    strict: Optional[bool] = None,
    cache_dir: Optional[str] = None,
    **override_kwargs: Any,
) -> keras.Model:
    """Pulls a pretrained `keras-bio` model or LoRA adapter from Hugging Face or local disk.

    Accepts:
      - A preset name (e.g. `"esm2_t6_8m"`, `"ligandmpnn_v_32_010_25"`), which
        resolves to `anasrz/keras-bio-<preset>` by default.
      - Any Hugging Face repo ID (e.g. `"alice/my-esm2-lora"`).
      - A local directory created by `save_pretrained(...)`.

    If `model_cls` is `None`, the model class is automatically inferred from
    `config.json` or `adapter_config.json`.
    """
    resolved = resolve_repo_id(preset_or_repo_or_dir)

    # Check if this source is a LoRA adapter repo first
    adapter_cfg_path = download_hub_file(
        resolved,
        "adapter_config.json",
        revision=revision,
        subfolder=subfolder,
        token=token,
        cache_dir=cache_dir,
        required=False,
    )
    if adapter_cfg_path is not None:
        with open(adapter_cfg_path, "r", encoding="utf-8") as f:
            adapter_meta = json.load(f)
        adapter_h5_path = download_hub_file(
            resolved,
            "adapter.weights.h5",
            revision=revision,
            subfolder=subfolder,
            token=token,
            cache_dir=cache_dir,
            required=True,
        )
        target_cls = model_cls or _import_model_class(
            adapter_meta["model_module"], adapter_meta["model_class"]
        )
        base_id = adapter_meta.get("base_model_id")
        if base_id:
            # Load base weights first, preserving adapter's model_config (e.g. num_labels)
            base_overrides = dict(override_kwargs)
            saved_mcfg = adapter_meta.get("model_config") or {}
            for k in ("num_labels", "num_classes"):
                if k in saved_mcfg and k not in base_overrides:
                    base_overrides[k] = saved_mcfg[k]
            model = from_pretrained(
                base_id,
                model_cls=target_cls,
                token=token,
                strict=False,
                cache_dir=cache_dir,
                **base_overrides,
            )
        else:
            model, _ = _instantiate_with_config(
                target_cls, adapter_meta.get("model_config", {}), override_kwargs
            )
            _ensure_model_built(model)

        # Apply adapter from directory containing both adapter_config.json & adapter.weights.h5
        adapter_dir = os.path.dirname(adapter_cfg_path)
        if os.path.dirname(adapter_h5_path) != adapter_dir:
            with tempfile.TemporaryDirectory() as tmpdir:
                shutil.copy2(adapter_cfg_path, os.path.join(tmpdir, "adapter_config.json"))
                shutil.copy2(adapter_h5_path, os.path.join(tmpdir, "adapter.weights.h5"))
                load_lora_weights(model, tmpdir)
        else:
            load_lora_weights(model, adapter_dir)
        model._pretrained_source = resolved
        return model

    # Otherwise load a full standalone model (`config.json` + `model.weights.h5`)
    cfg_path = download_hub_file(
        resolved,
        "config.json",
        revision=revision,
        subfolder=subfolder,
        token=token,
        cache_dir=cache_dir,
        required=True,
    )
    h5_path = download_hub_file(
        resolved,
        "model.weights.h5",
        revision=revision,
        subfolder=subfolder,
        token=token,
        cache_dir=cache_dir,
        required=True,
    )
    with open(cfg_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    saved_cls_name = meta.get("model_class")
    target_cls = model_cls or _import_model_class(meta["model_module"], saved_cls_name)
    cfg_dict = meta.get("config", meta)

    model, head_overridden = _instantiate_with_config(target_cls, cfg_dict, override_kwargs)
    _ensure_model_built(model)

    if strict is None:
        strict = (saved_cls_name == type(model).__name__) and not head_overridden

    load_model_weights_h5(model, h5_path, strict=strict)
    model._pretrained_source = resolved
    return model


pull_from_hub = from_pretrained
pull = from_pretrained


class KerasBioHubMixin:
    """Mixin providing `pretrained=True`, `from_pretrained`, `push_to_hub`, and native LoRA.

    Mixed into all `keras-bio` models so every model supports:
      - `Model(pretrained=True)` or `Model(pretrained="preset_or_hf_repo")`
      - `Model.from_pretrained("anasrz/keras-bio-...")` / `Model.from_preset(...)`
      - `model.enable_lora(rank=8, alpha=16)` / `model.merge_lora()`
      - `model.save_pretrained("./dir", adapter_only=...)`
      - `model.push_to_hub("user/repo", adapter_only=...)`
    """

    DEFAULT_PRETRAINED_PRESET: Optional[str] = None
    CONFIG_CLASS: Optional[Type[Any]] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        orig_init = cls.__dict__.get("__init__")
        if orig_init is None or getattr(orig_init, "_keras_bio_hub_wrapped", False):
            return

        def _hub_wrapped_init(self, *args: Any, **init_kwargs: Any) -> None:
            pretrained = init_kwargs.pop("pretrained", False)
            if not pretrained:
                orig_init(self, *args, **init_kwargs)
                return

            revision = init_kwargs.pop("revision", "main")
            subfolder = init_kwargs.pop("subfolder", None)
            token = init_kwargs.pop("token", None)
            cache_dir = init_kwargs.pop("cache_dir", None)
            strict = init_kwargs.pop("strict", None)

            if pretrained is True:
                preset = getattr(type(self), "DEFAULT_PRETRAINED_PRESET", None)
                if not preset:
                    raise ValueError(
                        f"{type(self).__name__} has no default pretrained preset. "
                        "Pass a Hugging Face repo ID or local path, e.g. "
                        f"`{type(self).__name__}(pretrained='user/repo')`."
                    )
                source = preset
            else:
                source = str(pretrained)

            resolved = resolve_repo_id(source)

            # Check adapter vs full checkpoint
            adapter_cfg_path = download_hub_file(
                resolved,
                "adapter_config.json",
                revision=revision,
                subfolder=subfolder,
                token=token,
                cache_dir=cache_dir,
                required=False,
            )
            if adapter_cfg_path is not None:
                with open(adapter_cfg_path, "r", encoding="utf-8") as f:
                    adapter_meta = json.load(f)
                adapter_h5_path = download_hub_file(
                    resolved,
                    "adapter.weights.h5",
                    revision=revision,
                    subfolder=subfolder,
                    token=token,
                    cache_dir=cache_dir,
                    required=True,
                )
                cfg_dict = dict(adapter_meta.get("model_config") or {})
                base_id = adapter_meta.get("base_model_id")
                base_h5 = None
                if base_id:
                    base_resolved = resolve_repo_id(base_id)
                    if not cfg_dict:
                        bcfg_path = download_hub_file(
                            base_resolved,
                            "config.json",
                            token=token,
                            cache_dir=cache_dir,
                            required=True,
                        )
                        with open(bcfg_path, "r", encoding="utf-8") as f:
                            cfg_dict = json.load(f).get("config", {})
                    base_h5 = download_hub_file(
                        base_resolved,
                        "model.weights.h5",
                        token=token,
                        cache_dir=cache_dir,
                        required=True,
                    )
                _call_init_from_cfg_dict(self, orig_init, cfg_dict, args, init_kwargs)
                _ensure_model_built(self)
                if base_h5 is not None:
                    load_model_weights_h5(self, base_h5, strict=False)
                adapter_dir = os.path.dirname(adapter_cfg_path)
                if os.path.dirname(adapter_h5_path) != adapter_dir:
                    with tempfile.TemporaryDirectory() as tmpdir:
                        shutil.copy2(adapter_cfg_path, os.path.join(tmpdir, "adapter_config.json"))
                        shutil.copy2(adapter_h5_path, os.path.join(tmpdir, "adapter.weights.h5"))
                        load_lora_weights(self, tmpdir)
                else:
                    load_lora_weights(self, adapter_dir)
                self._pretrained_source = resolved
                return

            cfg_path = download_hub_file(
                resolved,
                "config.json",
                revision=revision,
                subfolder=subfolder,
                token=token,
                cache_dir=cache_dir,
                required=True,
            )
            h5_path = download_hub_file(
                resolved,
                "model.weights.h5",
                revision=revision,
                subfolder=subfolder,
                token=token,
                cache_dir=cache_dir,
                required=True,
            )
            with open(cfg_path, "r", encoding="utf-8") as f:
                meta = json.load(f)

            cfg_dict = dict(meta.get("config", meta))
            saved_cls_name = meta.get("model_class")
            head_overridden = _call_init_from_cfg_dict(
                self, orig_init, cfg_dict, args, init_kwargs
            )
            _ensure_model_built(self)
            use_strict = (
                strict
                if strict is not None
                else ((saved_cls_name == type(self).__name__) and not head_overridden)
            )
            load_model_weights_h5(self, h5_path, strict=use_strict)
            self._pretrained_source = resolved

        _hub_wrapped_init.__name__ = orig_init.__name__
        _hub_wrapped_init.__qualname__ = orig_init.__qualname__
        _hub_wrapped_init.__doc__ = orig_init.__doc__
        _hub_wrapped_init._keras_bio_hub_wrapped = True
        _hub_wrapped_init._keras_bio_orig_init = orig_init
        cls.__init__ = _hub_wrapped_init

    def _ensure_built(self) -> None:
        _ensure_model_built(self)

    @classmethod
    def from_pretrained(
        cls,
        preset_or_repo_or_dir: Optional[str] = None,
        *,
        revision: str = "main",
        subfolder: Optional[str] = None,
        token: Optional[str] = None,
        strict: Optional[bool] = None,
        cache_dir: Optional[str] = None,
        **override_kwargs: Any,
    ) -> Any:
        """Loads pretrained weights (or LoRA adapter) from Hugging Face Hub or local dir."""
        source = preset_or_repo_or_dir or cls.DEFAULT_PRETRAINED_PRESET
        if not source:
            raise ValueError(
                f"{cls.__name__} has no default pretrained preset; pass a repo ID or local path."
            )
        return from_pretrained(
            source,
            model_cls=cls,
            revision=revision,
            subfolder=subfolder,
            token=token,
            strict=strict,
            cache_dir=cache_dir,
            **override_kwargs,
        )

    from_preset = from_pretrained

    def save_pretrained(
        self,
        save_dir: str,
        *,
        adapter_only: bool = False,
        base_model_id: Optional[str] = None,
        repo_id: Optional[str] = None,
        license_name: str = "apache-2.0",
        description: Optional[str] = None,
        extra_files: Optional[Sequence[str]] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Saves this model (or its LoRA adapter when `adapter_only=True`) to `save_dir`."""
        return save_pretrained(
            self,
            save_dir,
            adapter_only=adapter_only,
            base_model_id=base_model_id,
            repo_id=repo_id,
            license_name=license_name,
            description=description,
            extra_files=extra_files,
            extra_metadata=extra_metadata,
        )

    def push_to_hub(
        self,
        repo_id: str,
        *,
        adapter_only: bool = False,
        private: bool = False,
        token: Optional[str] = None,
        commit_message: Optional[str] = None,
        revision: Optional[str] = None,
        subfolder: Optional[str] = None,
        base_model_id: Optional[str] = None,
        license_name: str = "apache-2.0",
        description: Optional[str] = None,
        extra_files: Optional[Sequence[str]] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Pushes this model (or its LoRA adapter) to any Hugging Face Hub repo."""
        return push_to_hub(
            self,
            repo_id,
            adapter_only=adapter_only,
            private=private,
            token=token,
            commit_message=commit_message,
            revision=revision,
            subfolder=subfolder,
            base_model_id=base_model_id,
            license_name=license_name,
            description=description,
            extra_files=extra_files,
            extra_metadata=extra_metadata,
        )

    # --- Multi-Backend LoRA & Fine-Tuning Helpers ---

    def enable_lora(
        self,
        rank: int = 8,
        alpha: float = 16.0,
        target_modules: Union[str, Sequence[str]] = "attention",
        modules_to_save: Sequence[str] = (),
        exclude_modules: Sequence[str] = (),
        config: Optional[LoraConfig] = None,
    ) -> Dict[str, Any]:
        """Enables native Keras 3 LoRA on target `Dense` layers and freezes base weights."""
        if config is None:
            config = LoraConfig(
                rank=rank,
                alpha=alpha,
                target_modules=target_modules,
                modules_to_save=tuple(modules_to_save),
                exclude_modules=tuple(exclude_modules),
            )
        return apply_lora(self, config)

    def merge_lora(self) -> int:
        """Merges active LoRA updates permanently into base `Dense` kernels."""
        return merge_lora(self)

    def save_lora_weights(
        self,
        save_dir: str,
        base_model_id: Optional[str] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Saves only the LoRA adapter + `modules_to_save` weights to `save_dir`."""
        return save_lora_weights(
            self, save_dir, base_model_id=base_model_id, extra_metadata=extra_metadata
        )

    def load_lora_weights(self, load_dir: str) -> Dict[str, Any]:
        """Loads LoRA adapter weights from `load_dir` into this model."""
        return load_lora_weights(self, load_dir)

    def freeze_backbone(
        self, trainable_modules: Sequence[str] = DEFAULT_HEAD_MODULES
    ) -> Dict[str, Any]:
        """Freezes backbone weights, keeping task-head layers trainable."""
        _ensure_model_built(self)
        return freeze_backbone(self, trainable_modules=trainable_modules)

    def unfreeze_all(self) -> Dict[str, Any]:
        """Unfreezes all weights for full fine-tuning."""
        _ensure_model_built(self)
        return unfreeze_all(self)

    def count_trainable_params(self) -> Dict[str, Any]:
        """Returns `{trainable_params, non_trainable_params, total_params, trainable_pct}`."""
        _ensure_model_built(self)
        return count_trainable_params(self)


def _call_init_from_cfg_dict(
    instance: keras.Model,
    orig_init: Any,
    cfg_dict: Dict[str, Any],
    args: Tuple[Any, ...],
    init_kwargs: Dict[str, Any],
) -> bool:
    """Helper used by `KerasBioHubMixin.__init__` wrapper to build `config` and call `orig_init`."""
    cls = type(instance)
    config_cls = getattr(cls, "CONFIG_CLASS", None)
    sig = inspect.signature(orig_init)
    init_params = set(sig.parameters.keys()) - {"self", "config", "args", "kwargs"}

    head_overridden = False
    cfg_merged = dict(cfg_dict)
    cfg_fields = (
        set(config_cls.__dataclass_fields__.keys())
        if (config_cls is not None and dataclasses.is_dataclass(config_cls))
        else set()
    )
    cleaned_kwargs: Dict[str, Any] = {}
    for k, v in init_kwargs.items():
        if k in ("num_labels", "num_classes"):
            if cfg_merged.get(k) is not None and cfg_merged.get(k) != v:
                head_overridden = True
            if k in cfg_fields:
                cfg_merged[k] = v
            if k in init_params:
                cleaned_kwargs[k] = v
        elif k in init_params:
            cleaned_kwargs[k] = v
        elif k in cfg_fields:
            cfg_merged[k] = v
        else:
            cleaned_kwargs[k] = v

    if config_cls is not None and not args and "config" not in cleaned_kwargs:
        cfg_obj = config_cls.from_dict(cfg_merged)
        orig_init(instance, cfg_obj, **cleaned_kwargs)
    else:
        orig_init(instance, *args, **cleaned_kwargs)
    return head_overridden


__all__ = [
    "DEFAULT_HF_NAMESPACE",
    "PRETRAINED_REGISTRY",
    "KerasBioHubMixin",
    "download_hub_file",
    "from_pretrained",
    "get_hf_namespace",
    "list_presets",
    "load_model_weights_h5",
    "pull",
    "pull_from_hub",
    "push_to_hub",
    "resolve_repo_id",
    "save_model_weights_h5",
    "save_pretrained",
]
