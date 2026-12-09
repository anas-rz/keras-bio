"""Multi-backend Parameter-Efficient Fine-Tuning (LoRA) for keras-bio.

Uses Keras 3's native `Dense.enable_lora(rank, lora_alpha=...)` so LoRA
training, adapter saving/loading, and weight merging work identically across
TensorFlow, PyTorch, and JAX with zero external PEFT dependencies.
"""

from dataclasses import asdict, dataclass
import json
import os
import re
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import h5py
import keras
from keras import layers, ops
import numpy as np

# Default attention / message-passing Dense layer names across all keras-bio models.
# Short names (q, k, v, o) are matched strictly on the leaf segment to avoid
# accidentally matching unrelated layers such as "output" or "classifier".
_ATTENTION_EXACT_LEAVES = frozenset(
    {
        "q",
        "k",
        "v",
        "o",
        "query",
        "key",
        "value",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "out_proj",
        "qkv_proj",
        "Wqkv",
        "in_proj",
        "dense_q",
        "dense_k",
        "dense_v",
        "W1",
        "W2",
        "W3",
    }
)
_ATTENTION_SUBSTRINGS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "qkv_proj",
    "out_proj",
    "query",
    "key",
    "value",
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_o",
    "self_q",
    "self_k",
    "self_v",
    "self_o",
    "cross_q",
    "cross_k",
    "cross_v",
    "cross_o",
)

DEFAULT_HEAD_MODULES = (
    "classifier",
    "classifier_dense",
    "classifier_out_proj",
    "lm_head",
    "head",
    "qa_outputs",
    "out_proj",
    "expr_decoder",
    "cls_decoder",
    "W_out",
)


@dataclass
class LoraConfig:
    """Configuration for Keras 3 native Low-Rank Adaptation (LoRA).

    Args:
        rank: LoRA bottleneck rank `r` (e.g. `4`, `8`, `16`).
        alpha: LoRA scaling factor (`delta = (alpha / rank) * A @ B`).
        target_modules: `"attention"` (default, matches attention/MPNN linear
            projections across all keras-bio models), `"all_linear"` (every
            `Dense` layer except `exclude_modules`), or an explicit sequence of
            layer-name patterns / substrings.
        modules_to_save: Layer name substrings kept fully trainable (not LoRA)
            and saved inside the adapter checkpoint (e.g. `("classifier",)`).
        exclude_modules: Layer name substrings excluded from LoRA injection.
        a_initializer: Keras initializer name for `lora_kernel_a`.
        b_initializer: Keras initializer name for `lora_kernel_b` (defaults to
            `"zeros"` so initial output matches the pretrained model exactly).
    """

    rank: int = 8
    alpha: float = 16.0
    target_modules: Union[str, Tuple[str, ...]] = "attention"
    modules_to_save: Tuple[str, ...] = ()
    exclude_modules: Tuple[str, ...] = ()
    a_initializer: str = "he_uniform"
    b_initializer: str = "zeros"

    def __post_init__(self) -> None:
        if self.rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {self.rank}.")
        if not isinstance(self.target_modules, str):
            self.target_modules = tuple(self.target_modules)
        self.modules_to_save = tuple(self.modules_to_save)
        self.exclude_modules = tuple(self.exclude_modules)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if not isinstance(d["target_modules"], str):
            d["target_modules"] = list(d["target_modules"])
        d["modules_to_save"] = list(d["modules_to_save"])
        d["exclude_modules"] = list(d["exclude_modules"])
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LoraConfig":
        valid = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in d.items() if k in valid}
        if "target_modules" in filtered and isinstance(filtered["target_modules"], list):
            filtered["target_modules"] = tuple(filtered["target_modules"])
        if "modules_to_save" in filtered:
            filtered["modules_to_save"] = tuple(filtered["modules_to_save"])
        if "exclude_modules" in filtered:
            filtered["exclude_modules"] = tuple(filtered["exclude_modules"])
        return cls(**filtered)


def canonical_weight_path(weight: Any) -> str:
    """Returns a root-model-name-independent canonical path for a Keras weight."""
    raw = str(getattr(weight, "path", getattr(weight, "name", "")))
    parts = raw.split("/")
    if len(parts) > 1:
        return "/".join(parts[1:])
    return raw


def iter_model_layers(
    root: keras.layers.Layer,
) -> Iterator[Tuple[str, keras.layers.Layer]]:
    """Yields `(canonical_path, layer)` for every unique sublayer in `root`."""
    visited = set()

    def _walk(obj: Any, prefix: str) -> Iterator[Tuple[str, keras.layers.Layer]]:
        if isinstance(obj, keras.layers.Layer):
            oid = id(obj)
            if oid in visited:
                return
            visited.add(oid)
            if obj is not root:
                yield prefix, obj
            # Traverse child layers in deterministic attribute/sublayer order
            seen_children = set()
            for attr_name, attr_val in obj.__dict__.items():
                if attr_name.startswith("_"):
                    continue
                if isinstance(attr_val, keras.layers.Layer) and attr_val is not obj:
                    seen_children.add(id(attr_val))
                    child_prefix = f"{prefix}/{attr_val.name}" if prefix else attr_val.name
                    yield from _walk(attr_val, child_prefix)
                elif isinstance(attr_val, (list, tuple)):
                    for item in attr_val:
                        if isinstance(item, keras.layers.Layer) and item is not obj:
                            seen_children.add(id(item))
                            child_prefix = f"{prefix}/{item.name}" if prefix else item.name
                            yield from _walk(item, child_prefix)
                elif isinstance(attr_val, dict):
                    for item in attr_val.values():
                        if isinstance(item, keras.layers.Layer) and item is not obj:
                            seen_children.add(id(item))
                            child_prefix = f"{prefix}/{item.name}" if prefix else item.name
                            yield from _walk(item, child_prefix)
            # Also catch any sublayers tracked only in `_layers`
            for sub in getattr(obj, "_layers", []):
                if isinstance(sub, keras.layers.Layer) and id(sub) not in seen_children:
                    child_prefix = f"{prefix}/{sub.name}" if prefix else sub.name
                    yield from _walk(sub, child_prefix)

    yield from _walk(root, "")


def _matches_any_pattern(path: str, leaf: str, patterns: Sequence[str]) -> bool:
    for pat in patterns:
        if not pat:
            continue
        if leaf == pat or pat in path.split("/"):
            return True
        if len(pat) >= 3 and (pat in leaf or pat in path):
            return True
        if any(ch in pat for ch in ".*+?[]()^$|"):
            if re.search(pat, path):
                return True
    return False


def _matches_target(path: str, leaf: str, target_modules: Union[str, Sequence[str]]) -> bool:
    if isinstance(target_modules, str):
        key = target_modules.lower()
        if key == "all_linear":
            return True
        if key == "attention":
            if leaf in _ATTENTION_EXACT_LEAVES:
                return True
            for sub in _ATTENTION_SUBSTRINGS:
                if sub in leaf:
                    return True
            return False
        return _matches_any_pattern(path, leaf, [target_modules])
    return _matches_any_pattern(path, leaf, target_modules)


def count_trainable_params(model: keras.Model) -> Dict[str, Any]:
    """Returns parameter counts (`trainable_params`, `total_params`, `trainable_pct`)."""
    trainable = int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))
    non_trainable = int(sum(int(np.prod(w.shape)) for w in model.non_trainable_weights))
    total = trainable + non_trainable
    pct = (100.0 * trainable / total) if total > 0 else 0.0
    return {
        "trainable_params": trainable,
        "non_trainable_params": non_trainable,
        "total_params": total,
        "trainable_pct": pct,
    }


def freeze_backbone(
    model: keras.Model,
    trainable_modules: Sequence[str] = DEFAULT_HEAD_MODULES,
) -> Dict[str, Any]:
    """Freezes all model weights except layers matching `trainable_modules`."""
    for w in model.weights:
        w.trainable = False
    for path, layer in iter_model_layers(model):
        if _matches_any_pattern(path, layer.name, trainable_modules):
            for w in layer.weights:
                w.trainable = True
    return count_trainable_params(model)


def unfreeze_all(model: keras.Model) -> Dict[str, Any]:
    """Unfreezes all weights on `model` (excluding disabled LoRA placeholders)."""
    for path, layer in iter_model_layers(model):
        lora_active = bool(getattr(layer, "lora_enabled", False))
        for w in layer.weights:
            if w.name in ("lora_kernel_a", "lora_kernel_b") and not lora_active:
                w.trainable = False
            else:
                w.trainable = True
    for w in model.weights:
        if w.name not in ("lora_kernel_a", "lora_kernel_b"):
            w.trainable = True
    return count_trainable_params(model)


def apply_lora(
    model: keras.Model,
    config: Optional[LoraConfig] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Enables Keras 3 native LoRA on matching `Dense` layers of `model`.

    Freezes all base weights (including biases and norms), enables native
    `Dense.enable_lora(rank, lora_alpha=...)` on target layers, and keeps
    `config.modules_to_save` fully trainable.
    """
    if config is None:
        config = LoraConfig(**kwargs)
    elif kwargs:
        d = config.to_dict()
        d.update(kwargs)
        config = LoraConfig.from_dict(d)

    if not model.weights:
        if hasattr(model, "_ensure_built"):
            model._ensure_built()
        else:
            model.build()

    # 1. Freeze every existing weight first (keeps containers trainable=True so
    #    nested LoRA variables remain visible in model.trainable_weights!)
    for w in model.weights:
        w.trainable = False

    matched_layers: List[str] = []
    saved_module_layers: List[str] = []
    exclude_set = tuple(config.exclude_modules) + tuple(config.modules_to_save)

    # 2. Apply Keras 3 native LoRA to matching Dense layers
    for path, layer in iter_model_layers(model):
        is_save_module = bool(
            config.modules_to_save
            and _matches_any_pattern(path, layer.name, config.modules_to_save)
        )
        if is_save_module:
            for w in layer.weights:
                w.trainable = True
            saved_module_layers.append(path)
            continue

        if not isinstance(layer, layers.Dense):
            continue
        if exclude_set and _matches_any_pattern(path, layer.name, exclude_set):
            continue
        if not _matches_target(path, layer.name, config.target_modules):
            continue
        if not layer.built:
            continue

        if not getattr(layer, "lora_enabled", False):
            layer.enable_lora(
                rank=int(config.rank),
                lora_alpha=float(config.alpha),
                a_initializer=config.a_initializer,
                b_initializer=config.b_initializer,
            )
        # Ensure base kernel + bias remain frozen while LoRA A/B are trainable
        if getattr(layer, "_kernel", None) is not None:
            layer._kernel.trainable = False
        if getattr(layer, "bias", None) is not None:
            layer.bias.trainable = False
        layer.lora_kernel_a.trainable = True
        layer.lora_kernel_b.trainable = True
        matched_layers.append(path)

    # Fallback: if `"attention"` matched nothing (e.g. a small custom GNN), try `"all_linear"`
    if not matched_layers and config.target_modules == "attention":
        fallback_cfg = LoraConfig(
            rank=config.rank,
            alpha=config.alpha,
            target_modules="all_linear",
            modules_to_save=config.modules_to_save,
            exclude_modules=config.exclude_modules,
            a_initializer=config.a_initializer,
            b_initializer=config.b_initializer,
        )
        return apply_lora(model, fallback_cfg)

    model._lora_config = config
    stats = count_trainable_params(model)
    stats["matched_layers"] = matched_layers
    stats["modules_to_save"] = saved_module_layers
    return stats


def merge_lora(model: keras.Model) -> int:
    """Merges active LoRA updates permanently into base `Dense` kernels.

    Computes `W <- W + (alpha / rank) * (A @ B)` on every LoRA-enabled `Dense`
    layer, zeroes the adapter matrices, and sets `lora_enabled = False` for
    zero-overhead inference and clean full-model export.

    Returns:
        Number of merged LoRA layers.
    """
    merged_count = 0
    for _, layer in iter_model_layers(model):
        if isinstance(layer, layers.Dense) and getattr(layer, "lora_enabled", False):
            merged_kernel = ops.convert_to_numpy(layer.kernel).astype(np.float32)
            layer._kernel.assign(merged_kernel)
            layer.lora_kernel_a.assign(
                np.zeros(tuple(layer.lora_kernel_a.shape), dtype=np.float32)
            )
            layer.lora_kernel_b.assign(
                np.zeros(tuple(layer.lora_kernel_b.shape), dtype=np.float32)
            )
            layer.lora_kernel_a.trainable = False
            layer.lora_kernel_b.trainable = False
            layer.lora_enabled = False
            merged_count += 1
    model._lora_config = None
    return merged_count


def has_active_lora(model: keras.Model) -> bool:
    """Returns `True` if any sublayer on `model` currently has LoRA enabled."""
    for _, layer in iter_model_layers(model):
        if getattr(layer, "lora_enabled", False):
            return True
    return False


def save_lora_weights(
    model: keras.Model,
    save_dir: str,
    base_model_id: Optional[str] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Saves ONLY LoRA adapter weights + `modules_to_save` weights to `save_dir`.

    Writes:
      - `adapter_config.json`: LoRA config, base model ID, model class, and arch config.
      - `adapter.weights.h5`: Compact HDF5 containing only LoRA A/B and saved-module tensors.
    """
    os.makedirs(save_dir, exist_ok=True)
    lora_cfg: Optional[LoraConfig] = getattr(model, "_lora_config", None)
    if lora_cfg is None:
        raise ValueError(
            "Model does not have LoRA enabled. Call `model.enable_lora(...)` first."
        )

    weights_to_save: Dict[str, np.ndarray] = {}
    saved_modules = lora_cfg.modules_to_save

    for path, layer in iter_model_layers(model):
        if isinstance(layer, layers.Dense) and getattr(layer, "lora_enabled", False):
            weights_to_save[canonical_weight_path(layer.lora_kernel_a)] = (
                ops.convert_to_numpy(layer.lora_kernel_a).astype(np.float32)
            )
            weights_to_save[canonical_weight_path(layer.lora_kernel_b)] = (
                ops.convert_to_numpy(layer.lora_kernel_b).astype(np.float32)
            )
        elif saved_modules and _matches_any_pattern(path, layer.name, saved_modules):
            for w in layer.weights:
                weights_to_save[canonical_weight_path(w)] = ops.convert_to_numpy(w).astype(
                    np.float32
                )

    h5_path = os.path.join(save_dir, "adapter.weights.h5")
    with h5py.File(h5_path, "w") as hf:
        for k, arr in weights_to_save.items():
            hf.create_dataset(k, data=arr)

    model_cfg = model.config.to_dict() if hasattr(model, "config") and hasattr(model.config, "to_dict") else {}
    resolved_base = (
        base_model_id
        or getattr(model, "_pretrained_source", None)
        or getattr(model, "DEFAULT_PRETRAINED_PRESET", None)
    )
    meta: Dict[str, Any] = {
        "format": "keras_bio_lora_v1",
        "base_model_id": resolved_base,
        "model_class": type(model).__name__,
        "model_module": type(model).__module__,
        "model_config": model_cfg,
        "lora_config": lora_cfg.to_dict(),
        "num_tensors": len(weights_to_save),
    }
    if extra_metadata:
        meta.update(extra_metadata)

    cfg_path = os.path.join(save_dir, "adapter_config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return save_dir


def load_lora_weights(model: keras.Model, load_dir: str) -> Dict[str, Any]:
    """Loads a saved LoRA adapter (`adapter_config.json` + `adapter.weights.h5`) into `model`."""
    cfg_path = os.path.join(load_dir, "adapter_config.json")
    h5_path = os.path.join(load_dir, "adapter.weights.h5")
    if not os.path.isfile(cfg_path) or not os.path.isfile(h5_path):
        raise FileNotFoundError(
            f"Expected 'adapter_config.json' and 'adapter.weights.h5' in {load_dir!r}."
        )

    with open(cfg_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    lora_cfg = LoraConfig.from_dict(meta["lora_config"])

    if not has_active_lora(model):
        apply_lora(model, lora_cfg)

    # Index all live weights by canonical path
    weight_map: Dict[str, Any] = {
        canonical_weight_path(w): w for w in model.weights
    }

    loaded = 0
    missing: List[str] = []
    with h5py.File(h5_path, "r") as hf:
        def _visit(name: str, obj: Any) -> None:
            nonlocal loaded
            if isinstance(obj, h5py.Dataset):
                if name in weight_map:
                    arr = np.asarray(obj[()], dtype=np.float32)
                    target = weight_map[name]
                    if tuple(arr.shape) != tuple(target.shape):
                        raise ValueError(
                            f"Adapter weight shape mismatch for '{name}': "
                            f"file has {arr.shape}, model expects {tuple(target.shape)}."
                        )
                    target.assign(arr)
                    loaded += 1
                else:
                    missing.append(name)

        hf.visititems(_visit)

    if missing:
        raise KeyError(
            f"Adapter weights in {h5_path!r} did not match model layers: {missing[:5]}"
        )
    return {"loaded_tensors": loaded, "metadata": meta}


__all__ = [
    "DEFAULT_HEAD_MODULES",
    "LoraConfig",
    "apply_lora",
    "canonical_weight_path",
    "count_trainable_params",
    "freeze_backbone",
    "has_active_lora",
    "iter_model_layers",
    "load_lora_weights",
    "merge_lora",
    "save_lora_weights",
    "unfreeze_all",
]
