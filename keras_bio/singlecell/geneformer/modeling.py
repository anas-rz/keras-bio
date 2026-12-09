"""Geneformer single-cell transcriptomics models for keras-bio.

Modular Keras 3 models supporting TensorFlow, PyTorch, and JAX:
- GeneformerModel: BERT encoder backbone with `.embed_cells(...)` & `.in_silico_perturbation(...)`
- GeneformerForMaskedLM: Masked gene modeling + `.predict_masked_genes(...)`
- GeneformerForSequenceClassification: Cell-type / disease-state classifier
- GeneformerForTokenClassification: Per-gene dosage-sensitivity / network regulator classifier
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import keras
from keras import layers, ops
import numpy as np

from keras_bio.hub import KerasBioHubMixin
from keras_bio.singlecell.geneformer.config import GeneformerConfig
from keras_bio.singlecell.geneformer.layers import (
    GeneformerEmbeddings,
    GeneformerLMHead,
    GeneformerLayer,
    GeneformerPooler,
)
from keras_bio.singlecell.geneformer.tokenizer import GeneformerTokenizer


def _unpack_inputs(inputs: Any) -> Tuple[Any, Any, Any, Any]:
    if isinstance(inputs, dict):
        return (
            inputs.get("input_ids"),
            inputs.get("attention_mask", None),
            inputs.get("token_type_ids", None),
            inputs.get("position_ids", None),
        )
    if isinstance(inputs, (list, tuple)):
        return (
            inputs[0],
            inputs[1] if len(inputs) > 1 else None,
            inputs[2] if len(inputs) > 2 else None,
            inputs[3] if len(inputs) > 3 else None,
        )
    return inputs, None, None, None


def _extract_ids_shape(input_shape: Any) -> Any:
    if isinstance(input_shape, dict):
        return input_shape.get("input_ids", (None, None))
    if isinstance(input_shape, (list, tuple)) and len(input_shape) > 0 and isinstance(
        input_shape[0], (list, tuple)
    ):
        return input_shape[0]
    return input_shape


def _resolve_config(
    config: Optional[GeneformerConfig], kwargs: Dict[str, Any]
) -> GeneformerConfig:
    if config is not None:
        return config
    valid = set(GeneformerConfig.__dataclass_fields__.keys())
    cfg_kwargs = {k: kwargs.pop(k) for k in list(kwargs.keys()) if k in valid}
    return GeneformerConfig(**cfg_kwargs) if cfg_kwargs else GeneformerConfig()


@keras.saving.register_keras_serializable(package="keras_bio")
class GeneformerModel(KerasBioHubMixin, keras.Model):
    """Geneformer BERT Transformer encoder backbone for single-cell RNA-seq.

    Args:
        config: Optional `GeneformerConfig`. Defaults to `geneformer_v1_10m`.
        add_pooling_layer: Whether to attach the BERT `[CLS]` tanh pooler.
    """

    CONFIG_CLASS = GeneformerConfig
    DEFAULT_PRETRAINED_PRESET = "geneformer_v1_10m"

    def __init__(
        self,
        config: Optional[GeneformerConfig] = None,
        add_pooling_layer: bool = False,
        **kwargs: Any,
    ):
        config = _resolve_config(config, kwargs)
        super().__init__(**kwargs)
        self.config = config
        self.add_pooling_layer = add_pooling_layer

        self.embeddings = GeneformerEmbeddings(config, name="embeddings")
        self.encoder_layers = [
            GeneformerLayer(config, name=f"layer_{i}")
            for i in range(config.num_hidden_layers)
        ]
        self.pooler = (
            GeneformerPooler(config, name="pooler") if add_pooling_layer else None
        )

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        ids_shape = _extract_ids_shape(input_shape)
        if not self.embeddings.built:
            self.embeddings.build(ids_shape)
        embed_shape = (*ids_shape, self.config.hidden_size)
        for layer in self.encoder_layers:
            if not layer.built:
                layer.build(embed_shape)
        if self.pooler is not None and not self.pooler.built:
            self.pooler.build(embed_shape)
        super().build(input_shape)

    def call(
        self,
        inputs: Any,
        attention_mask: Optional[keras.KerasTensor] = None,
        token_type_ids: Optional[keras.KerasTensor] = None,
        position_ids: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> Dict[str, Any]:
        input_ids, in_mask, in_types, in_pos = _unpack_inputs(inputs)
        if attention_mask is None:
            attention_mask = in_mask
        if token_type_ids is None:
            token_type_ids = in_types
        if position_ids is None:
            position_ids = in_pos

        hidden_states = self.embeddings(
            input_ids,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            training=training,
        )

        all_hidden_states = [] if output_hidden_states else None
        all_attentions = [] if output_attentions else None

        for layer in self.encoder_layers:
            if output_hidden_states:
                all_hidden_states.append(hidden_states)

            if output_attentions:
                hidden_states, attn_probs = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    training=training,
                    output_attentions=True,
                )
                all_attentions.append(attn_probs)
            else:
                hidden_states = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    training=training,
                    output_attentions=False,
                )

        if output_hidden_states:
            all_hidden_states.append(hidden_states)

        result: Dict[str, Any] = {"last_hidden_state": hidden_states}
        if self.pooler is not None:
            result["pooler_output"] = self.pooler(hidden_states)
        if output_hidden_states:
            result["hidden_states"] = all_hidden_states
        if output_attentions:
            result["attentions"] = all_attentions
        return result

    def embed_cells(
        self,
        inputs: Dict[str, Any],
        layer_index: int = -2,
        pooling: str = "mean",
        normalize: bool = False,
    ) -> keras.KerasTensor:
        """Extracts cell-level embeddings following Geneformer conventions.

        Args:
            inputs: Dict containing `"input_ids"` and optional `"attention_mask"`.
            layer_index: Encoder layer to extract (`-2` = penultimate layer,
                recommended by Theodoris et al. *Nature* 2023; `-1` = final layer).
            pooling: `"mean"` (masked mean over non-padding gene tokens),
                `"cls"` (first token, for V2), or `"none"` (per-gene embeddings).
            normalize: Whether to L2-normalize cell embeddings.

        Returns:
            Cell embeddings tensor `(n_cells, hidden_size)` or per-gene tensor.
        """
        need_all = layer_index != -1
        out = self(
            inputs,
            training=False,
            output_hidden_states=need_all,
        )
        hidden = out["hidden_states"][layer_index] if need_all else out["last_hidden_state"]

        if pooling == "none":
            return hidden
        if pooling == "cls":
            pooled = hidden[:, 0, :]
        elif pooling == "mean":
            mask = inputs.get("attention_mask", None)
            if mask is not None:
                m = ops.cast(ops.expand_dims(mask, axis=-1), hidden.dtype)
                pooled = ops.sum(hidden * m, axis=1) / ops.maximum(ops.sum(m, axis=1), 1e-9)
            else:
                pooled = ops.mean(hidden, axis=1)
        else:
            raise ValueError(
                f"Unsupported pooling '{pooling}'. Expected 'mean', 'cls', or 'none'."
            )

        if normalize:
            norm = ops.sqrt(
                ops.maximum(ops.sum(ops.square(pooled), axis=-1, keepdims=True), 1e-12)
            )
            pooled = pooled / norm
        return pooled

    def in_silico_perturbation(
        self,
        cell_token_lists: Sequence[Sequence[int]],
        tokenizer: GeneformerTokenizer,
        delete_genes: Optional[Sequence[Union[str, int]]] = None,
        overexpress_genes: Optional[Sequence[Union[str, int]]] = None,
        target_state_embedding: Optional[np.ndarray] = None,
        layer_index: int = -2,
        pooling: str = "mean",
    ) -> Dict[str, Any]:
        """Performs *in silico* gene knockout or overexpression perturbation analysis.

        Computes cell embeddings before and after deleting/overexpressing specified
        genes and reports cosine similarity, cosine shift (`1 - cos_sim`), and
        optional shift toward a target biological state embedding (e.g., disease -> healthy).

        Returns:
            Dict containing `baseline_embeddings`, `perturbed_embeddings`,
            `cosine_similarity`, `cosine_shift`, `mean_cosine_shift`, and
            optionally `shift_toward_target` / `mean_shift_toward_target`.
        """
        base_batch = tokenizer.pad_sequences(cell_token_lists, padding=True, return_tensors="np")
        pert_lists = [
            tokenizer.perturb_cell_tokens(
                seq,
                delete_genes=delete_genes,
                overexpress_genes=overexpress_genes,
            )
            for seq in cell_token_lists
        ]
        pert_batch = tokenizer.pad_sequences(pert_lists, padding=True, return_tensors="np")

        base_emb = ops.convert_to_numpy(
            self.embed_cells(base_batch, layer_index=layer_index, pooling=pooling, normalize=True)
        )
        pert_emb = ops.convert_to_numpy(
            self.embed_cells(pert_batch, layer_index=layer_index, pooling=pooling, normalize=True)
        )

        cos_sim = np.sum(base_emb * pert_emb, axis=-1)
        cos_shift = 1.0 - cos_sim

        result: Dict[str, Any] = {
            "baseline_embeddings": base_emb,
            "perturbed_embeddings": pert_emb,
            "cosine_similarity": cos_sim,
            "cosine_shift": cos_shift,
            "mean_cosine_shift": float(np.mean(cos_shift)),
        }

        if target_state_embedding is not None:
            tgt = np.asarray(target_state_embedding, dtype=np.float32).reshape(-1)
            tgt = tgt / max(float(np.linalg.norm(tgt)), 1e-12)
            base_to_tgt = base_emb @ tgt
            pert_to_tgt = pert_emb @ tgt
            shift_to_tgt = pert_to_tgt - base_to_tgt
            result["shift_toward_target"] = shift_to_tgt
            result["mean_shift_toward_target"] = float(np.mean(shift_to_tgt))

        return result

    @classmethod
    def from_hf(
        cls,
        hf_id: str = "ctheodoris/Geneformer",
        subfolder: Optional[str] = "Geneformer-V1-10M",
        **kwargs: Any,
    ) -> "GeneformerModel":
        """Loads a pretrained Geneformer encoder backbone from Hugging Face Hub."""
        from keras_bio.singlecell.geneformer.convert import load_geneformer_from_hf

        return load_geneformer_from_hf(cls, hf_id=hf_id, subfolder=subfolder, **kwargs)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "config": self.config.to_dict(),
                "add_pooling_layer": self.add_pooling_layer,
            }
        )
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "GeneformerModel":
        cfg = GeneformerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class GeneformerForMaskedLM(KerasBioHubMixin, keras.Model):
    """Geneformer with Masked Language Modeling head for gene expression recovery."""

    CONFIG_CLASS = GeneformerConfig
    DEFAULT_PRETRAINED_PRESET = "geneformer_v1_10m"

    def __init__(self, config: Optional[GeneformerConfig] = None, **kwargs: Any):
        config = _resolve_config(config, kwargs)
        super().__init__(**kwargs)
        self.config = config
        self.bert = GeneformerModel(config, add_pooling_layer=False, name="bert")
        self.lm_head = GeneformerLMHead(config, name="lm_head")

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        ids_shape = _extract_ids_shape(input_shape)
        if not self.bert.built:
            self.bert.build(ids_shape)
        embed_shape = (*ids_shape, self.config.hidden_size)
        if not self.lm_head.built:
            self.lm_head.build(embed_shape)
        super().build(input_shape)

    def call(
        self,
        inputs: Any,
        attention_mask: Optional[keras.KerasTensor] = None,
        token_type_ids: Optional[keras.KerasTensor] = None,
        position_ids: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> Dict[str, Any]:
        outputs = self.bert(
            inputs,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            training=training,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        hidden_states = outputs["last_hidden_state"]
        word_emb = self.bert.embeddings.word_embeddings.embeddings
        logits = self.lm_head(hidden_states, tied_embedding_weights=word_emb)

        result: Dict[str, Any] = {
            "logits": logits,
            "last_hidden_state": hidden_states,
        }
        if output_hidden_states:
            result["hidden_states"] = outputs["hidden_states"]
        if output_attentions:
            result["attentions"] = outputs["attentions"]
        return result

    def predict_masked_genes(
        self,
        token_ids: Sequence[int],
        tokenizer: GeneformerTokenizer,
        top_k: int = 5,
    ) -> List[List[Tuple[str, float]]]:
        """Predicts top-k genes and probabilities at each `<mask>` position in a cell."""
        arr = np.asarray(token_ids, dtype=np.int32).reshape(1, -1)
        mask = (arr != tokenizer.pad_token_id).astype(np.int32)
        logits = self({"input_ids": arr, "attention_mask": mask}, training=False)["logits"]
        probs = ops.convert_to_numpy(ops.softmax(logits, axis=-1))[0]

        mask_positions = np.where(arr[0] == tokenizer.mask_token_id)[0]
        preds: List[List[Tuple[str, float]]] = []
        for pos in mask_positions:
            p = probs[pos]
            top_idx = np.argsort(p)[::-1][:top_k]
            preds.append(
                [(tokenizer.id_to_token.get(int(i), str(i)), float(p[i])) for i in top_idx]
            )
        return preds

    @classmethod
    def from_hf(
        cls,
        hf_id: str = "ctheodoris/Geneformer",
        subfolder: Optional[str] = "Geneformer-V1-10M",
        **kwargs: Any,
    ) -> "GeneformerForMaskedLM":
        """Loads a pretrained Geneformer Masked LM checkpoint from Hugging Face Hub."""
        from keras_bio.singlecell.geneformer.convert import load_geneformer_from_hf

        return load_geneformer_from_hf(cls, hf_id=hf_id, subfolder=subfolder, **kwargs)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "GeneformerForMaskedLM":
        cfg = GeneformerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class GeneformerForSequenceClassification(KerasBioHubMixin, keras.Model):
    """Geneformer cell-level classifier (cell-type annotation, disease state, tissue)."""

    CONFIG_CLASS = GeneformerConfig
    DEFAULT_PRETRAINED_PRESET = "geneformer_v1_10m"

    def __init__(self, config: Optional[GeneformerConfig] = None, **kwargs: Any):
        config = _resolve_config(config, kwargs)
        super().__init__(**kwargs)
        self.config = config
        self.bert = GeneformerModel(config, add_pooling_layer=True, name="bert")
        drop = (
            config.classifier_dropout
            if config.classifier_dropout is not None
            else config.hidden_dropout_prob
        )
        self.dropout = layers.Dropout(drop)
        self.classifier = layers.Dense(
            config.num_labels,
            kernel_initializer=keras.initializers.TruncatedNormal(
                stddev=config.initializer_range
            ),
            name="classifier",
        )

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        ids_shape = _extract_ids_shape(input_shape)
        if not self.bert.built:
            self.bert.build(ids_shape)
        if not self.classifier.built:
            self.classifier.build((ids_shape[0], self.config.hidden_size))
        super().build(input_shape)

    def call(
        self,
        inputs: Any,
        attention_mask: Optional[keras.KerasTensor] = None,
        token_type_ids: Optional[keras.KerasTensor] = None,
        position_ids: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> Dict[str, Any]:
        outputs = self.bert(
            inputs,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            training=training,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        pooled = self.dropout(outputs["pooler_output"], training=training)
        logits = self.classifier(pooled)
        result: Dict[str, Any] = {
            "logits": logits,
            "last_hidden_state": outputs["last_hidden_state"],
        }
        if output_hidden_states:
            result["hidden_states"] = outputs["hidden_states"]
        if output_attentions:
            result["attentions"] = outputs["attentions"]
        return result

    @classmethod
    def from_hf(
        cls,
        hf_id: str = "ctheodoris/Geneformer",
        subfolder: Optional[str] = "Geneformer-V1-10M",
        num_labels: Optional[int] = None,
        **kwargs: Any,
    ) -> "GeneformerForSequenceClassification":
        from keras_bio.singlecell.geneformer.convert import load_geneformer_from_hf

        if num_labels is not None:
            kwargs["num_labels"] = num_labels
        return load_geneformer_from_hf(cls, hf_id=hf_id, subfolder=subfolder, **kwargs)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(
        cls, config: Dict[str, Any]
    ) -> "GeneformerForSequenceClassification":
        cfg = GeneformerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class GeneformerForTokenClassification(KerasBioHubMixin, keras.Model):
    """Geneformer per-gene classifier (dosage sensitivity, chromatin bivalence, TF regulators)."""

    CONFIG_CLASS = GeneformerConfig
    DEFAULT_PRETRAINED_PRESET = "geneformer_v1_10m"

    def __init__(self, config: Optional[GeneformerConfig] = None, **kwargs: Any):
        config = _resolve_config(config, kwargs)
        super().__init__(**kwargs)
        self.config = config
        self.bert = GeneformerModel(config, add_pooling_layer=False, name="bert")
        drop = (
            config.classifier_dropout
            if config.classifier_dropout is not None
            else config.hidden_dropout_prob
        )
        self.dropout = layers.Dropout(drop)
        self.classifier = layers.Dense(
            config.num_labels,
            kernel_initializer=keras.initializers.TruncatedNormal(
                stddev=config.initializer_range
            ),
            name="classifier",
        )

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        ids_shape = _extract_ids_shape(input_shape)
        if not self.bert.built:
            self.bert.build(ids_shape)
        if not self.classifier.built:
            self.classifier.build((*ids_shape, self.config.hidden_size))
        super().build(input_shape)

    def call(
        self,
        inputs: Any,
        attention_mask: Optional[keras.KerasTensor] = None,
        token_type_ids: Optional[keras.KerasTensor] = None,
        position_ids: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> Dict[str, Any]:
        outputs = self.bert(
            inputs,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            training=training,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        seq_out = self.dropout(outputs["last_hidden_state"], training=training)
        logits = self.classifier(seq_out)
        result: Dict[str, Any] = {
            "logits": logits,
            "last_hidden_state": outputs["last_hidden_state"],
        }
        if output_hidden_states:
            result["hidden_states"] = outputs["hidden_states"]
        if output_attentions:
            result["attentions"] = outputs["attentions"]
        return result

    @classmethod
    def from_hf(
        cls,
        hf_id: str = "ctheodoris/Geneformer",
        subfolder: Optional[str] = "Geneformer-V1-10M",
        num_labels: Optional[int] = None,
        **kwargs: Any,
    ) -> "GeneformerForTokenClassification":
        from keras_bio.singlecell.geneformer.convert import load_geneformer_from_hf

        if num_labels is not None:
            kwargs["num_labels"] = num_labels
        return load_geneformer_from_hf(cls, hf_id=hf_id, subfolder=subfolder, **kwargs)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(
        cls, config: Dict[str, Any]
    ) -> "GeneformerForTokenClassification":
        cfg = GeneformerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)
