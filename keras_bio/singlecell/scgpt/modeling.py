"""scGPT single-cell foundation models for keras-bio.

Modular Keras 3 models supporting TensorFlow, PyTorch, and JAX:
- ScGPTModel: Gene + continuous/binned expression encoder + Transformer backbone + `.embed_cells(...)`
- ScGPTForExpressionPrediction: Backbone + `ExprDecoder` (+ optional `MVCDecoder`) for masked expression imputation & perturbation
- ScGPTForCellClassification: Backbone + `ClsDecoder` for single-cell type annotation
"""

from typing import Any, Dict, Optional, Sequence, Tuple

import keras
from keras import ops
import numpy as np

from keras_bio.hub import KerasBioHubMixin
from keras_bio.singlecell.scgpt.config import ScGPTConfig
from keras_bio.singlecell.scgpt.layers import (
    ScGPTBatchEncoder,
    ScGPTCategoryValueEncoder,
    ScGPTClsDecoder,
    ScGPTContinuousValueEncoder,
    ScGPTExprDecoder,
    ScGPTGeneEncoder,
    ScGPTMVCDecoder,
    ScGPTTransformerBlock,
)
from keras_bio.singlecell.scgpt.tokenizer import ScGPTTokenizer


def _resolve_config(
    config: Optional[ScGPTConfig], kwargs: Dict[str, Any]
) -> ScGPTConfig:
    if config is not None:
        return config
    valid = set(ScGPTConfig.__dataclass_fields__.keys())
    cfg_kwargs = {k: kwargs.pop(k) for k in list(kwargs.keys()) if k in valid}
    return ScGPTConfig(**cfg_kwargs) if cfg_kwargs else ScGPTConfig()


def _unpack_scgpt_inputs(inputs: Any) -> Tuple[Any, Any, Any, Any]:
    if isinstance(inputs, dict):
        return (
            inputs.get("gene_ids"),
            inputs.get("values"),
            inputs.get("attention_mask", None),
            inputs.get("batch_labels", None),
        )
    if isinstance(inputs, (list, tuple)):
        return (
            inputs[0],
            inputs[1],
            inputs[2] if len(inputs) > 2 else None,
            inputs[3] if len(inputs) > 3 else None,
        )
    raise TypeError(
        "scGPT expects a dict with 'gene_ids' and 'values' (or a tuple of tensors)."
    )


def _extract_cell_embedding(
    hidden_states: keras.KerasTensor,
    attention_mask: Optional[keras.KerasTensor],
    style: str = "cls",
) -> keras.KerasTensor:
    if style == "cls":
        return hidden_states[:, 0, :]
    if style in ("avg-pool", "mean"):
        if attention_mask is not None:
            m = ops.cast(ops.expand_dims(attention_mask, axis=-1), hidden_states.dtype)
            return ops.sum(hidden_states * m, axis=1) / ops.maximum(
                ops.sum(m, axis=1), 1e-9
            )
        return ops.mean(hidden_states, axis=1)
    raise ValueError(
        f"Unsupported cell_emb_style '{style}'. Choose 'cls' or 'avg-pool'."
    )


@keras.saving.register_keras_serializable(package="keras_bio")
class ScGPTModel(KerasBioHubMixin, keras.Model):
    """scGPT single-cell Transformer encoder backbone (gene + expression + optional batch)."""

    CONFIG_CLASS = ScGPTConfig
    DEFAULT_PRETRAINED_PRESET = "scgpt_human"

    def __init__(self, config: Optional[ScGPTConfig] = None, **kwargs: Any):
        config = _resolve_config(config, kwargs)
        super().__init__(**kwargs)
        self.config = config

        self.gene_encoder = ScGPTGeneEncoder(config, name="gene_encoder")
        if config.input_emb_style == "continuous":
            self.value_encoder = ScGPTContinuousValueEncoder(
                config, name="value_encoder"
            )
        elif config.input_emb_style == "category":
            self.value_encoder = ScGPTCategoryValueEncoder(
                config, name="value_encoder"
            )
        else:
            raise ValueError(
                f"Unsupported input_emb_style '{config.input_emb_style}'. "
                "Expected 'continuous' or 'category'."
            )

        self.batch_encoder = (
            ScGPTBatchEncoder(config, name="batch_encoder")
            if config.use_batch_labels
            else None
        )
        self.transformer_layers = [
            ScGPTTransformerBlock(config, name=f"layer_{i}")
            for i in range(config.num_hidden_layers)
        ]

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        ids_shape = (
            input_shape.get("gene_ids", (None, None))
            if isinstance(input_shape, dict)
            else input_shape[0]
        )
        if not self.gene_encoder.built:
            self.gene_encoder.build(ids_shape)
        if not self.value_encoder.built:
            self.value_encoder.build(ids_shape)
        if self.batch_encoder is not None and not self.batch_encoder.built:
            self.batch_encoder.build((ids_shape[0],))
        embed_shape = (*ids_shape, self.config.hidden_size)
        for layer in self.transformer_layers:
            if not layer.built:
                layer.build(embed_shape)
        super().build(input_shape)

    def call(
        self,
        inputs: Any,
        training: Optional[bool] = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> Dict[str, Any]:
        gene_ids, values, attention_mask, batch_labels = _unpack_scgpt_inputs(inputs)

        gene_embs = self.gene_encoder(gene_ids)
        value_embs = self.value_encoder(values, training=training)
        hidden = gene_embs + value_embs

        if self.batch_encoder is not None and batch_labels is not None:
            b_emb = self.batch_encoder(batch_labels)  # (B, D)
            hidden = hidden + ops.expand_dims(b_emb, axis=1)

        all_hidden = [] if output_hidden_states else None
        all_attns = [] if output_attentions else None

        for layer in self.transformer_layers:
            if output_hidden_states:
                all_hidden.append(hidden)
            if output_attentions:
                hidden, probs = layer(
                    hidden,
                    attention_mask=attention_mask,
                    training=training,
                    output_attentions=True,
                )
                all_attns.append(probs)
            else:
                hidden = layer(
                    hidden,
                    attention_mask=attention_mask,
                    training=training,
                    output_attentions=False,
                )

        if output_hidden_states:
            all_hidden.append(hidden)

        cell_emb = _extract_cell_embedding(
            hidden, attention_mask, style=self.config.cell_emb_style
        )
        result: Dict[str, Any] = {
            "last_hidden_state": hidden,
            "cell_emb": cell_emb,
            "gene_embs": gene_embs,
        }
        if output_hidden_states:
            result["hidden_states"] = all_hidden
        if output_attentions:
            result["attentions"] = all_attns
        return result

    def embed_cells(
        self,
        inputs: Dict[str, Any],
        pooling: Optional[str] = None,
        normalize: bool = True,
    ) -> keras.KerasTensor:
        """Extracts cell-level embeddings (L2-normalized by default as in scGPT)."""
        out = self(inputs, training=False)
        style = pooling if pooling is not None else self.config.cell_emb_style
        emb = _extract_cell_embedding(
            out["last_hidden_state"], inputs.get("attention_mask"), style=style
        )
        if normalize:
            norm = ops.sqrt(
                ops.maximum(ops.sum(ops.square(emb), axis=-1, keepdims=True), 1e-12)
            )
            emb = emb / norm
        return emb

    @classmethod
    def from_hf(
        cls,
        hf_id: str = "tdc/scGPT",
        **kwargs: Any,
    ) -> "ScGPTModel":
        """Loads a pretrained scGPT backbone from Hugging Face Hub."""
        from keras_bio.singlecell.scgpt.convert import load_scgpt_from_hf

        return load_scgpt_from_hf(cls, hf_id=hf_id, **kwargs)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ScGPTModel":
        return cls(config=ScGPTConfig.from_dict(config.pop("config")), **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ScGPTForExpressionPrediction(KerasBioHubMixin, keras.Model):
    """scGPT backbone + `ExprDecoder` (+ optional `MVCDecoder`) for masked expression & perturbation."""

    CONFIG_CLASS = ScGPTConfig
    DEFAULT_PRETRAINED_PRESET = "scgpt_human"

    def __init__(self, config: Optional[ScGPTConfig] = None, **kwargs: Any):
        config = _resolve_config(config, kwargs)
        super().__init__(**kwargs)
        self.config = config
        self.scgpt = ScGPTModel(config, name="scgpt")
        self.expr_decoder = ScGPTExprDecoder(config, name="expr_decoder")
        self.mvc_decoder = (
            ScGPTMVCDecoder(config, name="mvc_decoder")
            if config.use_mvc_decoder
            else None
        )

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        ids_shape = (
            input_shape.get("gene_ids", (None, None))
            if isinstance(input_shape, dict)
            else input_shape[0]
        )
        if not self.scgpt.built:
            self.scgpt.build(input_shape)
        embed_shape = (*ids_shape, self.config.hidden_size)
        if not self.expr_decoder.built:
            self.expr_decoder.build(embed_shape)
        if self.mvc_decoder is not None and not self.mvc_decoder.built:
            self.mvc_decoder.build(embed_shape)
        super().build(input_shape)

    def call(
        self,
        inputs: Any,
        training: Optional[bool] = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> Dict[str, Any]:
        out = self.scgpt(
            inputs,
            training=training,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        dec = self.expr_decoder(out["last_hidden_state"])
        result: Dict[str, Any] = {
            "expr_pred": dec["pred"],
            "cell_emb": out["cell_emb"],
            "last_hidden_state": out["last_hidden_state"],
        }
        if "zero_probs" in dec:
            result["zero_probs"] = dec["zero_probs"]
        if self.mvc_decoder is not None:
            result["mvc_pred"] = self.mvc_decoder(out["cell_emb"], out["gene_embs"])
        if output_hidden_states:
            result["hidden_states"] = out["hidden_states"]
        if output_attentions:
            result["attentions"] = out["attentions"]
        return result

    def impute_masked_expression(
        self,
        expression_matrix: np.ndarray,
        gene_names: Sequence[str],
        mask_genes: Sequence[str],
        tokenizer: ScGPTTokenizer,
    ) -> Dict[str, np.ndarray]:
        """Masks target genes with `mask_value=-1` and predicts their expression values."""
        batch = tokenizer.encode_matrix(
            expression_matrix,
            gene_names,
            include_zero_genes=True,
            append_cls=True,
            return_tensors="np",
        )
        mask_ids = {
            tid
            for g in mask_genes
            if (tid := tokenizer.resolve_gene(g)) is not None
        }
        masked_vals = batch["values"].copy()
        for tid in mask_ids:
            masked_vals[batch["gene_ids"] == tid] = tokenizer.mask_value

        pred = ops.convert_to_numpy(
            self(
                {
                    "gene_ids": batch["gene_ids"],
                    "values": masked_vals,
                    "attention_mask": batch["attention_mask"],
                },
                training=False,
            )["expr_pred"]
        )
        out: Dict[str, np.ndarray] = {}
        for g in mask_genes:
            tid = tokenizer.resolve_gene(g)
            if tid is None:
                continue
            pos = np.where(batch["gene_ids"][0] == tid)[0]
            if pos.size > 0:
                out[g] = pred[:, int(pos[0])]
        return out

    @classmethod
    def from_hf(
        cls,
        hf_id: str = "tdc/scGPT",
        **kwargs: Any,
    ) -> "ScGPTForExpressionPrediction":
        """Loads pretrained scGPT (`tdc/scGPT` whole-human) into Keras 3."""
        from keras_bio.singlecell.scgpt.convert import load_scgpt_from_hf

        return load_scgpt_from_hf(cls, hf_id=hf_id, **kwargs)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ScGPTForExpressionPrediction":
        return cls(config=ScGPTConfig.from_dict(config.pop("config")), **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ScGPTForCellClassification(KerasBioHubMixin, keras.Model):
    """scGPT backbone + `ScGPTClsDecoder` for single-cell type annotation."""

    CONFIG_CLASS = ScGPTConfig
    DEFAULT_PRETRAINED_PRESET = "scgpt_human"

    def __init__(self, config: Optional[ScGPTConfig] = None, **kwargs: Any):
        config = _resolve_config(config, kwargs)
        super().__init__(**kwargs)
        self.config = config
        self.scgpt = ScGPTModel(config, name="scgpt")
        self.cls_decoder = ScGPTClsDecoder(config, name="cls_decoder")

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        ids_shape = (
            input_shape.get("gene_ids", (None, None))
            if isinstance(input_shape, dict)
            else input_shape[0]
        )
        if not self.scgpt.built:
            self.scgpt.build(input_shape)
        if not self.cls_decoder.built:
            self.cls_decoder.build((ids_shape[0], self.config.hidden_size))
        super().build(input_shape)

    def call(
        self,
        inputs: Any,
        training: Optional[bool] = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> Dict[str, Any]:
        out = self.scgpt(
            inputs,
            training=training,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        logits = self.cls_decoder(out["cell_emb"])
        result: Dict[str, Any] = {
            "logits": logits,
            "cell_emb": out["cell_emb"],
            "last_hidden_state": out["last_hidden_state"],
        }
        if output_hidden_states:
            result["hidden_states"] = out["hidden_states"]
        if output_attentions:
            result["attentions"] = out["attentions"]
        return result

    @classmethod
    def from_hf(
        cls,
        hf_id: str = "tdc/scGPT",
        num_labels: Optional[int] = None,
        **kwargs: Any,
    ) -> "ScGPTForCellClassification":
        from keras_bio.singlecell.scgpt.convert import load_scgpt_from_hf

        if num_labels is not None:
            kwargs["num_labels"] = num_labels
        return load_scgpt_from_hf(cls, hf_id=hf_id, **kwargs)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ScGPTForCellClassification":
        return cls(config=ScGPTConfig.from_dict(config.pop("config")), **config)
