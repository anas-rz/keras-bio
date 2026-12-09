"""IBM MoLFormer molecular language models for keras-bio.

Modular Keras 3 models supporting all backends (TensorFlow, PyTorch, JAX):
- MolFormerModel: RoPE + O(N) linear-attention encoder backbone with masked mean pooling
- MolFormerForMaskedLM: Masked SMILES language modeling + `.predict_masked(...)` & `.score_smiles(...)`
- MolFormerForSequenceClassification: 2-layer residual MLP head for MoleculeNet property tasks
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import keras
from keras import layers, ops
import numpy as np

from keras_bio.hub import KerasBioHubMixin
from keras_bio.molecules.molformer.config import MolFormerConfig
from keras_bio.molecules.molformer.layers import (
    MolFormerClassificationHead,
    MolFormerEmbeddings,
    MolFormerLMHead,
    MolFormerLayer,
)
from keras_bio.molecules.molformer.tokenizer import MolFormerTokenizer


def _unpack_molformer_inputs(inputs: Any) -> Tuple[Any, Any, Any]:
    if isinstance(inputs, dict):
        input_ids = inputs.get("input_ids")
        attention_mask = inputs.get("attention_mask", None)
        position_ids = inputs.get("position_ids", None)
    elif isinstance(inputs, (list, tuple)):
        input_ids = inputs[0]
        attention_mask = inputs[1] if len(inputs) > 1 else None
        position_ids = inputs[2] if len(inputs) > 2 else None
    else:
        input_ids = inputs
        attention_mask = None
        position_ids = None
    return input_ids, attention_mask, position_ids


def _extract_ids_shape(input_shape: Any) -> Any:
    if isinstance(input_shape, dict):
        return input_shape.get("input_ids", (None, None))
    if isinstance(input_shape, (list, tuple)) and len(input_shape) > 0 and isinstance(
        input_shape[0], (list, tuple)
    ):
        return input_shape[0]
    return input_shape


def _resolve_config(
    config: Optional[MolFormerConfig], kwargs: Dict[str, Any]
) -> MolFormerConfig:
    if config is not None:
        return config
    valid = {f.name for f in MolFormerConfig.__dataclass_fields__.values()}
    cfg_kwargs = {k: kwargs.pop(k) for k in list(kwargs.keys()) if k in valid}
    return MolFormerConfig(**cfg_kwargs) if cfg_kwargs else MolFormerConfig()


def masked_avg_pool1d(
    hidden_states: keras.KerasTensor,
    attention_mask: Optional[keras.KerasTensor] = None,
    eps: float = 1e-9,
) -> keras.KerasTensor:
    """Computes masked mean pooling matching IBM MoLFormer's `masked_avg_pool1d`."""
    if attention_mask is None:
        return ops.mean(hidden_states, axis=1)
    mask = ops.cast(ops.expand_dims(attention_mask, axis=-1), hidden_states.dtype)
    sum_embeddings = ops.sum(hidden_states * mask, axis=1)
    sum_mask = ops.maximum(ops.sum(mask, axis=1), eps)
    return sum_embeddings / sum_mask


@keras.saving.register_keras_serializable(package="keras_bio")
class MolFormerModel(KerasBioHubMixin, keras.Model):
    """IBM MoLFormer RoPE + O(N) linear-attention encoder backbone.

    Args:
        config: Optional `MolFormerConfig`. Defaults to `molformer_xl_both_10pct`.
        add_pooling_layer: Whether to compute `pooler_output` via masked mean pooling.
    """

    CONFIG_CLASS = MolFormerConfig
    DEFAULT_PRETRAINED_PRESET = "molformer_xl_both_10pct"

    def __init__(
        self,
        config: Optional[MolFormerConfig] = None,
        add_pooling_layer: bool = True,
        **kwargs: Any,
    ):
        config = _resolve_config(config, kwargs)
        super().__init__(**kwargs)
        self.config = config
        self.add_pooling_layer = add_pooling_layer

        self.embeddings = MolFormerEmbeddings(config, name="embeddings")
        self.encoder_layers = [
            MolFormerLayer(config, name=f"layer_{i}")
            for i in range(config.num_hidden_layers)
        ]
        self.final_layer_norm = layers.LayerNormalization(
            epsilon=config.layer_norm_eps, name="LayerNorm"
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
        if not self.final_layer_norm.built:
            self.final_layer_norm.build(embed_shape)
        super().build(input_shape)

    def call(
        self,
        inputs: Any,
        attention_mask: Optional[keras.KerasTensor] = None,
        position_ids: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> Dict[str, Any]:
        input_ids, in_mask, in_pos = _unpack_molformer_inputs(inputs)
        if attention_mask is None:
            attention_mask = in_mask
        if position_ids is None:
            position_ids = in_pos

        hidden_states = self.embeddings(input_ids, training=training)

        all_hidden_states = [] if output_hidden_states else None
        all_attentions = [] if output_attentions else None

        for layer in self.encoder_layers:
            if output_hidden_states:
                all_hidden_states.append(hidden_states)

            if output_attentions:
                hidden_states, attn_probs = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    training=training,
                    output_attentions=True,
                )
                all_attentions.append(attn_probs)
            else:
                hidden_states = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    training=training,
                    output_attentions=False,
                )

        if output_hidden_states:
            all_hidden_states.append(hidden_states)

        sequence_output = self.final_layer_norm(hidden_states)

        result: Dict[str, Any] = {"last_hidden_state": sequence_output}
        if self.add_pooling_layer:
            result["pooler_output"] = masked_avg_pool1d(
                sequence_output, attention_mask=attention_mask
            )
        if output_hidden_states:
            result["hidden_states"] = all_hidden_states
        if output_attentions:
            result["attentions"] = all_attentions
        return result

    def embed(
        self,
        smiles_or_tokens: Union[str, Sequence[str], Dict[str, Any], Any],
        tokenizer: Optional[MolFormerTokenizer] = None,
        pooling: str = "mean",
        normalize: bool = False,
        max_length: Optional[int] = None,
    ) -> keras.KerasTensor:
        """Extracts molecular embeddings from SMILES strings or encoded inputs.

        Args:
            smiles_or_tokens: A SMILES string, list of SMILES strings, or encoded batch.
            tokenizer: Optional `MolFormerTokenizer`.
            pooling: `"mean"` (MolFormer default masked avg pool), `"cls"` (`<bos>`),
                `"max"`, or `"none"`.
            normalize: Whether to L2-normalize pooled embeddings.
            max_length: Optional truncation length when tokenizing raw SMILES.

        Returns:
            Tensor of shape `(batch, hidden_size)` or `(batch, seq_len, hidden_size)`.
        """
        if isinstance(smiles_or_tokens, str) or (
            isinstance(smiles_or_tokens, (list, tuple))
            and len(smiles_or_tokens) > 0
            and isinstance(smiles_or_tokens[0], str)
        ):
            tok = tokenizer if tokenizer is not None else MolFormerTokenizer()
            encoded = tok(
                smiles_or_tokens,
                padding=True,
                truncation=max_length is not None,
                max_length=max_length,
                return_tensors="np",
            )
            input_ids = encoded["input_ids"]
            attention_mask = encoded["attention_mask"]
        elif isinstance(smiles_or_tokens, dict):
            input_ids = smiles_or_tokens["input_ids"]
            attention_mask = smiles_or_tokens.get("attention_mask", None)
        else:
            input_ids = smiles_or_tokens
            attention_mask = None

        outputs = self(
            {"input_ids": input_ids, "attention_mask": attention_mask},
            training=False,
        )
        hidden = outputs["last_hidden_state"]

        if pooling == "none":
            return hidden
        if pooling == "mean":
            pooled = masked_avg_pool1d(hidden, attention_mask=attention_mask)
        elif pooling == "cls":
            pooled = hidden[:, 0, :]
        elif pooling == "max":
            if attention_mask is not None:
                mask = ops.cast(ops.expand_dims(attention_mask, -1), hidden.dtype)
                pooled = ops.max(hidden + (1.0 - mask) * -1e9, axis=1)
            else:
                pooled = ops.max(hidden, axis=1)
        else:
            raise ValueError(
                f"Unsupported pooling '{pooling}'. Expected 'mean', 'cls', 'max', or 'none'."
            )

        if normalize:
            norm = ops.sqrt(
                ops.maximum(ops.sum(ops.square(pooled), axis=-1, keepdims=True), 1e-12)
            )
            pooled = pooled / norm
        return pooled

    @classmethod
    def from_hf(
        cls,
        hf_id: str = "ibm/MoLFormer-XL-both-10pct",
        deterministic_eval: bool = True,
        **kwargs: Any,
    ) -> "MolFormerModel":
        """Loads a pretrained MolFormer backbone from Hugging Face Hub."""
        from keras_bio.molecules.molformer.convert import load_molformer_from_hf

        return load_molformer_from_hf(
            cls, hf_id, deterministic_eval=deterministic_eval, **kwargs
        )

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
    def from_config(cls, config: Dict[str, Any]) -> "MolFormerModel":
        cfg = MolFormerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class MolFormerForMaskedLM(KerasBioHubMixin, keras.Model):
    """MolFormer with Masked Language Modeling head for SMILES infill & scoring."""

    CONFIG_CLASS = MolFormerConfig
    DEFAULT_PRETRAINED_PRESET = "molformer_xl_both_10pct"

    def __init__(self, config: Optional[MolFormerConfig] = None, **kwargs: Any):
        config = _resolve_config(config, kwargs)
        super().__init__(**kwargs)
        self.config = config
        self.molformer = MolFormerModel(
            config, add_pooling_layer=False, name="molformer"
        )
        self.lm_head = MolFormerLMHead(config, name="lm_head")

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        ids_shape = _extract_ids_shape(input_shape)
        if not self.molformer.built:
            self.molformer.build(ids_shape)
        embed_shape = (*ids_shape, self.config.hidden_size)
        if not self.lm_head.built:
            self.lm_head.build(embed_shape)
        super().build(input_shape)

    def call(
        self,
        inputs: Any,
        attention_mask: Optional[keras.KerasTensor] = None,
        position_ids: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> Dict[str, Any]:
        outputs = self.molformer(
            inputs,
            attention_mask=attention_mask,
            position_ids=position_ids,
            training=training,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        hidden_states = outputs["last_hidden_state"]
        word_emb = (
            self.molformer.embeddings.word_embeddings.embeddings
            if self.config.tie_word_embeddings
            else None
        )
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

    def predict_masked(
        self,
        smiles: str,
        tokenizer: Optional[MolFormerTokenizer] = None,
        top_k: int = 5,
    ) -> List[List[Tuple[str, float]]]:
        """Predicts top-k SMILES tokens and probabilities for each `<mask>` position."""
        tok = tokenizer if tokenizer is not None else MolFormerTokenizer()
        batch = tok([smiles], padding=False, return_tensors="np")
        input_ids = np.asarray(batch["input_ids"], dtype=np.int32)
        attention_mask = np.asarray(batch["attention_mask"], dtype=np.int32)
        if input_ids.ndim == 1:
            input_ids = input_ids[None, :]
            attention_mask = attention_mask[None, :]

        logits = self(
            {"input_ids": input_ids, "attention_mask": attention_mask},
            training=False,
        )["logits"]
        probs = ops.convert_to_numpy(ops.softmax(logits, axis=-1))[0]

        mask_positions = np.where(input_ids[0] == tok.mask_token_id)[0]
        predictions: List[List[Tuple[str, float]]] = []
        for pos in mask_positions:
            p = probs[pos]
            top_idx = np.argsort(p)[::-1][:top_k]
            predictions.append(
                [
                    (tok.id_to_token.get(int(i), tok.unk_token), float(p[i]))
                    for i in top_idx
                ]
            )
        return predictions

    def score_smiles(
        self,
        smiles: str,
        tokenizer: Optional[MolFormerTokenizer] = None,
        normalize: bool = True,
    ) -> float:
        """Computes masked pseudo-log-likelihood (PLL) of a SMILES string."""
        tok = tokenizer if tokenizer is not None else MolFormerTokenizer()
        ids = tok.encode(smiles, add_special_tokens=True)
        n_tokens = len(ids) - 2
        if n_tokens <= 0:
            return 0.0

        masked_batch = np.tile(np.asarray(ids, dtype=np.int32)[None, :], (n_tokens, 1))
        for i in range(n_tokens):
            masked_batch[i, i + 1] = tok.mask_token_id
        attn_mask = np.ones_like(masked_batch, dtype=np.int32)

        logits = self(
            {"input_ids": masked_batch, "attention_mask": attn_mask},
            training=False,
        )["logits"]
        log_probs = ops.convert_to_numpy(ops.log_softmax(logits, axis=-1))

        total_ll = 0.0
        for i in range(n_tokens):
            total_ll += float(log_probs[i, i + 1, ids[i + 1]])
        return total_ll / n_tokens if normalize else total_ll

    @classmethod
    def from_hf(
        cls,
        hf_id: str = "ibm/MoLFormer-XL-both-10pct",
        deterministic_eval: bool = True,
        **kwargs: Any,
    ) -> "MolFormerForMaskedLM":
        """Loads a pretrained MolFormer Masked LM from Hugging Face Hub."""
        from keras_bio.molecules.molformer.convert import load_molformer_from_hf

        return load_molformer_from_hf(
            cls, hf_id, deterministic_eval=deterministic_eval, **kwargs
        )

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "MolFormerForMaskedLM":
        cfg = MolFormerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class MolFormerForSequenceClassification(KerasBioHubMixin, keras.Model):
    """MolFormer with 2-layer residual MLP classification/regression head."""

    CONFIG_CLASS = MolFormerConfig
    DEFAULT_PRETRAINED_PRESET = "molformer_xl_both_10pct"

    def __init__(self, config: Optional[MolFormerConfig] = None, **kwargs: Any):
        config = _resolve_config(config, kwargs)
        super().__init__(**kwargs)
        self.config = config
        self.molformer = MolFormerModel(
            config, add_pooling_layer=True, name="molformer"
        )
        self.classifier = MolFormerClassificationHead(config, name="classifier")

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        ids_shape = _extract_ids_shape(input_shape)
        if not self.molformer.built:
            self.molformer.build(ids_shape)
        if not self.classifier.built:
            self.classifier.build((ids_shape[0], self.config.hidden_size))
        super().build(input_shape)

    def call(
        self,
        inputs: Any,
        attention_mask: Optional[keras.KerasTensor] = None,
        position_ids: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> Dict[str, Any]:
        outputs = self.molformer(
            inputs,
            attention_mask=attention_mask,
            position_ids=position_ids,
            training=training,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        pooled_output = outputs["pooler_output"]
        logits = self.classifier(pooled_output, training=training)

        result: Dict[str, Any] = {
            "logits": logits,
            "pooler_output": pooled_output,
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
        hf_id: str = "ibm/MoLFormer-XL-both-10pct",
        num_labels: Optional[int] = None,
        deterministic_eval: bool = True,
        **kwargs: Any,
    ) -> "MolFormerForSequenceClassification":
        """Loads pretrained MolFormer backbone (and classifier head if present)."""
        from keras_bio.molecules.molformer.convert import load_molformer_from_hf

        if num_labels is not None:
            kwargs["num_labels"] = num_labels
        return load_molformer_from_hf(
            cls, hf_id, deterministic_eval=deterministic_eval, **kwargs
        )

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(
        cls, config: Dict[str, Any]
    ) -> "MolFormerForSequenceClassification":
        cfg = MolFormerConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)
