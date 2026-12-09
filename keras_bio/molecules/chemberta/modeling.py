"""ChemBERTa molecular language models for keras-bio.

Modular Keras 3 models supporting all backends (TensorFlow, PyTorch, JAX):
- ChemBERTaModel: RoBERTa Transformer encoder backbone with `.embed(...)`
- ChemBERTaForMaskedLM: Masked SMILES language modeling + `.predict_masked(...)` & `.score_smiles(...)`
- ChemBERTaForSequenceClassification: Molecular property classification / regression head (tanh)
- ChemBERTaForMultiTaskRegression: DeepChem ChemBERTa-2 199-property MTR head (relu + denormalization)
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import keras
from keras import ops
import numpy as np

from keras_bio.hub import KerasBioHubMixin
from keras_bio.molecules.chemberta.config import ChemBERTaConfig
from keras_bio.molecules.chemberta.layers import (
    ChemBERTaClassificationHead,
    ChemBERTaEmbeddings,
    ChemBERTaLMHead,
    ChemBERTaLayer,
    ChemBERTaPooler,
    ChemBERTaRegressionHead,
)
from keras_bio.molecules.chemberta.tokenizer import ChemBERTaTokenizer


def _unpack_chemberta_inputs(inputs: Any) -> Tuple[Any, Any, Any, Any]:
    """Extracts input_ids, attention_mask, token_type_ids, position_ids from inputs."""
    if isinstance(inputs, dict):
        input_ids = inputs.get("input_ids")
        attention_mask = inputs.get("attention_mask", None)
        token_type_ids = inputs.get("token_type_ids", None)
        position_ids = inputs.get("position_ids", None)
    elif isinstance(inputs, (list, tuple)):
        input_ids = inputs[0]
        attention_mask = inputs[1] if len(inputs) > 1 else None
        token_type_ids = inputs[2] if len(inputs) > 2 else None
        position_ids = inputs[3] if len(inputs) > 3 else None
    else:
        input_ids = inputs
        attention_mask = None
        token_type_ids = None
        position_ids = None
    return input_ids, attention_mask, token_type_ids, position_ids


def _extract_ids_shape(input_shape: Any) -> Any:
    if isinstance(input_shape, dict):
        return input_shape.get("input_ids", (None, None))
    if isinstance(input_shape, (list, tuple)) and len(input_shape) > 0 and isinstance(
        input_shape[0], (list, tuple)
    ):
        return input_shape[0]
    return input_shape


def _resolve_config(
    config: Optional[ChemBERTaConfig], kwargs: Dict[str, Any]
) -> ChemBERTaConfig:
    if config is not None:
        return config
    valid = {f.name for f in ChemBERTaConfig.__dataclass_fields__.values()}
    cfg_kwargs = {k: kwargs.pop(k) for k in list(kwargs.keys()) if k in valid}
    return ChemBERTaConfig(**cfg_kwargs) if cfg_kwargs else ChemBERTaConfig()


@keras.saving.register_keras_serializable(package="keras_bio")
class ChemBERTaModel(KerasBioHubMixin, keras.Model):
    """ChemBERTa RoBERTa Transformer encoder backbone for SMILES molecules.

    Args:
        config: Optional `ChemBERTaConfig`. Defaults to ChemBERTa-2 77M-MLM settings.
        add_pooling_layer: Whether to attach a `[CLS]`/`<s>` tanh pooler layer.
    """

    CONFIG_CLASS = ChemBERTaConfig
    DEFAULT_PRETRAINED_PRESET = "chemberta_77m_mlm"

    def __init__(
        self,
        config: Optional[ChemBERTaConfig] = None,
        add_pooling_layer: bool = True,
        **kwargs: Any,
    ):
        config = _resolve_config(config, kwargs)
        super().__init__(**kwargs)
        self.config = config
        self.add_pooling_layer = add_pooling_layer

        self.embeddings = ChemBERTaEmbeddings(config, name="embeddings")
        self.encoder_layers = [
            ChemBERTaLayer(config, name=f"layer_{i}")
            for i in range(config.num_hidden_layers)
        ]
        self.pooler = (
            ChemBERTaPooler(config, name="pooler") if add_pooling_layer else None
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
        input_ids, in_mask, in_types, in_pos = _unpack_chemberta_inputs(inputs)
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

    def embed(
        self,
        smiles_or_tokens: Union[str, Sequence[str], Dict[str, Any], Any],
        tokenizer: Optional[ChemBERTaTokenizer] = None,
        pooling: str = "mean",
        normalize: bool = False,
        max_length: Optional[int] = None,
    ) -> keras.KerasTensor:
        """Extracts fixed-size molecular fingerprints/embeddings from SMILES.

        Args:
            smiles_or_tokens: A SMILES string, list of SMILES strings, or encoded
                input dict/tensor.
            tokenizer: Optional `ChemBERTaTokenizer`. Defaults to ChemBERTa-2 tokenizer.
            pooling: Pooling strategy: `"mean"`, `"cls"`, `"max"`, or `"none"`.
            normalize: Whether to L2-normalize pooled embeddings for similarity search.
            max_length: Optional truncation length when tokenizing raw SMILES.

        Returns:
            Tensor of shape `(batch, hidden_size)` (or `(batch, seq_len, hidden_size)`
            when `pooling="none"`).
        """
        if isinstance(smiles_or_tokens, str) or (
            isinstance(smiles_or_tokens, (list, tuple))
            and len(smiles_or_tokens) > 0
            and isinstance(smiles_or_tokens[0], str)
        ):
            tok = tokenizer if tokenizer is not None else ChemBERTaTokenizer()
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
        if pooling == "cls":
            pooled = hidden[:, 0, :]
        elif pooling == "mean":
            if attention_mask is not None:
                mask = ops.cast(ops.expand_dims(attention_mask, -1), hidden.dtype)
                denom = ops.maximum(ops.sum(mask, axis=1), 1e-9)
                pooled = ops.sum(hidden * mask, axis=1) / denom
            else:
                pooled = ops.mean(hidden, axis=1)
        elif pooling == "max":
            if attention_mask is not None:
                mask = ops.cast(ops.expand_dims(attention_mask, -1), hidden.dtype)
                masked_hidden = hidden + (1.0 - mask) * -1e9
                pooled = ops.max(masked_hidden, axis=1)
            else:
                pooled = ops.max(hidden, axis=1)
        else:
            raise ValueError(
                f"Unsupported pooling '{pooling}'. Expected 'mean', 'cls', 'max', or 'none'."
            )

        if normalize:
            norm = ops.sqrt(ops.maximum(ops.sum(ops.square(pooled), axis=-1, keepdims=True), 1e-12))
            pooled = pooled / norm
        return pooled

    @classmethod
    def from_hf(
        cls,
        hf_id: str = "DeepChem/ChemBERTa-77M-MLM",
        add_pooling_layer: bool = False,
        **kwargs: Any,
    ) -> "ChemBERTaModel":
        """Loads a pretrained ChemBERTa encoder backbone from Hugging Face Hub."""
        from keras_bio.molecules.chemberta.convert import load_chemberta_from_hf

        return load_chemberta_from_hf(
            cls, hf_id, add_pooling_layer=add_pooling_layer, **kwargs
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
    def from_config(cls, config: Dict[str, Any]) -> "ChemBERTaModel":
        cfg = ChemBERTaConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ChemBERTaForMaskedLM(KerasBioHubMixin, keras.Model):
    """ChemBERTa with Masked Language Modeling head for SMILES infill & scoring."""

    CONFIG_CLASS = ChemBERTaConfig
    DEFAULT_PRETRAINED_PRESET = "chemberta_77m_mlm"

    def __init__(self, config: Optional[ChemBERTaConfig] = None, **kwargs: Any):
        config = _resolve_config(config, kwargs)
        super().__init__(**kwargs)
        self.config = config
        self.roberta = ChemBERTaModel(
            config, add_pooling_layer=False, name="roberta"
        )
        self.lm_head = ChemBERTaLMHead(config, name="lm_head")

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        ids_shape = _extract_ids_shape(input_shape)
        if not self.roberta.built:
            self.roberta.build(ids_shape)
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
        outputs = self.roberta(
            inputs,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            training=training,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        hidden_states = outputs["last_hidden_state"]
        word_emb = self.roberta.embeddings.word_embeddings.embeddings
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
        tokenizer: Optional[ChemBERTaTokenizer] = None,
        top_k: int = 5,
    ) -> List[List[Tuple[str, float]]]:
        """Predicts top-k SMILES tokens and probabilities for each mask token.

        Args:
            smiles: SMILES string containing one or more `[MASK]` (or `<mask>`) tokens.
            tokenizer: Optional `ChemBERTaTokenizer`.
            top_k: Number of top candidate tokens to return per mask position.

        Returns:
            List (one entry per mask token) of `(token_str, probability)` tuples.
        """
        tok = tokenizer if tokenizer is not None else ChemBERTaTokenizer()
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
                [(tok.id_to_token.get(int(i), tok.unk_token), float(p[i])) for i in top_idx]
            )
        return predictions

    def score_smiles(
        self,
        smiles: str,
        tokenizer: Optional[ChemBERTaTokenizer] = None,
        normalize: bool = True,
    ) -> float:
        """Computes masked pseudo-log-likelihood (PLL) of a SMILES string.

        Higher (less negative) scores indicate higher chemical likelihood under
        the pretrained molecular distribution.
        """
        tok = tokenizer if tokenizer is not None else ChemBERTaTokenizer()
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
        cls, hf_id: str = "DeepChem/ChemBERTa-77M-MLM", **kwargs: Any
    ) -> "ChemBERTaForMaskedLM":
        """Loads a pretrained ChemBERTa Masked LM from Hugging Face Hub."""
        from keras_bio.molecules.chemberta.convert import load_chemberta_from_hf

        return load_chemberta_from_hf(cls, hf_id, **kwargs)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ChemBERTaForMaskedLM":
        cfg = ChemBERTaConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ChemBERTaForSequenceClassification(KerasBioHubMixin, keras.Model):
    """ChemBERTa with a sequence classification head (`tanh` MLP on first token).

    Suitable for MoleculeNet binary/multi-class tasks (BBBP, BACE, HIV, ClinTox,
    Tox21) or fine-tuned single/multi-target molecular property prediction.
    """

    CONFIG_CLASS = ChemBERTaConfig
    DEFAULT_PRETRAINED_PRESET = "chemberta_77m_mlm"

    def __init__(self, config: Optional[ChemBERTaConfig] = None, **kwargs: Any):
        config = _resolve_config(config, kwargs)
        super().__init__(**kwargs)
        self.config = config
        self.roberta = ChemBERTaModel(
            config, add_pooling_layer=False, name="roberta"
        )
        self.classifier = ChemBERTaClassificationHead(config, name="classifier")

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        ids_shape = _extract_ids_shape(input_shape)
        if not self.roberta.built:
            self.roberta.build(ids_shape)
        embed_shape = (*ids_shape, self.config.hidden_size)
        if not self.classifier.built:
            self.classifier.build(embed_shape)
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
        outputs = self.roberta(
            inputs,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            training=training,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        hidden_states = outputs["last_hidden_state"]
        logits = self.classifier(hidden_states, training=training)

        result: Dict[str, Any] = {
            "logits": logits,
            "last_hidden_state": hidden_states,
        }
        if output_hidden_states:
            result["hidden_states"] = outputs["hidden_states"]
        if output_attentions:
            result["attentions"] = outputs["attentions"]
        return result

    @classmethod
    def from_hf(
        cls,
        hf_id: str = "DeepChem/ChemBERTa-77M-MLM",
        num_labels: Optional[int] = None,
        **kwargs: Any,
    ) -> "ChemBERTaForSequenceClassification":
        """Loads pretrained backbone (and classifier head if present) from Hugging Face Hub."""
        from keras_bio.molecules.chemberta.convert import load_chemberta_from_hf

        if num_labels is not None:
            kwargs["num_labels"] = num_labels
        return load_chemberta_from_hf(cls, hf_id, **kwargs)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ChemBERTaForSequenceClassification":
        cfg = ChemBERTaConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)


@keras.saving.register_keras_serializable(package="keras_bio")
class ChemBERTaForMultiTaskRegression(KerasBioHubMixin, keras.Model):
    """ChemBERTa-2 Multi-Task Regression model (`DeepChem/ChemBERTa-77M-MTR`).

    Predicts 199 normalized physicochemical molecular descriptors simultaneously
    using DeepChem's `RobertaForRegression` (`dense -> relu -> out_proj`) head,
    with built-in denormalization via the checkpoint's `norm_mean` and `norm_std`.
    """

    CONFIG_CLASS = ChemBERTaConfig
    DEFAULT_PRETRAINED_PRESET = "chemberta_77m_mtr"

    def __init__(self, config: Optional[ChemBERTaConfig] = None, **kwargs: Any):
        config = _resolve_config(config, kwargs)
        super().__init__(**kwargs)
        self.config = config
        self.roberta = ChemBERTaModel(
            config, add_pooling_layer=False, name="roberta"
        )
        self.regression = ChemBERTaRegressionHead(config, name="regression")

    def build(self, input_shape: Any) -> None:
        if self.built:
            return
        ids_shape = _extract_ids_shape(input_shape)
        if not self.roberta.built:
            self.roberta.build(ids_shape)
        embed_shape = (*ids_shape, self.config.hidden_size)
        if not self.regression.built:
            self.regression.build(embed_shape)
        super().build(input_shape)

    def call(
        self,
        inputs: Any,
        attention_mask: Optional[keras.KerasTensor] = None,
        token_type_ids: Optional[keras.KerasTensor] = None,
        position_ids: Optional[keras.KerasTensor] = None,
        training: Optional[bool] = None,
        denormalize: bool = False,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> Dict[str, Any]:
        outputs = self.roberta(
            inputs,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            training=training,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )
        hidden_states = outputs["last_hidden_state"]
        predictions = self.regression(
            hidden_states, training=training, denormalize=denormalize
        )

        result: Dict[str, Any] = {
            "predictions": predictions,
            "last_hidden_state": hidden_states,
        }
        if output_hidden_states:
            result["hidden_states"] = outputs["hidden_states"]
        if output_attentions:
            result["attentions"] = outputs["attentions"]
        return result

    def predict_properties(
        self,
        smiles: Union[str, Sequence[str]],
        tokenizer: Optional[ChemBERTaTokenizer] = None,
        denormalize: bool = True,
        max_length: Optional[int] = None,
    ) -> np.ndarray:
        """Predicts multi-task molecular properties for one or more SMILES strings.

        Args:
            smiles: SMILES string or sequence of SMILES strings.
            tokenizer: Optional `ChemBERTaTokenizer`.
            denormalize: Whether to rescale predictions using `norm_mean`/`norm_std`.
            max_length: Optional truncation length.

        Returns:
            NumPy float array of shape `(batch, num_labels)`.
        """
        tok = tokenizer if tokenizer is not None else ChemBERTaTokenizer()
        batch = tok(
            smiles,
            padding=True,
            truncation=max_length is not None,
            max_length=max_length,
            return_tensors="np",
        )
        preds = self(
            batch, training=False, denormalize=denormalize
        )["predictions"]
        return ops.convert_to_numpy(preds)

    @classmethod
    def from_hf(
        cls, hf_id: str = "DeepChem/ChemBERTa-77M-MTR", **kwargs: Any
    ) -> "ChemBERTaForMultiTaskRegression":
        """Loads a pretrained ChemBERTa-2 MTR model from Hugging Face Hub."""
        from keras_bio.molecules.chemberta.convert import load_chemberta_from_hf

        return load_chemberta_from_hf(cls, hf_id, **kwargs)

    def get_config(self) -> Dict[str, Any]:
        config = super().get_config()
        config.update({"config": self.config.to_dict()})
        return config

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ChemBERTaForMultiTaskRegression":
        cfg = ChemBERTaConfig.from_dict(config.pop("config"))
        return cls(config=cfg, **config)
