"""ProGen2 causal protein language models in Keras 3.

Provides:
- `ProGen2Model`: Transformer backbone returning causal sequence representations.
- `ProGen2ForCausalLM`: Autoregressive protein sequence generator and scorer
  with `.generate()` (temperature, top-k, top-p, prompt conditioning) and
  `.score_sequence()` (exact causal log-likelihood and perplexity).
"""

from typing import Any, Dict, List, Optional, Union

import keras
from keras import layers, ops
import numpy as np

from keras_bio.hub import KerasBioHubMixin
from keras_bio.protein.progen2.config import ProGen2Config
from keras_bio.protein.progen2.layers import ProGen2Block
from keras_bio.protein.progen2.tokenizer import ProGen2Tokenizer


@keras.saving.register_keras_serializable(package="keras_bio")
class ProGen2Model(KerasBioHubMixin, keras.Model):
    """ProGen2 Transformer decoder backbone."""

    CONFIG_CLASS = ProGen2Config
    DEFAULT_PRETRAINED_PRESET = "progen2_small"

    def __init__(self, config: ProGen2Config, **kwargs: Any):
        super().__init__(**kwargs)
        self.supports_masking = True
        self.config = config
        self.wte = layers.Embedding(
            input_dim=config.vocab_size,
            output_dim=config.embed_dim,
            name="wte",
        )
        self.drop = layers.Dropout(config.embd_pdrop, name="drop")
        self.blocks = [
            ProGen2Block(config, name=f"h_{i}") for i in range(config.n_layer)
        ]
        self.ln_f = layers.LayerNormalization(
            axis=-1, epsilon=config.layer_norm_epsilon, name="ln_f"
        )

    def build(self, input_shape: Any = None) -> None:
        self.wte.build((None, None))
        for block in self.blocks:
            block.build((None, None, self.config.embed_dim))
        self.ln_f.build((None, None, self.config.embed_dim))
        super().build(input_shape)

    def call(
        self,
        inputs: Any,
        attention_mask: Optional[Any] = None,
        output_hidden_states: bool = False,
        training: Optional[bool] = None,
    ) -> Dict[str, Any]:
        if isinstance(inputs, dict):
            input_ids = inputs["input_ids"]
            attention_mask = inputs.get("attention_mask", attention_mask)
        else:
            input_ids = inputs

        input_ids = ops.cast(input_ids, "int32")
        ext_mask = None
        if attention_mask is not None:
            am = ops.cast(attention_mask, "float32")
            ext_mask = (1.0 - am[:, None, None, :]) * -10000.0

        hidden_states = self.drop(self.wte(input_ids), training=training)

        all_hidden = [] if output_hidden_states else None
        for block in self.blocks:
            if output_hidden_states:
                all_hidden.append(hidden_states)
            hidden_states = block(
                hidden_states, attention_mask=ext_mask, training=training
            )

        hidden_states = self.ln_f(hidden_states)
        if output_hidden_states:
            all_hidden.append(hidden_states)

        res: Dict[str, Any] = {"last_hidden_state": hidden_states}
        if output_hidden_states:
            res["hidden_states"] = tuple(all_hidden)
        return res

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update({"config": self.config.to_dict()})
        return cfg

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ProGen2Model":
        pg_cfg = ProGen2Config.from_dict(config.pop("config"))
        model = cls(config=pg_cfg, **config)
        model.build((None, 8))
        return model


@keras.saving.register_keras_serializable(package="keras_bio")
class ProGen2ForCausalLM(KerasBioHubMixin, keras.Model):
    """ProGen2 causal language model for de novo protein sequence generation & scoring."""

    CONFIG_CLASS = ProGen2Config
    DEFAULT_PRETRAINED_PRESET = "progen2_small"

    def __init__(self, config: ProGen2Config, **kwargs: Any):
        super().__init__(**kwargs)
        self.supports_masking = True
        self.config = config
        self.transformer = ProGen2Model(config, name="transformer")
        self.lm_head = layers.Dense(config.vocab_size, use_bias=True, name="lm_head")

    def build(self, input_shape: Any = None) -> None:
        self.transformer.build((None, None))
        self.lm_head.build((None, None, self.config.embed_dim))
        super().build(input_shape)

    def call(
        self,
        inputs: Any,
        attention_mask: Optional[Any] = None,
        output_hidden_states: bool = False,
        training: Optional[bool] = None,
    ) -> Dict[str, Any]:
        out = self.transformer(
            inputs,
            attention_mask=attention_mask,
            output_hidden_states=output_hidden_states,
            training=training,
        )
        logits = self.lm_head(out["last_hidden_state"])
        res: Dict[str, Any] = {"logits": logits}
        if output_hidden_states:
            res["hidden_states"] = out["hidden_states"]
        return res

    def score_sequence(
        self,
        sequence: str,
        tokenizer: Optional[ProGen2Tokenizer] = None,
    ) -> Dict[str, float]:
        """Computes exact causal log-likelihood, mean NLL, and perplexity for a protein sequence."""
        if tokenizer is None:
            tokenizer = ProGen2Tokenizer()

        enc = tokenizer([sequence], add_special_tokens=True, return_tensors="np")
        ids = enc["input_ids"]  # [1, T]
        mask = enc["attention_mask"]

        logits = self(
            {
                "input_ids": ops.convert_to_tensor(ids),
                "attention_mask": ops.convert_to_tensor(mask),
            },
            training=False,
        )["logits"]
        log_probs = ops.convert_to_numpy(ops.log_softmax(logits, axis=-1))[0]  # [T, V]

        # Next-token log-probabilities: log P(x_{t+1} | x_{<=t})
        targets = ids[0, 1:]
        token_lps = np.array(
            [log_probs[t, int(tok)] for t, tok in enumerate(targets)],
            dtype=np.float32,
        )
        mean_nll = float(-np.mean(token_lps))
        return {
            "log_likelihood": float(np.sum(token_lps)),
            "mean_nll": mean_nll,
            "perplexity": float(np.exp(mean_nll)),
        }

    def generate(
        self,
        prompt: str = "1",
        max_new_tokens: int = 50,
        num_return_sequences: int = 1,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = 0.95,
        tokenizer: Optional[ProGen2Tokenizer] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Autoregressively generates novel protein sequences from a prompt (default `"1"` N-term)."""
        rng = np.random.default_rng(seed)
        if tokenizer is None:
            tokenizer = ProGen2Tokenizer()

        # Encode prompt without appending C-term '2'
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if not prompt_ids:
            prompt_ids = [tokenizer.n_term_token_id]

        # Standard 20 AA tokens + C-term '2' (stop token)
        valid_aa_tokens = list(range(5, 30)) + [tokenizer.c_term_token_id]
        tokens = np.repeat(
            np.array(prompt_ids, dtype=np.int32)[None, :],
            num_return_sequences,
            axis=0,
        )
        finished = np.zeros((num_return_sequences,), dtype=bool)

        for _ in range(max_new_tokens):
            if np.all(finished):
                break
            logits = self(ops.convert_to_tensor(tokens), training=False)["logits"]
            next_logits = ops.convert_to_numpy(logits)[:, -1, :]  # [B, V]

            next_tokens = np.full((num_return_sequences,), tokenizer.pad_token_id, dtype=np.int32)
            for bi in range(num_return_sequences):
                if finished[bi]:
                    continue
                row = next_logits[bi].astype(np.float64)
                # Restrict to valid amino acids + stop token '2'
                allowed_mask = np.full_like(row, -1e9)
                allowed_mask[valid_aa_tokens] = row[valid_aa_tokens]
                row = allowed_mask

                if temperature <= 0.0:
                    chosen = int(np.argmax(row))
                else:
                    row = row / float(temperature)
                    if top_k is not None and 0 < top_k < len(row):
                        top_idx = np.argpartition(row, -top_k)[-top_k:]
                        filtered = np.full_like(row, -1e9)
                        filtered[top_idx] = row[top_idx]
                        row = filtered
                    row = row - np.max(row)
                    probs = np.exp(row)
                    probs = probs / np.sum(probs)
                    if top_p is not None and 0.0 < top_p < 1.0:
                        sorted_idx = np.argsort(-probs)
                        cum = np.cumsum(probs[sorted_idx])
                        keep = cum <= top_p
                        keep[0] = True
                        filtered_probs = np.zeros_like(probs)
                        filtered_probs[sorted_idx[keep]] = probs[sorted_idx[keep]]
                        probs = filtered_probs / np.sum(filtered_probs)
                    chosen = int(rng.choice(len(probs), p=probs))

                next_tokens[bi] = chosen
                if chosen in (tokenizer.c_term_token_id, tokenizer.eos_token_id):
                    finished[bi] = True

            tokens = np.concatenate([tokens, next_tokens[:, None]], axis=1)

        sequences = [
            tokenizer.decode(tokens[bi], skip_special_tokens=True)
            for bi in range(num_return_sequences)
        ]
        return {"sequences": sequences, "token_ids": tokens}

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update({"config": self.config.to_dict()})
        return cfg

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ProGen2ForCausalLM":
        pg_cfg = ProGen2Config.from_dict(config.pop("config"))
        model = cls(config=pg_cfg, **config)
        model.build((None, 8))
        return model


__all__ = ["ProGen2Model", "ProGen2ForCausalLM"]
