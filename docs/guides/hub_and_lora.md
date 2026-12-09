# Hub API, Pretrained Weights & Multi-Backend LoRA

`keras-bio` ships a built-in **Hugging Face Hub API** (`keras_bio.hub`) and **native Keras 3 LoRA engine** (`keras_bio.peft`) so every model across Protein, DNA, Molecules, Single-Cell, Structure, and Design supports:

- **`pretrained=True`** — pull native Keras 3 `.weights.h5` directly from `anasrz/keras-bio-*` with **zero PyTorch or weight conversion at runtime**.
- **`from_pretrained` / `keras_bio.pull`** — load full models or compact LoRA adapters from `anasrz/...`, any community HF repo (`"username/repo"`), or a local directory.
- **`enable_lora` / `merge_lora`** — parameter-efficient fine-tuning on TensorFlow, PyTorch, and JAX via Keras 3 native LoRA.
- **`push_to_hub`** — publish your own fine-tuned models or tiny LoRA adapters (`adapter_only=True`) directly to your Hugging Face account with an auto-generated model card.

## Interactive Workflow: Pull → LoRA Fine-Tune → Push to Your Hub

```mermaid
flowchart LR
    HUB["Keras-Bio Hub<br/>anasrz/keras-bio-*<br/>(Native .weights.h5)"] -->|pretrained=True| BASE["Frozen Base Model<br/>(TF · PyTorch · JAX)"]
    BASE -->|enable_lora| LORA["Trainable LoRA A/B<br/>+ Task Head (&lt;1% Params)"]
    LORA -->|model.fit| FIT["Fine-Tuned Weights"]
    FIT -->|push_to_hub adapter_only=True| USER_A["Your HF Repo (~2 MB)<br/>adapter.weights.h5"]
    FIT -->|merge_lora + push_to_hub| USER_F["Your HF Repo (Standalone)<br/>model.weights.h5"]
    USER_A & USER_F -->|keras_bio.pull| TEAM["1-Line Load by Anyone"]
```

---

## 1. Pulling Pretrained Models Directly from Hub

```python
import keras_bio
from keras_bio.protein.esm2 import ESM2ForMaskedLM, ESM2ForSequenceClassification
from keras_bio.design.ligand_mpnn import LigandMPNNModel

# List all 22 registered default presets (hosted under `anasrz/keras-bio-*`)
print(keras_bio.list_presets())

# Load each model's default pretrained preset directly from Hugging Face
esm = ESM2ForMaskedLM(pretrained=True)                        # anasrz/keras-bio-esm2-t6-8m
lmpnn = LigandMPNNModel(pretrained=True)                      # anasrz/keras-bio-ligandmpnn-v-32-010-25

# Or pick a specific preset or any community repo
esm_35m = ESM2ForMaskedLM.from_pretrained("esm2_t12_35m")     # anasrz/keras-bio-esm2-t12-35m
clf = ESM2ForSequenceClassification(num_labels=5, pretrained=True)  # loads backbone, fresh 5-class head

# Auto-detect model class & adapter vs full checkpoint in 1 line:
model = keras_bio.pull("anasrz/keras-bio-chemberta-77m-mlm")
```

Set `KERAS_BIO_HF_NAMESPACE` if you want to mirror or override the default `anasrz` namespace.

---

## 2. LoRA Fine-Tuning & Pushing to Your Own Hugging Face Repo

```python
import keras
from keras_bio.protein.esm2 import ESM2ForSequenceClassification

# 1. Start from pretrained backbone weights
model = ESM2ForSequenceClassification(num_labels=2, pretrained="esm2_t12_35m")

# 2. Freeze base model & enable Keras 3 native LoRA on attention projections
stats = model.enable_lora(
    rank=8,
    alpha=16.0,
    target_modules="attention",
    modules_to_save=("classifier",),
)
print(f"Trainable: {stats['trainable_params']:,} ({stats['trainable_pct']:.2f}%)")

# 3. Fine-tune on TensorFlow, PyTorch, or JAX with standard Keras compile/fit
# ...

# 4a. Push ONLY the lightweight LoRA adapter + head (~1–5 MB) to your HF repo
model.push_to_hub("your-username/esm2-thermostability-lora", adapter_only=True)

# 4b. Or merge LoRA permanently for zero-overhead inference and push full weights
model.merge_lora()
model.push_to_hub("your-username/esm2-thermostability-full")
```

Anyone can load your pushed LoRA adapter in **one line** — `keras-bio` automatically pulls the base weights referenced in `adapter_config.json` and attaches your LoRA adapter + head:

```python
import keras_bio

model = keras_bio.pull("your-username/esm2-thermostability-lora")
```

---

## 3. Publishing Official Native Weights (`scripts/publish_weights_to_hf.py`)

Maintainers (or organizations mirroring weights) can convert upstream checkpoints once, verify `atol=1e-6` roundtrip parity, and upload to Hugging Face in a single command:

```bash
huggingface-cli login

# Inspect all registered presets & target repos
python scripts/publish_weights_to_hf.py --list

# Dry-run conversion & roundtrip verification locally
python scripts/publish_weights_to_hf.py --presets esm2_t6_8m ligandmpnn_v_32_010_25 --dry-run

# Upload selected (or --all) presets to https://huggingface.co/anasrz/keras-bio-*
python scripts/publish_weights_to_hf.py --presets esm2_t6_8m ligandmpnn_v_32_010_25
```
