<div align="center">

# 🧬 Keras-Bio

### Fold proteins, embed genomes, and fine-tune biological foundation models in a few lines of Keras, on JAX, PyTorch, or TensorFlow.

[![PyPI](https://img.shields.io/pypi/v/keras-bio.svg)](https://pypi.org/project/keras-bio/)
[![CI](https://github.com/anas-rz/keras-bio/actions/workflows/ci.yml/badge.svg)](https://github.com/anas-rz/keras-bio/actions/workflows/ci.yml)
[![Docs](https://github.com/anas-rz/keras-bio/actions/workflows/docs.yml/badge.svg)](https://anas-rz.github.io/keras-bio/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anas-rz/keras-bio/blob/main/notebooks/index.ipynb)

**[Documentation](https://anas-rz.github.io/keras-bio/)** · **[Quickstart](#-your-first-result-in-60-seconds)** · **[Models](#-whats-included)** · **[Roadmap](#-roadmap)** · **[Contribute](#-join-us)**

</div>

---

## Why Keras-Bio?

The best biological foundation models, including **ESM-2, ESMFold, ProtT5, DNABERT and HyenaDNA**, were each released in a single framework with its own conventions. Using them together usually means juggling separate repos, conflicting dependencies, and lock-in to one backend.

**Keras-Bio gives you all of them behind one consistent Keras 3 API.** You write your code once and run it on the backend you already use:

| | Without Keras-Bio | With Keras-Bio |
| :--- | :--- | :--- |
| **Frameworks** | One per model, with its own install, API, and quirks | One `pip install`, one API pattern for every model |
| **Backends** | Locked into whatever the authors used | JAX (TPU/XLA), PyTorch (CUDA), or TensorFlow (Serving/TFLite), set by one env var |
| **Trust** | "Does my port match the original?" | Every model is numerically tested against the Hugging Face reference in CI |
| **Downstream tasks** | Write classification heads and pooling yourself | `ForSequenceClassification`, `ForTokenClassification`, `ForMaskedLM`, and `.embed(pool="mean")` built in |
| **Structures** | Separate tooling to get a PDB file | `model.infer(seq)["pdbs"][0]` gives you a ready-to-view PDB |
| **Saving** | Framework-specific checkpoints | Native `.keras` files: `model.save()` / `keras.saving.load_model()` |

---

## ⚡ Your first result in 60 seconds

**Step 1: install**

```bash
pip install keras-bio
export KERAS_BACKEND=jax        # or "torch" or "tensorflow"
```

**Step 2: fold a protein into 3D**

```python
from keras_bio.structure.esmfold import ESMFoldConfig, ESMFoldModel

model = ESMFoldModel(ESMFoldConfig.from_preset("esmfold_tiny"))  # "esmfold_v1" for the full model
result = model.infer("MLKNVQVQLV", num_recycles=3)

print("Mean pLDDT:", result["plddt"].mean())
open("folded_protein.pdb", "w").write(result["pdbs"][0])   # open in PyMOL, ChimeraX, or Mol*
```

That's it: you've run a protein-folding pipeline end to end. Next, try embeddings:

```python
from keras_bio.protein import ESM2Model, ESMTokenizer

model = ESM2Model.from_hf("facebook/esm2_t6_8M_UR50D")   # pretrained weights from the HF Hub
emb = model.embed(["MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIV"],
                  tokenizer=ESMTokenizer(), pool="mean")  # (1, 320)
```

> [!TIP]
> No local GPU? **Every documentation page has a one-click Colab notebook**, free to run. [Start here →](https://colab.research.google.com/github/anas-rz/keras-bio/blob/main/notebooks/index.ipynb)
>
> Loading pretrained Hugging Face weights needs the conversion extras: `pip install "keras-bio[torch,transformers]"`.

---

## 🎁 What's included

Everything below is free and open source under Apache-2.0:

| You get | What it does for you |
| :--- | :--- |
| **5 foundation model families** | ESM-2, ESMFold, ProtT5, DNABERT, and HyenaDNA, covering proteins, DNA, and 3D structure |
| **20+ presets & checkpoints** | From `esm2_t6_8M` (fits on a laptop) to `esm2_t48_15B`, and from `hyenadna_tiny_1k` to `hyenadna_large_1m` (1M-bp context) |
| **One-line pretrained loading** | `Model.from_hf("org/checkpoint")` converts the official PyTorch weights for you |
| **Task heads** | Sequence classification, per-residue token classification, masked LM, and conditional generation |
| **Embedding API** | `.embed(seqs, tokenizer, pool="mean" \| "none")` for per-protein or per-residue features |
| **Structure tooling** | ESMFold with IPA, pLDDT/pTM confidence, and direct PDB export |
| **Contact prediction** | ESM-2 attention-based contacts with APC correction |
| **Dependency-free tokenizers** | Protein, k-mer, and nucleotide tokenizers with no `transformers` install required |
| **Weight-porting guides** | Step-by-step recipes for converting any compatible HF checkpoint |
| **Colab notebooks** | A runnable notebook for every docs page |
| **119 automated tests** | Layer, model, multi-backend, and parity tests on all three backends in CI |

### Supported models

| Domain | Model | Presets | Paper |
| :--- | :--- | :--- | :--- |
| Protein | **ESM-2** | `esm2_t6_8M_UR50D` … `esm2_t48_15B_UR50D` (6 sizes) | Lin et al., *Science* 2023 |
| Protein | **ProtT5** | `prot_t5_xl_half_uniref50-enc`, `prot_t5_xl_uniref50` | Elnaggar et al., *IEEE TPAMI* 2021 |
| DNA | **DNABERT** | `dnabert_3`, `dnabert_4`, `dnabert_5`, `dnabert_6` | Ji et al., *Bioinformatics* 2021 |
| DNA | **HyenaDNA** | `hyenadna_tiny_1k` … `hyenadna_large_1m` (7 sizes) | Nguyen et al., *NeurIPS* 2023 |
| 3D structure | **ESMFold** | `esmfold_v1`, `esmfold_tiny` | Lin et al., *Science* 2023 |

These are the same peer-reviewed models and checkpoints that researchers already use from the Hugging Face Hub. Keras-Bio reimplements them faithfully so you can use them in Keras 3.

---

## ✅ The parity guarantee

A reimplementation is only useful if it gives the **same answers** as the original. So every model ships with parity tests that load the official Hugging Face PyTorch model, run the same input through both implementations, and **fail CI** if the outputs drift:

| Model | What is compared | Max abs. difference allowed |
| :--- | :--- | :--- |
| ProtT5 | Encoder hidden states, full-model logits | `< 1e-4` |
| ESM-2 | Hidden states, contact maps (`< 1e-4`), MLM logits | `< 5e-4` |
| DNABERT | Hidden states, pooler output (`< 1e-4`), MLM logits | `< 5e-4` |
| HyenaDNA | Pretrained logits | `< 1e-4` |
| ESMFold | pLDDT, pTM (`< 1e-4`), distogram (`< 1e-3`), atom positions | `< 0.15 Å` |

**If you ever find an output that doesn't match the reference model, we treat it as a bug.** [Open an issue](https://github.com/anas-rz/keras-bio/issues) with the sequence and checkpoint, and it gets priority.

---

## 🧪 Real-world recipes

<details>
<summary><b>Fine-tune a protein classifier (e.g. subcellular localization)</b></summary>

```python
from keras_bio.protein import ProtT5EncoderModel, ProtT5ForSequenceClassification, ProtT5Tokenizer

encoder = ProtT5EncoderModel.from_hf("Rostlab/prot_t5_xl_half_uniref50-enc")
classifier = ProtT5ForSequenceClassification(encoder.config, num_classes=10)
# classifier.compile(...); classifier.fit(...)  — standard Keras training on any backend
```
</details>

<details>
<summary><b>Per-residue labels (secondary structure, binding sites)</b></summary>

```python
from keras_bio.protein import ESM2Config, ESM2ForTokenClassification

model = ESM2ForTokenClassification(ESM2Config.from_preset("esm2_t12_35M_UR50D"), num_labels=3)
```
</details>

<details>
<summary><b>Embed long genomic regions at single-nucleotide resolution</b></summary>

```python
from keras_bio.dna.hyena import HyenaDNAConfig, HyenaDNAModel, HyenaDNATokenizer

model = HyenaDNAModel(HyenaDNAConfig.from_preset("hyenadna_tiny_1k"))
emb = model.embed(["ACTG" * 256], tokenizer=HyenaDNATokenizer(), pool="mean")  # (1, 128)
```
</details>

<details>
<summary><b>Predict residue–residue contacts</b></summary>

```python
from keras_bio.protein import ESM2Model, ESMTokenizer

tokenizer, model = ESMTokenizer(), ESM2Model.from_hf("facebook/esm2_t6_8M_UR50D")
batch = tokenizer(["MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIV"], return_tensors="np")
contacts = model.predict_contacts(batch["input_ids"], attention_mask=batch["attention_mask"])
```
</details>

More recipes are in the [model guides](https://anas-rz.github.io/keras-bio/), each with an "Open in Colab" button.

---

## ❓ FAQ

**Do I need a GPU?** No. The small presets (`esm2_t6_8M_UR50D`, `hyenadna_tiny_1k`, `esmfold_tiny`) run on a laptop CPU. For the large ones, use the free Colab notebooks.

**I already use PyTorch / JAX / TensorFlow. Do I have to switch?** No. Keras-Bio runs *inside* your stack. Set `KERAS_BACKEND` and the models behave as native layers for that backend.

**Is this as accurate as the official models?** Yes, within the tolerances in the [parity table](#-the-parity-guarantee), which CI enforces on every change.

**Can I use my own checkpoint?** Yes. `from_hf` accepts any compatible Hugging Face repo ID or local path, and the [weight-porting guide](https://anas-rz.github.io/keras-bio/guides/weights_conversion/) covers the rest.

**Can I use it commercially?** Keras-Bio is Apache-2.0. Check each pretrained checkpoint's own license as well.

---

## 🗺 Roadmap

- [x] **Protein sequences**: ProtT5, ESM-2
- [x] **DNA sequences**: DNABERT, HyenaDNA
- [x] **3D structure**: ESMFold
- [ ] **3D structure**: AlphaFold
- [ ] **Molecules & drugs**: ChemBERTa, MolFormer
- [ ] **Single-cell omics**: Geneformer, scGPT

Keras-Bio is at **v0.1**, so the API is still taking shape. Feedback and pull requests made now have the most influence on how it looks at 1.0. Want a model sooner? [Upvote or request it in an issue](https://github.com/anas-rz/keras-bio/issues).

---

## 🤝 Join us

Keras-Bio is built by and for people working where machine learning meets biology. Here are some ways to help, starting with the smallest:

1. ⭐ **Star the repo** so other researchers can find it.
2. 🐛 **Report a bug or parity mismatch**: each one makes the library more trustworthy for everyone.
3. 📓 **Share a notebook** showing Keras-Bio on your own data.
4. 🧩 **Port a model** from the roadmap; the [weight-porting guide](https://anas-rz.github.io/keras-bio/guides/weights_conversion/) shows the pattern.

### Development

```bash
git clone https://github.com/anas-rz/keras-bio.git && cd keras-bio
pip install -e ".[dev]"

pytest tests/ -v                                                   # full suite
KERAS_BACKEND=torch pytest tests/protein/test_esm2_multibackend.py  # a single backend
python scripts/colab_notebooks.py                                  # regenerate notebooks after editing docs
```

---

## 📚 Citation

If Keras-Bio helps your research, please cite the original model papers. You can also cite this library:

```bibtex
@software{keras_bio,
  title  = {Keras-Bio: Multi-backend biological foundation models in Keras 3},
  author = {Raza, Muhammad Anas and contributors},
  url    = {https://github.com/anas-rz/keras-bio},
  year   = {2026}
}
```

<div align="center">

**Apache-2.0** · Built on [Keras 3](https://keras.io) · [Read the docs →](https://anas-rz.github.io/keras-bio/)

</div>
