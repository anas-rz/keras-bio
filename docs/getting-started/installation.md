# Installation

Getting from zero to a working model takes about two minutes.

## Installing Keras-Bio

Install the latest release from PyPI:

```bash
pip install keras-bio
```

!!! tip "Prefer not to install anything yet?"
    Every page in these docs has an **Open in Colab** button that runs it in a free notebook.

### Optional Extras

The core package only depends on Keras and NumPy. To load **pretrained weights** from the
Hugging Face Hub with `Model.from_hf(...)`, add the conversion extras:

```bash
# PyTorch support
pip install "keras-bio[torch]"

# Hugging Face transformers weight porting utilities
pip install "keras-bio[transformers]"
```

### Development Install

To work on `keras-bio` itself, clone the repository and install in editable mode:

```bash
git clone https://github.com/anas-rz/keras-bio.git
cd keras-bio

# Documentation build dependencies
pip install -e ".[docs]"

# Full development suite
pip install -e ".[dev]"
```

Every documentation page with Python examples has a matching Colab notebook in
`notebooks/`. After editing code in the docs, regenerate them with:

```bash
python scripts/colab_notebooks.py
```

---

## Selecting Your Backend

`keras-bio` operates on top of **Keras 3**. You can choose your backend before running any Python code by setting the `KERAS_BACKEND` environment variable.

=== "JAX"
    ```bash
    export KERAS_BACKEND=jax
    python your_script.py
    ```

=== "PyTorch"
    ```bash
    export KERAS_BACKEND=torch
    python your_script.py
    ```

=== "TensorFlow"
    ```bash
    export KERAS_BACKEND=tensorflow
    python your_script.py
    ```

Alternatively, set it programmatically before importing `keras`:

```python
import os
os.environ["KERAS_BACKEND"] = "jax"  # or "torch", "tensorflow"

import keras
import keras_bio
print("Active backend:", keras.backend.backend())
```

---

## What to do next

You now have a working install. Pick the result you want and follow that page:

- **Fold a protein into 3D** → [ESMFold](../models/structure/esmfold.md)
- **Embed proteins for a downstream model** → [ESM-2](../models/protein/esm2.md) or [ProtT5](../models/protein/prot_t5.md)
- **Embed DNA, including very long sequences** → [HyenaDNA](../models/dna/hyenadna.md) or [DNABERT](../models/dna/dnabert.md)
- **Run on TPU / GPU / production serving** → [Multi-Backend Guide](backends.md)

Stuck? [Open an issue](https://github.com/anas-rz/keras-bio/issues). Installation problems are bugs too.
