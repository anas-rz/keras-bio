"""ProGen2 Sequence-Only Generation & Forward-Folding Validation Quickstart."""

import keras

from keras_bio.design import ProteinDesignPipeline
from keras_bio.protein.progen2 import (
    ProGen2Config,
    ProGen2ForCausalLM,
    ProGen2Tokenizer,
)
from keras_bio.structure.esmfold import ESMFoldConfig, ESMFoldModel

print(f"Running Keras with backend: {keras.backend.backend()}")

# 1. Initialize ProGen2 causal LM (lightweight preset for fast offline demo)
tok = ProGen2Tokenizer()
progen = ProGen2ForCausalLM(ProGen2Config.from_preset("progen2_tiny"))
esmfold = ESMFoldModel(ESMFoldConfig.from_preset("esmfold_tiny"))

# 2. Score a sequence with ProGen2
sample_seq = "MKTIIALSYIFCLVFA"
sc = progen.score_sequence(sample_seq, tokenizer=tok)
print(f"Sequence perplexity: {sc['perplexity']:.2f} (NLL={sc['mean_nll']:.3f})")

# 3. Sequence-only generation + ESMFold forward-folding validation via ProteinDesignPipeline
pipe = ProteinDesignPipeline(sequence_lm=progen, folding_model=esmfold)
res = pipe.design_sequence_only(
    prompt="1MKT",
    max_new_tokens=10,
    num_sequences=2,
    temperature=0.8,
    top_p=0.95,
    num_recycles=0,
    seed=42,
)
for i, cand in enumerate(res["candidates"]):
    print(
        f"Rank {i}: {cand['sequence']} "
        f"(pLDDT={cand['mean_plddt']:.3f}, pTM={cand['ptm']:.3f})"
    )
print("ProGen2 quickstart completed successfully!")
