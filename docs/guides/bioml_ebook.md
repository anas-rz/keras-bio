# Free 8-Page PDF: BioML for Machine Learning Engineers

<div class="ebook-hero">
  <div>
    <span class="kb-announce-pill">
      <span class="kb-announce-dot" aria-hidden="true"></span>
      AVAILABLE FREE FOR A LIMITED TIME · 8-PAGE QUICK-START
    </span>
    <h2>BioML for Machine Learning Engineers</h2>
    <p>
      A concise, framework-agnostic 8-page technical cheat sheet for ML engineers entering computational biology. Zero fluff—just the essential biological formats, physical symmetries, protein/DNA/3D/molecular/single-cell models, leak-proof evaluation splits, and wet-lab DBTL workflows in a 15-minute read.
    </p>
    <div class="ebook-meta-row">
      <span class="ebook-meta-chip">8 Pages · Letter PDF</span>
      <span class="ebook-meta-chip">15-Min Read</span>
      <span class="ebook-meta-chip">Framework-Agnostic</span>
      <span class="ebook-meta-chip">Vector Diagrams</span>
      <span class="ebook-meta-chip">No Email Gate</span>
    </div>
    <div style="display:flex; flex-wrap:wrap; gap:0.75rem; align-items:center;">
      <a class="btn-primary" href="../../assets/downloads/keras-bio-bioml-guide.pdf" download="keras-bio-bioml-guide.pdf">
        Download Free 8-Page PDF (591 KB) &darr;
      </a>
      <a class="btn-secondary" href="../../assets/downloads/keras-bio-bioml-guide.pdf" target="_blank" rel="noopener" style="color:#f8fafc !important; border-color:rgba(148,163,184,0.45); background:rgba(15,23,42,0.7);">
        Open PDF in Browser &nearr;
      </a>
    </div>
  </div>
  <div class="ebook-cover-mock">
    <div class="ebook-kicker">ZERO-FLUFF COMPUTATIONAL BIOLOGY FOR ML ENGINEERS</div>
    <div class="ebook-book-title">BioML for Machine Learning Engineers</div>
    <div class="ebook-book-sub">
      Biology → ML Tensors · Formats &amp; Data Traps · Protein &amp; Long-Context DNA LMs · 3D Folding &amp; Inverse Folding · Small-Molecule GNNs &amp; Single-Cell · Leak-Proof Splits, LoRA &amp; Wet-Lab DBTL
    </div>
    <div class="ebook-book-foot">
      <span>8 Pages · 15-Min Read</span>
      <span>Framework-Agnostic</span>
    </div>
  </div>
</div>

!!! tip "Instant Open Download — No Sign-Up Required"
    We are keeping this concise 8-page BioML field guide **100% free with direct 1-click download** for a limited open release so any ML engineer can build crisp domain intuition in 15 minutes without wading through a 900-page textbook.

---

## Page-by-Page Breakdown

| Page | Section | What You Get (To the Point) |
| :---: | :--- | :--- |
| **1** | **Cover & Quick Index** | High-level map of all 5 biological modalities and page directory |
| **2** | **Biology → ML Tensors** | Central Dogma → tensor shapes (`[B, L]`, `Atom37`, molecular graphs, scRNA matrices), symmetries (`SE(3)`, `E(3)`, reverse-complement), and the 4 core ways BioML differs from NLP/Vision |
| **3** | **Formats, Assays & Data Traps** | The 20 amino acids cheat sheet, `FASTA`/`MSA`/`mmCIF`/`SMILES`/`h5ad`, and 6 silent preprocessing bugs (`HETATM` metals, chain breaks, salt stripping, log-scale `KD`, padding masks) |
| **4** | **Protein & Long-Context DNA LMs** | Masked PLMs (ESM-2, RoPE, zero-shot marginal log-odds), ProtT5, ProGen2, PLMs vs. MSAs, `O(L log L)` FFT convolutions (HyenaDNA), SSMs (Caduceus), and variant effect scoring (`ΔLL` + RC averaging) |
| **5** | **3D Folding & Inverse Folding** | Evoformer triangular updates, `SE(3)` rigid frames & IPA, pLDDT/ipTM/PAE cutoffs, `ProteinMPNN` & `LigandMPNN` atomic-context design, `SE(3)` backbone diffusion, and `scRMSD < 2 Å` filtering |
| **6** | **Small-Molecule GNNs & Single-Cell** | ECFP4 + Tanimoto & activity cliffs, 2D D-MPNNs, 3D `E(3)`-invariant SchNet & equivariant EGNN, MedChem filters (Ro5, QED, PAINS, SA), Geneformer vs. scGPT, and Perturb-seq mean-baseline reality checks |
| **7** | **Leak-Proof Splits, LoRA & DBTL** | Why random splits fail (MMseqs2, Murcko scaffold & donor holdouts), wet-lab metrics (Spearman ρ, Top-K, AUPRC), Low-N adaptation ladder (`N=0` → Ridge → LoRA → Deep Ensembles), UCB/Pareto & 60/30/10 diverse plates |
| **8** | **Datasets, Ecosystem & Next Steps** | Essential public databases (`UniRef50`, `ProteinGym`, `PDB`, `ChEMBL`, `TDC`, `CELLxGENE`), open scientific libraries (`Biopython`, `RDKit`, `Scanpy`, `PyTorch`, `JAX`, `Keras 3`), and 3 weekend starter projects |

<div style="text-align:center; margin: 2rem 0;">
  <a class="btn-primary" href="../../assets/downloads/keras-bio-bioml-guide.pdf" download="keras-bio-bioml-guide.pdf">
    Download the Free 8-Page BioML Guide (PDF) &darr;
  </a>
</div>

---

## Ready to Run Code After Reading?

- **[Beginner Track (0 → First Result in 60s)](../tracks/beginner.md)** — Run protein, DNA, molecule, and single-cell inference in 3 lines.
- **[Intermediate Track (LoRA, Hub & Enzyme Design)](../tracks/intermediate.md)** — Fine-tune with multi-backend LoRA and design enzyme pockets with LigandMPNN.
- **[Expert Track (DBTL, 3D GNNs & Custom Models)](../tracks/expert.md)** — Run closed-loop active learning campaigns and equivariant 3D molecular models.
