"""Generate the concise 8-page general BioML Field Guide PDF for ML engineers.

Framework-agnostic, zero-fluff quick-start guide covering biological data &
formats, protein/DNA foundation models, 3D folding & inverse folding, small
molecules & single-cell omics, leak-proof evaluation, low-N adaptation, and
wet-lab DBTL — with only a brief ecosystem note on Page 8.

Rendered via headless Google Chrome HTML/CSS Paged Media for exact 8 Letter pages.
"""

from __future__ import annotations

import html as html_lib
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "docs" / "assets" / "downloads" / "keras-bio-bioml-guide.pdf"


def _sec_banner(num: str, tag: str, title: str, subtitle: str) -> str:
    return (
        f'<div class="ch-banner">'
        f'<div class="ch-meta">{tag} &nbsp;&middot;&nbsp; {num}</div>'
        f"<h1>{title}</h1>"
        f'<p class="ch-lead">{subtitle}</p>'
        f"</div>"
    )


def _callout(kind: str, title: str, body: str) -> str:
    return (
        f'<div class="callout callout-{kind}">'
        f'<div class="callout-title">{title}</div>'
        f'<div class="callout-body">{body}</div>'
        f"</div>"
    )


def _code(src: str, lang: str = "PYTHON") -> str:
    escaped = html_lib.escape(src.strip("\n"))
    return (
        f'<div class="code-wrap">'
        f'<div class="code-lang">{lang}</div>'
        f"<pre><code>{escaped}</code></pre>"
        f"</div>"
    )


def _svg_wrap(svg: str, caption: str = "") -> str:
    cap = f'<div class="fig-cap">{caption}</div>' if caption else ""
    return f'<div class="diagram-box">{svg}{cap}</div>'


def _page(num: int, header_right: str, body_html: str) -> str:
    return (
        f'<section class="page">'
        f'<header class="p-head">'
        f"<span>BIOML QUICK-START FIELD GUIDE</span>"
        f"<span>{header_right}</span>"
        f"</header>"
        f'<main class="p-body">{body_html}</main>'
        f'<footer class="p-foot">'
        f"<span>BioML for Machine Learning Engineers &middot; Concise Open Edition</span>"
        f'<span class="p-num">{num} / 8</span>'
        f"</footer>"
        f"</section>"
    )


# ---------------------------------------------------------------------------
# Crisp Framework-Agnostic Vector Diagrams
# ---------------------------------------------------------------------------


def _svg_central_dogma() -> str:
    return """<svg viewBox="0 0 820 198" width="100%" xmlns="http://www.w3.org/2000/svg">
  <rect width="820" height="198" rx="11" fill="#0b1120"/>
  <text x="20" y="25" fill="#fb923c" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700" letter-spacing="1">FROM MOLECULAR BIOLOGY TO ML TENSORS &amp; SYMMETRIES</text>
  <g transform="translate(20,42)">
    <rect width="142" height="134" rx="8" fill="#131c2e" stroke="#38bdf8" stroke-width="1.4"/>
    <text x="11" y="22" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="700">1. GENOMIC DNA</text>
    <text x="11" y="42" fill="#f8fafc" font-family="Inter,sans-serif" font-size="11.5" font-weight="700">4-Letter Code</text>
    <text x="11" y="61" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9">{A, C, G, T}</text>
    <text x="11" y="79" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.2">L = 1k – 1M+ bp</text>
    <text x="11" y="96" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.2">Rev-complement sym.</text>
    <text x="11" y="118" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="8.8">Shape: [B, L]</text>
  </g>
  <path d="M166,109 L180,109" stroke="#64748b" stroke-width="2"/><polygon points="180,104 188,109 180,114" fill="#64748b"/>
  <g transform="translate(190,42)">
    <rect width="142" height="134" rx="8" fill="#131c2e" stroke="#34d399" stroke-width="1.4"/>
    <text x="11" y="22" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="700">2. PROTEIN SEQ</text>
    <text x="11" y="42" fill="#f8fafc" font-family="Inter,sans-serif" font-size="11.5" font-weight="700">20 Amino Acids</text>
    <text x="11" y="61" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9">3 nt → 1 codon</text>
    <text x="11" y="79" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.2">L = 50 – 1,500 aa</text>
    <text x="11" y="96" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.2">Evolutionary priors</text>
    <text x="11" y="118" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="8.8">Shape: [B, L, d]</text>
  </g>
  <path d="M336,109 L350,109" stroke="#64748b" stroke-width="2"/><polygon points="350,104 358,109 350,114" fill="#64748b"/>
  <g transform="translate(360,42)">
    <rect width="142" height="134" rx="8" fill="#131c2e" stroke="#f472b6" stroke-width="1.4"/>
    <text x="11" y="22" fill="#f472b6" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="700">3. 3D FOLD</text>
    <text x="11" y="42" fill="#f8fafc" font-family="Inter,sans-serif" font-size="11.5" font-weight="700">Atomic Geometry</text>
    <text x="11" y="61" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9">N–Cα–C–O + χ₁..₄</text>
    <text x="11" y="79" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.2">SE(3) chiral frames</text>
    <text x="11" y="96" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.2">3D binding pockets</text>
    <text x="11" y="118" fill="#f472b6" font-family="JetBrains Mono,monospace" font-size="8.8">[B, L, 37, 3]</text>
  </g>
  <path d="M506,109 L520,109" stroke="#64748b" stroke-width="2"/><polygon points="520,104 528,109 520,114" fill="#64748b"/>
  <g transform="translate(530,42)">
    <rect width="132" height="134" rx="8" fill="#131c2e" stroke="#a78bfa" stroke-width="1.4"/>
    <text x="10" y="22" fill="#a78bfa" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="700">4. LIGANDS</text>
    <text x="10" y="42" fill="#f8fafc" font-family="Inter,sans-serif" font-size="11.5" font-weight="700">Small Molecules</text>
    <text x="10" y="61" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9">Graphs + 3D R</text>
    <text x="10" y="79" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.2">10 – 80 atoms</text>
    <text x="10" y="96" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.2">E(3) + Perm inv.</text>
    <text x="10" y="118" fill="#a78bfa" font-family="JetBrains Mono,monospace" font-size="8.8">X:[N,d], R:[N,3]</text>
  </g>
  <path d="M666,109 L678,109" stroke="#64748b" stroke-width="2"/><polygon points="678,104 686,109 678,114" fill="#64748b"/>
  <g transform="translate(688,42)">
    <rect width="112" height="134" rx="8" fill="#131c2e" stroke="#fbbf24" stroke-width="1.4"/>
    <text x="10" y="22" fill="#fbbf24" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="700">5. CELLS</text>
    <text x="10" y="42" fill="#f8fafc" font-family="Inter,sans-serif" font-size="11.5" font-weight="700">Single-Cell</text>
    <text x="10" y="61" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9">scRNA-seq UMI</text>
    <text x="10" y="79" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.2">~20k–60k genes</text>
    <text x="10" y="96" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.2">&gt;85% zero sparse</text>
    <text x="10" y="118" fill="#fbbf24" font-family="JetBrains Mono,monospace" font-size="8.8">[N_cells, G]</text>
  </g>
</svg>"""


def _svg_folding_pipeline() -> str:
    return """<svg viewBox="0 0 820 206" width="100%" xmlns="http://www.w3.org/2000/svg">
  <rect width="820" height="206" rx="11" fill="#0b1120"/>
  <text x="20" y="25" fill="#f472b6" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700" letter-spacing="1">END-TO-END 3D PROTEIN FOLDING (ALPHAFOLD2 / ESMFOLD PARADIGM)</text>
  <g transform="translate(20,40)">
    <rect width="152" height="114" rx="8" fill="#131c2e" stroke="#38bdf8" stroke-width="1.3"/>
    <text x="11" y="20" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="9.2" font-weight="700">1. INPUT PRIORS</text>
    <text x="11" y="40" fill="#f8fafc" font-family="Inter,sans-serif" font-size="10.2" font-weight="700">MSA or Protein LM</text>
    <text x="11" y="59" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.2">Single repr s: [L, c_s]</text>
    <text x="11" y="76" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.2">Pair repr z: [L, L, c_z]</text>
    <text x="11" y="96" fill="#94a3b8" font-family="Inter,sans-serif" font-size="8.8">Relative seq offset</text>
  </g>
  <path d="M176,97 L193,97" stroke="#94a3b8" stroke-width="2"/><polygon points="193,92 201,97 193,102" fill="#94a3b8"/>
  <g transform="translate(204,40)">
    <rect width="194" height="114" rx="8" fill="#131c2e" stroke="#a78bfa" stroke-width="1.3"/>
    <text x="11" y="20" fill="#a78bfa" font-family="JetBrains Mono,monospace" font-size="9.2" font-weight="700">2. FOLDING TRUNK</text>
    <text x="11" y="40" fill="#f8fafc" font-family="Inter,sans-serif" font-size="10.2" font-weight="700">Evoformer Blocks (48×)</text>
    <text x="11" y="59" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.2">• Pair-biased Seq Attention</text>
    <text x="11" y="75" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.2">• Outer Product Mean (s→z)</text>
    <text x="11" y="91" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.2">• Triangle Mult &amp; Attention</text>
    <text x="11" y="106" fill="#a78bfa" font-family="JetBrains Mono,monospace" font-size="8.5">Enforces 3D triangle ineq.</text>
  </g>
  <path d="M402,97 L419,97" stroke="#94a3b8" stroke-width="2"/><polygon points="419,92 427,97 419,102" fill="#94a3b8"/>
  <g transform="translate(430,40)">
    <rect width="186" height="114" rx="8" fill="#131c2e" stroke="#f472b6" stroke-width="1.3"/>
    <text x="11" y="20" fill="#f472b6" font-family="JetBrains Mono,monospace" font-size="9.2" font-weight="700">3. STRUCTURE MODULE</text>
    <text x="11" y="40" fill="#f8fafc" font-family="Inter,sans-serif" font-size="10.2" font-weight="700">SE(3) IPA (8× shared)</text>
    <text x="11" y="59" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.2">• Local frames T_i=(R_i, t_i)</text>
    <text x="11" y="75" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.2">• Invariant Point Attention</text>
    <text x="11" y="91" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.2">• Quaternion frame updates</text>
    <text x="11" y="106" fill="#f472b6" font-family="JetBrains Mono,monospace" font-size="8.5">7 torsions → Atom37</text>
  </g>
  <path d="M620,97 L637,97" stroke="#94a3b8" stroke-width="2"/><polygon points="637,92 645,97 637,102" fill="#94a3b8"/>
  <g transform="translate(648,40)">
    <rect width="152" height="114" rx="8" fill="#131c2e" stroke="#34d399" stroke-width="1.3"/>
    <text x="11" y="20" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="9.2" font-weight="700">4. OUTPUTS &amp; LOSS</text>
    <text x="11" y="40" fill="#f8fafc" font-family="Inter,sans-serif" font-size="10.2" font-weight="700">Coords + Confidence</text>
    <text x="11" y="59" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.2">• Heavy atoms [L, 37, 3]</text>
    <text x="11" y="75" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.2">• pLDDT, pTM, ipTM, PAE</text>
    <text x="11" y="91" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="8.6">FAPE SE(3)-invariant loss</text>
  </g>
  <path d="M523,154 L523,189 L301,189 L301,161" fill="none" stroke="#fb923c" stroke-width="1.6" stroke-dasharray="4,3"/>
  <polygon points="296,163 301,154 306,163" fill="#fb923c"/>
  <text x="412" y="180" text-anchor="middle" fill="#fb923c" font-family="JetBrains Mono,monospace" font-size="8.8" font-weight="700">RECYCLING (R = 3–4 passes: s, z, binned Cβ distogram)</text>
</svg>"""


def _svg_data_leakage() -> str:
    return """<svg viewBox="0 0 820 176" width="100%" xmlns="http://www.w3.org/2000/svg">
  <rect width="820" height="176" rx="11" fill="#0b1120"/>
  <text x="20" y="24" fill="#f87171" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700" letter-spacing="1">WHY RANDOM SPLITS BREAK BIOML: HOMOLOG, SCAFFOLD &amp; DONOR LEAKAGE</text>
  <g transform="translate(20,38)">
    <rect width="380" height="122" rx="8" fill="#231318" stroke="#ef4444" stroke-width="1.3"/>
    <text x="12" y="20" fill="#f87171" font-family="Inter,sans-serif" font-size="11" font-weight="700">✗ Random 80/20 Split (Illusion of Accuracy)</text>
    <text x="12" y="39" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9.2">95%-identical homologs:  [Train] [Train] [Test!]</text>
    <text x="12" y="55" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9.2">Same chemical scaffold:  [Train] [Test!] [Train]</text>
    <text x="12" y="71" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9.2">Same patient / donor:    [Train] [Train] [Test!]</text>
    <rect x="12" y="83" width="356" height="28" rx="5" fill="#3b1219"/>
    <text x="20" y="101" fill="#fca5a5" font-family="JetBrains Mono,monospace" font-size="8.8">Offline R² = 0.94  →  Prospective Wet-Lab ρ = 0.12</text>
  </g>
  <g transform="translate(420,38)">
    <rect width="380" height="122" rx="8" fill="#0d221c" stroke="#10b981" stroke-width="1.3"/>
    <text x="12" y="20" fill="#34d399" font-family="Inter,sans-serif" font-size="11" font-weight="700">✓ Grouped Biological Split (True Generalization)</text>
    <text x="12" y="39" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9.2">Cluster A (&lt;30% seq id): [Train] [Train] [Train]</text>
    <text x="12" y="55" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9.2">Cluster B (novel core):  [Val  ] [Val  ] [Val  ]</text>
    <text x="12" y="71" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9.2">Cluster C (unseen):      [Test ] [Test ] [Test ]</text>
    <rect x="12" y="83" width="356" height="28" rx="5" fill="#103329"/>
    <text x="20" y="101" fill="#6ee7b7" font-family="JetBrains Mono,monospace" font-size="8.8">MMseqs2 (Seq) · Murcko (Drugs) · Donor/Gene (scRNA)</text>
  </g>
</svg>"""


def _svg_e3_symmetry() -> str:
    return """<svg viewBox="0 0 820 156" width="100%" xmlns="http://www.w3.org/2000/svg">
  <rect width="820" height="156" rx="11" fill="#0b1120"/>
  <text x="20" y="23" fill="#a78bfa" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700" letter-spacing="1">3D MOLECULAR SYMMETRY: INVARIANCE VS. EQUIVARIANCE</text>
  <g transform="translate(20,36)">
    <rect width="380" height="104" rx="8" fill="#131c2e" stroke="#38bdf8" stroke-width="1.3"/>
    <text x="12" y="20" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="700">INVARIANCE: f(Q·x + t) = f(x)</text>
    <text x="12" y="40" fill="#e2e8f0" font-family="Inter,sans-serif" font-size="9.5">Scalar properties (energy E, binding ΔG, LogP) never change</text>
    <text x="12" y="55" fill="#e2e8f0" font-family="Inter,sans-serif" font-size="9.5">under global rotation Q or translation t.</text>
    <rect x="12" y="67" width="356" height="26" rx="5" fill="#1e293b"/>
    <text x="20" y="84" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="8.8">Built from pairwise distances ‖x_i − x_j‖ (SchNet, MPNN)</text>
  </g>
  <g transform="translate(420,36)">
    <rect width="380" height="104" rx="8" fill="#131c2e" stroke="#f472b6" stroke-width="1.3"/>
    <text x="12" y="20" fill="#f472b6" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="700">EQUIVARIANCE: g(Q·x + t) = Q·g(x) + t</text>
    <text x="12" y="40" fill="#e2e8f0" font-family="Inter,sans-serif" font-size="9.5">3D vectors (atomic forces F = −∇E, denoised coordinates)</text>
    <text x="12" y="55" fill="#e2e8f0" font-family="Inter,sans-serif" font-size="9.5">MUST rotate identically with the input geometry.</text>
    <rect x="12" y="67" width="356" height="26" rx="5" fill="#1e293b"/>
    <text x="20" y="84" fill="#f472b6" font-family="JetBrains Mono,monospace" font-size="8.8">EGNN: x_i ← x_i + Σ (x_i − x_j) · φ_x(m_ij)</text>
  </g>
</svg>"""


# ---------------------------------------------------------------------------
# 8 Concise, High-Signal Pages (Pages 1–7: 100% General BioML; Page 8: Brief Ecosystem)
# ---------------------------------------------------------------------------


def build_pages() -> list[str]:
    pages: list[str] = []

    # PAGE 1: COVER
    pages.append(
        """
<section class="page cover-page">
  <div class="cover-top">
    <span class="cover-pill">FREE 8-PAGE QUICK-START GUIDE &middot; GENERAL BIOML</span>
    <span class="cover-ver">2026 TECHNICAL FIELD GUIDE</span>
  </div>
  <div class="cover-main">
    <div class="cover-kicker">ZERO-FLUFF COMPUTATIONAL BIOLOGY FOR ML ENGINEERS</div>
    <h1 class="cover-title">BioML for Machine Learning Engineers</h1>
    <p class="cover-sub">
      Everything an ML engineer actually needs to start building in computational biology—compressed into 8 crisp, framework-agnostic pages covering biological data &amp; formats, protein &amp; DNA models, 3D folding, inverse folding, small-molecule GNNs, single-cell omics, leak-proof evaluation, and wet-lab DBTL.
    </p>
    <div class="cover-stats">
      <div><strong>8</strong><span>Focused Pages</span></div>
      <div><strong>5</strong><span>Bio Modalities</span></div>
      <div><strong>15 min</strong><span>Read Time</span></div>
      <div><strong>0</strong><span>Framework Lock-In</span></div>
    </div>
    <div class="cover-toc">
      <div class="cover-toc-title">INSIDE THIS 8-PAGE GUIDE</div>
      <div class="cover-toc-grid">
        <div><strong>p. 2</strong> &nbsp; Biology → ML Tensors &amp; Symmetries</div>
        <div><strong>p. 3</strong> &nbsp; Formats, Assays &amp; Data Traps</div>
        <div><strong>p. 4</strong> &nbsp; Protein &amp; Long-Context DNA LMs</div>
        <div><strong>p. 5</strong> &nbsp; 3D Folding, IPA &amp; Inverse Folding</div>
        <div><strong>p. 6</strong> &nbsp; Small-Molecule GNNs &amp; Single-Cell</div>
        <div><strong>p. 7</strong> &nbsp; Leak-Proof Splits, LoRA &amp; DBTL</div>
        <div><strong>p. 8</strong> &nbsp; Public Datasets &amp; Open Tooling</div>
      </div>
    </div>
  </div>
  <div class="cover-foot">
    <div>
      <strong>Framework-Agnostic Technical Reference</strong><br/>
      Built for ML engineers, AI researchers, and applied scientists
    </div>
    <div style="text-align:right">
      <strong>Free Open Edition</strong><br/>
      Published via the Keras-Bio Open Documentation Initiative
    </div>
  </div>
</section>
"""
    )

    # PAGE 2: BIOLOGY -> ML TENSORS & CORE DIFFERENCES
    pages.append(
        _page(
            2,
            "1 · The Biology → ML Tensor Mental Map",
            f"""
{_sec_banner("SECTION 01", "FOUNDATIONS", "From Molecular Biology to ML Tensors", "How living systems map onto discrete vocabularies, 3D symmetry groups, and experimental ML targets.")}
<p>Molecular biology is a physical compiler: <strong>DNA</strong> (4-letter double-stranded storage) → <strong>mRNA</strong> (transcribed &amp; spliced) → <strong>Protein</strong> (20-letter amino acid chain, 3 bases = 1 codon) → <strong>3D Fold</strong> (physical nanomachines interacting with ligands inside <strong>cells</strong>).</p>
{_svg_wrap(_svg_central_dogma())}
<table class="data-tbl compact-tbl">
  <thead><tr><th>Modality</th><th>Canonical Tensor</th><th>Physical Symmetry</th><th>Core Benchmarks</th></tr></thead>
  <tbody>
    <tr><td><strong>Genomic DNA</strong></td><td><code>[B, L]</code> (1k – 1M+ bp)</td><td>Reverse-complement (<code>5'→3'</code> ↔ <code>3'→5'</code>)</td><td>Genomic Benchmarks, BEND, ClinVar</td></tr>
    <tr><td><strong>Protein Seq / MSA</strong></td><td><code>[B, L]</code> or <code>[B, N_msa, L]</code></td><td>Row-perm invariant across homologs</td><td>ProteinGym (DMS), FLIP, TAPE</td></tr>
    <tr><td><strong>3D Protein Structure</strong></td><td><code>[B, L, 4/14/37, 3]</code></td><td><strong><em>SE</em>(3)</strong> (rotations + translations; L-chiral!)</td><td>CASP, CAMEO, CATH 4.2, PDBbind</td></tr>
    <tr><td><strong>Small Molecules</strong></td><td>Graph <code>(X, E)</code> + 3D <code>[N, 3]</code></td><td>Node permutation + <strong><em>E</em>(3)/<em>SE</em>(3)</strong></td><td>MoleculeNet, TDC, QM9, PoseBusters</td></tr>
    <tr><td><strong>Single-Cell Omics</strong></td><td>Sparse <code>[N_cells, ~20k–60k]</code></td><td>Gene-set permutation invariance</td><td>scIB, Perturb-seq (Norman/Replogle)</td></tr>
  </tbody>
</table>
<h2>Four Ways BioML Breaks Standard NLP / Vision Assumptions</h2>
<div class="two-col">
  <div class="mini-card">
    <h3>1. Deeply Non-i.i.d. Data</h3>
    <p>Evolutionary homologs, chemical series, and patient replicates cluster tightly. Random splits leak near-clones into your test set and collapse in the wet lab.</p>
  </div>
  <div class="mini-card">
    <h3>2. Physical Symmetries Are Hard Constraints</h3>
    <p>Rotating a molecule never changes its energy; mirror-reflecting an L-protein makes an unphysical D-protein. Bake <em>SE</em>(3)/<em>E</em>(3) and RC symmetry into models.</p>
  </div>
  <div class="mini-card">
    <h3>3. Expensive, Noisy, Log-Scale Labels</h3>
    <p>Assays cost &#36;5–&#36;500/point with 10–30% noise. Always model binding/potency (<em>K<sub>D</sub></em>, IC<sub>50</sub>) in <strong>log space</strong> because free energy Δ<em>G</em> = <em>RT</em> ln <em>K<sub>D</sub></em>.</p>
  </div>
  <div class="mini-card">
    <h3>4. Epistasis &amp; Multi-Objective Reality</h3>
    <p>Mutations interact nonlinearly in 3D (epistasis), and potency alone fails without solubility, stability, low toxicity, and synthesizability.</p>
  </div>
</div>
""",
        )
    )

    # PAGE 3: BIOLOGICAL DATA, FORMATS & PREPROCESSING TRAPS
    pages.append(
        _page(
            3,
            "2 · Biological Formats, Assays & Preprocessing Traps",
            f"""
{_sec_banner("SECTION 02", "DATA & FORMATS", "Biological Data Formats & Silent Preprocessing Bugs", "The 20 amino acids, standard scientific file formats, and the parsing traps that quietly ruin BioML datasets.")}
<h2>2.1 The 20 Canonical Amino Acids (Physicochemical Quick Reference)</h2>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Class</th><th>1-Letter</th><th>Structural / Functional Role</th></tr></thead>
  <tbody>
    <tr><td><strong>Hydrophobic Core</strong></td><td><code>A, V, I, L, M</code></td><td>Pack inside water-excluding protein cores; <code>M</code> (<code>ATG</code>) starts translation</td></tr>
    <tr><td><strong>Aromatic</strong></td><td><code>F, W, Y</code></td><td>Large rings; π-stacking and binding-interface anchors (<code>Y</code> common in antibodies)</td></tr>
    <tr><td><strong>Positive / Negative</strong></td><td><code>K, R, H</code> &nbsp;/&nbsp; <code>D, E</code></td><td>Salt bridges, DNA binding; <code>H, D, E</code> dominate enzyme catalysis &amp; metal binding</td></tr>
    <tr><td><strong>Polar Uncharged</strong></td><td><code>S, T, N, Q</code></td><td>Hydrogen bonding, phosphorylation (<code>S/T</code>), N-linked glycosylation (<code>N-X-S/T</code>)</td></tr>
    <tr><td><strong>Special</strong></td><td><code>C, G, P</code></td><td><code>C</code> forms covalent <code>S–S</code> disulfides; <code>G</code> ultra-flexible turns; <code>P</code> rigid helix breaker</td></tr>
  </tbody>
</table>
<h2>2.2 Standard Scientific File Formats</h2>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Format</th><th>Modality &amp; Usage</th><th>Key Engineering Detail</th></tr></thead>
  <tbody>
    <tr><td><strong>FASTA / MSA (<code>.fa</code>, <code>.a3m</code>)</strong></td><td>DNA &amp; protein sequences</td><td>Use clustered <strong>UniRef50/90</strong> (not raw UniRef100) to avoid memorizing duplicates</td></tr>
    <tr><td><strong>mmCIF / PDB (<code>.cif</code>, <code>.pdb</code>)</strong></td><td>Experimental 3D structures</td><td>Prefer <strong>mmCIF</strong> (PDB breaks &gt;99k atoms); pad residues to <code>Atom14</code> or <code>Atom37</code> + mask</td></tr>
    <tr><td><strong>SMILES / SELFIES / SDF</strong></td><td>2D &amp; 3D small molecules</td><td>SMILES is non-unique (always canonicalize); SELFIES is 100% syntactically valid</td></tr>
    <tr><td><strong>AnnData (<code>.h5ad</code>)</strong></td><td>Single-cell UMI count matrices</td><td>85–95% zeros (technical dropout); normalize each cell's library depth + <code>log1p</code></td></tr>
  </tbody>
</table>
<h2>2.3 Six Silent Data Traps to Catch Before Training</h2>
<ol>
  <li><strong>Dropping <code>HETATM</code> cofactors &amp; metals:</strong> Strip bulk water (<code>HOH</code>), but <em>keep</em> catalytic ions (<code>ZN</code>, <code>MG</code>, <code>FE</code>) and substrates (<code>ATP</code>, <code>HEM</code>) or enzyme models will pack side chains straight through the active site.</li>
  <li><strong>Missing loops &amp; chain breaks:</strong> Crystal structures often lack disordered loops; consecutive bonded Cα–Cα atoms are ~<strong>3.8 Å</strong> apart—distances &gt; 4.5 Å flag a gap. Always track coordinate masks and <code>(chain, res_seq, icode)</code>.</li>
  <li><strong>Uncleaned chemical salts &amp; tautomers:</strong> Strip counterions (<code>[Na+]</code>, <code>[Cl-]</code>), canonicalize isomeric SMILES + tautomers, and aggregate replicate assays <em>before</em> splitting so identical drugs don't leak across splits.</li>
  <li><strong>Pooling padding tokens:</strong> Never call <code>hidden.mean(axis=1)</code> over padded batches—exclude <code>&lt;pad&gt;</code>, <code>&lt;cls&gt;</code>, <code>&lt;eos&gt;</code> with a binary residue mask.</li>
  <li><strong>DNA synthesis rejections:</strong> Avoid extreme GC (&lt;30% or &gt;65%), homopolymer runs (<code>AAAAAA</code>), and forbidden cloning cut sites when ordering designed DNA.</li>
  <li><strong>Raw linear <em>K<sub>D</sub></em> / IC<sub>50</sub> targets:</strong> Convert to p<em>K<sub>D</sub></em> = −log<sub>10</sub>(<em>K<sub>D</sub></em> in M) and handle assay floor/ceiling censoring explicitly.</li>
</ol>
{_callout("tip", "Quick scRNA-seq QC Rule", "Filter out empty droplets (&lt;200 genes), doublets (abnormally high UMI totals), and dying cells (&gt;10–20% mitochondrial reads), then normalize each cell to 10,000 counts and apply <code>log1p</code> before downstream modeling.")}
""",
        )
    )

    # PAGE 4: PROTEIN & GENOMIC FOUNDATION MODELS
    pages.append(
        _page(
            4,
            "3 · Protein & Long-Context Genomic Models",
            f"""
{_sec_banner("SECTION 03", "SEQUENCE MODELS", "Protein Language Models & Long-Context DNA", "Why unsupervised evolution pretraining predicts 3D contacts &amp; fitness, and how genomic models scale to 1M base pairs.")}
<h2>3.1 Protein Language Models (PLMs)</h2>
<p>Every natural sequence in UniRef50 is a survivor of 3.5B years of selection. When a Transformer predicts masked amino acids <em>p</em>(<em>x<sub>i</sub></em> | <em>x</em><sub>∖<em>i</em></sub>), spatially contacting residues co-vary—so attention heads spontaneously recover <strong>3D contact maps</strong> (via symmetrization + Average Product Correction, APC) and <strong>zero-shot mutational fitness</strong> with zero labeled wet-lab data.</p>
<div class="formula-box">Zero-Shot Masked Marginal Score: &nbsp; <em>s</em>(wt → mut) = log <em>p<sub>θ</sub></em>(<em>x<sub>i</sub></em> = mut | <em>x</em><sub>∖<em>i</em></sub>) − log <em>p<sub>θ</sub></em>(<em>x<sub>i</sub></em> = wt | <em>x</em><sub>∖<em>i</em></sub>)</div>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Family</th><th>Examples</th><th>Best Used For</th></tr></thead>
  <tbody>
    <tr><td><strong>Masked Encoder (RoPE)</strong></td><td>ESM-2 (8M–15B)</td><td>Zero-shot point mutation scoring, contact maps, fast residue embeddings</td></tr>
    <tr><td><strong>Encoder–Decoder</strong></td><td>ProtT5-XL (RMSNorm)</td><td>Strong per-residue &amp; localization feature extraction (encoder half alone)</td></tr>
    <tr><td><strong>Autoregressive Causal</strong></td><td>ProGen2 (151M–6.4B)</td><td>De novo sequence sampling (<em>τ</em> ≈ 0.7–1.0, top-<em>p</em>) &amp; variable-length indel scoring</td></tr>
    <tr><td><strong>MSA / Retrieval</strong></td><td>MSA Transformer, EVE</td><td>+0.03–0.08 higher ρ on deep natural families (&gt;1k homologs); fails on orphan/de novo proteins</td></tr>
  </tbody>
</table>
<h2>3.2 Genomic Foundation Models &amp; The <em>O</em>(<em>L</em>²) Wall</h2>
<p>DNA has only 4 letters (low per-token information), yet enhancers regulate genes from <strong>50,000–500,000+ bp away</strong>—while a <em>single</em> base-pair SNP can break splicing. Standard quadratic self-attention explodes at 1M bp, driving three architectural strategies:</p>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Strategy</th><th>Examples</th><th>Tokenization &amp; Complexity</th><th>Tradeoff</th></tr></thead>
  <tbody>
    <tr><td><strong>k-mer / BPE Transformers</strong></td><td>DNABERT, NT, DNABERT-2</td><td>Overlapping <em>k</em>-mers or BPE; <em>O</em>(<em>L</em>²)</td><td>Good for 512 bp–4 kb; BPE boundaries shift on 1-bp indels; mask contiguous <em>k</em>-spans!</td></tr>
    <tr><td><strong>FFT Long Convolutions</strong></td><td>HyenaDNA, Evo</td><td>1-bp tokens; <strong><em>O</em>(<em>L</em> log <em>L</em>)</strong> via FFT</td><td>Reaches 1M bp at 1-bp resolution: (<em>u</em> ∗ <em>h</em>) = ℱ<sup>−1</sup>(ℱ(<em>u</em>) ⊙ ℱ(<em>h</em>))</td></tr>
    <tr><td><strong>State-Space / Hybrid</strong></td><td>Caduceus (Mamba), Enformer</td><td>1-bp SSM <strong><em>O</em>(<em>L</em>)</strong> or Conv+Attn bins</td><td>Caduceus bakes in RC equivariance; supervised Enformer/Borzoi still lead cis-regulation</td></tr>
  </tbody>
</table>
<h2>3.3 Practical Variant Effect Scoring (SNPs &amp; Indels)</h2>
<ul>
  <li><strong>Zero-shot ΔLL:</strong> Compute <code>log p_θ(alt) − log p_θ(ref)</code> centered on the variant; strongly negative ΔLL flags conserved/pathogenic sites.</li>
  <li><strong>Supervised embedding delta:</strong> Concatenate <code>[h(ref), h(alt), h(alt) − h(ref)]</code> into a lightweight head trained on ClinVar/eQTL/MPRA data.</li>
  <li><strong>Always apply reverse-complement averaging:</strong> <code>ŷ = 0.5 · (f(x) + f(revcomp(x)))</code> at inference time, and always split genomic benchmarks by <strong>whole chromosome</strong> (deduplicating repetitive elements).</li>
</ul>
""",
        )
    )

    # PAGE 5: 3D FOLDING, INVERSE FOLDING & DE NOVO DESIGN
    pages.append(
        _page(
            5,
            "4 · 3D Folding, Inverse Folding & Protein Design",
            f"""
{_sec_banner("SECTION 04", "3D STRUCTURAL AI", "3D Structure Prediction, Inverse Folding & De Novo Design", "How SE(3)-equivariant networks predict atomic folds, design sequences for target pockets, and diffuse brand-new backbones.")}
<h2>4.1 Forward Folding: Evoformer + <em>SE</em>(3) Invariant Point Attention</h2>
<p>Modern folding models (AlphaFold2/3, ESMFold, OpenFold, Boltz) couple a per-residue <strong>single representation</strong> <strong>s</strong> ∈ ℝ<sup><em>L</em>×<em>c<sub>s</sub></em></sup> with a pairwise <strong>pair matrix</strong> <strong>z</strong> ∈ ℝ<sup><em>L</em>×<em>L</em>×<em>c<sub>z</sub></em></sup>. Evoformer <strong>triangular updates</strong> (<em>O</em>(<em>L</em>³)) enforce 3D triangle inequalities across residue triplets (<em>i, j, k</em>) before the Structure Module refines rigid residue frames <em>T<sub>i</sub></em> = (<em>R<sub>i</sub></em>, <strong>t</strong><sub><em>i</em></sub>) ∈ <em>SE</em>(3) via <strong>Invariant Point Attention (IPA)</strong>—comparing 3D query/key points in global space so attention is strictly <em>SE</em>(3)-invariant while quaternion frame updates are <em>SE</em>(3)-equivariant.</p>
{_svg_wrap(_svg_folding_pipeline())}
<div class="two-col">
  <div class="mini-card">
    <h3>Confidence &amp; Alignment Metrics</h3>
    <ul>
      <li><strong>pLDDT (0–100):</strong> Local atomic confidence (&gt;80 reliable; &lt;50 often real intrinsic disorder).</li>
      <li><strong>pTM / ipTM (0–1):</strong> Global fold (&gt;0.7) and binder interface (&gt;0.8) confidence.</li>
      <li><strong>PAE / iPAE (Å):</strong> Pairwise alignment error (&lt;10 Å strong interface).</li>
      <li><strong>Kabsch RMSD &amp; TM-score:</strong> Align with det(<em>R</em>) = +1; TM-score &gt; 0.5 = same fold.</li>
    </ul>
  </div>
  <div class="mini-card">
    <h3>All-Atom &amp; Next-Gen Folding</h3>
    <ul>
      <li><strong>Side-chain kinematics:</strong> Predict 7 torsion pairs (ω, φ, ψ, χ₁..₄) to place all <code>Atom37</code> heavy atoms with exact bond lengths.</li>
      <li><strong>AlphaFold3 / Boltz / Chai:</strong> Replace deterministic IPA with all-atom conditional diffusion to co-fold proteins + DNA + RNA + small-molecule ligands + ions.</li>
    </ul>
  </div>
</div>
<h2>4.2 Inverse Folding &amp; De Novo Backbone Generation</h2>
<ul>
  <li><strong>Inverse Folding (ProteinMPNN / ESM-IF):</strong> Models <em>p</em>(seq | 3D backbone) on an <em>E</em>(3)-invariant <em>k</em>-NN graph (<em>k</em>=48) of 25 pairwise <code>{{N, Cα, C, O, virtual Cβ}}</code> RBF distances using randomized autoregressive decoding—natively supporting fixed catalytic sites, chain symmetry, and AA omissions (e.g., omit <code>C</code>).</li>
  <li><strong>Ligand-Aware Design (LigandMPNN):</strong> Conditions every residue on its <em>M</em>=25 nearest non-polymer atoms (substrates, ATP, heme, Zn²⁺/Mg²⁺) via periodic-table features + local-frame orientation vectors—preventing steric clashes inside enzyme pockets.</li>
  <li><strong>De Novo Backbone Diffusion (RFdiffusion / FrameDiff / FrameFlow):</strong> Diffuses translations in ℝ³ and rotations on <em>SO</em>(3) (IGSO(3)) to generate novel scaffolds, motif-scaffolded vaccines, or target-conditioned binders from scratch.</li>
  <li><strong>Self-Consistency Filtering Funnel:</strong> Generate backbones → inverse-fold 8 seqs/backbone → re-fold with an orthogonal predictor → keep only <strong><code>scRMSD &lt; 2.0 Å</code>, <code>pLDDT &gt; 80</code>, <code>iPAE &lt; 10 Å</code></strong> + solubility/aggregation checks before ordering DNA.</li>
</ul>
""",
        )
    )

    # PAGE 6: SMALL-MOLECULE ML & SINGLE-CELL OMICS
    pages.append(
        _page(
            6,
            "5 · Small-Molecule ML & Single-Cell Omics",
            f"""
{_sec_banner("SECTION 05", "CHEMISTRY & CELLS", "Small-Molecule GNNs, MedChem & Single-Cell Models", "Representing drugs with fingerprints, 2D graphs, and E(3)-equivariant 3D networks—plus single-cell gene-expression transformers.")}
<h2>5.1 Small-Molecule ML: Fingerprints, 2D Graphs &amp; 3D Equivariant GNNs</h2>
<ul>
  <li><strong>ECFP4 (Morgan) + Trees/Ridge:</strong> Hash radius-2 atomic neighborhoods into binary bits; compare with <strong>Tanimoto</strong> <code>|a∩b|/|a∪b|</code>. Still a formidable baseline on &lt;2k-compound ADMET datasets. Watch for <strong>activity cliffs</strong> (Tanimoto &gt; 0.85 yet 100× potency jump!).</li>
  <li><strong>Chemical LMs &amp; 2D D-MPNNs:</strong> SMILES Transformers (ChemBERTa, MolFormer) transfer well in low data; directed-edge message passing (Chemprop / D-MPNN) avoids backtrack tottering and uses sum pooling to preserve molecular size.</li>
  <li><strong>3D Geometric GNNs:</strong> <strong>SchNet</strong> uses distance RBFs (<em>E</em>(3)-invariant; exact forces via <code>F = −∇E</code>); <strong>EGNN</strong> updates invariant node features and equivariant 3D coords jointly; spherical tensor models (MACE / NequIP) capture 3-body angles. Caveat: single vacuum conformers can underperform 2D GNNs on ADMET, and distance-only models ignore chiral mirror flips!</li>
</ul>
{_svg_wrap(_svg_e3_symmetry())}
<p><strong>Medicinal Chemistry Gates (Multi-Parameter Optimization):</strong> Potency alone fails clinically. Screen candidates with <strong>Lipinski Ro5</strong> (MW ≤ 500, LogP ≤ 5, HBD ≤ 5, HBA ≤ 10), <strong>QED &gt; 0.55</strong>, <strong>TPSA &lt; 140 Å²</strong> (&lt;90 Å² for CNS), zero <strong>PAINS/Brenk</strong> reactive alerts, and <strong>SA score &lt; 4.5</strong> (synthesizability) to stop generative reward hacking.</p>
<h2>5.2 Single-Cell RNA-seq Foundation Models</h2>
<p>Single-cell atlases (CELLxGENE, 50M+ cells) resolve individual cell states instead of blurred bulk tissue averages. Because genes have no 1D sequence order and 85–95% of counts are zeros, transformers tokenize non-zero expressed genes in two main ways:</p>
<div class="two-col">
  <div class="mini-card">
    <h3>Two Core Tokenizations</h3>
    <ul>
      <li><strong>Rank-Value (Geneformer):</strong> Normalize by corpus gene medians (demoting housekeeping genes) and sort genes from highest to lowest relative rank.</li>
      <li><strong>Value-Binned (scGPT):</strong> Quantize non-zero log counts into 51 bins; input = <code>Emb(gene) + Emb(bin)</code> without positional embeddings.</li>
    </ul>
  </div>
  <div class="mini-card">
    <h3>Tasks &amp; Crucial Reality Checks</h3>
    <ul>
      <li><strong>Tasks:</strong> Cell-type annotation, multi-study batch integration, in silico knockouts, Perturb-seq shift Δ<strong>x</strong>.</li>
      <li><strong>Mandatory checks:</strong> Compare against <strong>scVI/PCA</strong> and the <strong>training-mean perturbation baseline</strong>; score Pearson Δ strictly on top differentially expressed genes (DEGs), never 20k static genes!</li>
    </ul>
  </div>
</div>
""",
        )
    )

    # PAGE 7: LEAK-PROOF EVALUATION, LOW-N ADAPTATION & WET-LAB DBTL
    pages.append(
        _page(
            7,
            "6 · Leak-Proof Evaluation, Low-N Adaptation & DBTL",
            f"""
{_sec_banner("SECTION 06", "EVALUATION & WET-LAB LOOP", "Leak-Proof Splits, LoRA Adaptation & Closed-Loop DBTL", "How to avoid false confidence offline, adapt large models on 50–2,000 assay labels, and design diverse wet-lab rounds.")}
{_svg_wrap(_svg_data_leakage())}
<h2>6.1 Metrics That Actually Predict Wet-Lab Hit Rate</h2>
<p>Wet labs care about ranking the top 24–96 candidates they can afford to synthesize—not MSE on 50,000 dead variants. Prioritize <strong>Spearman rank ρ</strong> (ProteinGym standard), <strong>Top-K Enrichment / NDCG@K</strong>, <strong>AUPRC</strong> (for &lt;1% hit rates), and <strong>uncertainty calibration (ECE)</strong> so predicted σ(<em>x</em>) tracks real out-of-distribution error.</p>
<h2>6.2 The Low-N Adaptation Ladder (0 to 10,000+ Wet-Lab Labels)</h2>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Dataset Size <em>N</em></th><th>Best Strategy</th><th>Key Practical Detail</th></tr></thead>
  <tbody>
    <tr><td><code>N = 0</code></td><td>Zero-shot PLM PLL / folding confidence</td><td>Immediate enrichment filter before running any wet-lab assay</td></tr>
    <tr><td><code>N = 20 – 250</code></td><td>Frozen embeddings + L2 Ridge / GP + zero-shot scalar</td><td>Appending the 1-D zero-shot score to Ridge often beats fine-tuning!</td></tr>
    <tr><td><code>N = 250 – 5,000</code></td><td><strong>LoRA</strong> (<code>r=4–16, α=2r</code> on <code>q,k,v,o</code>)</td><td><code>W = W₀ + (α/r)AB</code> (&lt;1% trainable params); merges with 0 latency overhead</td></tr>
    <tr><td><code>Uncertainty</code></td><td><strong>Deep Ensemble (<em>K</em>=5–10)</strong> or GP + Conformal</td><td>Separates epistemic (explorable) vs. aleatoric (assay noise) error</td></tr>
  </tbody>
</table>
<h2>6.3 Closed-Loop Design–Build–Test–Learn (DBTL) Active Learning</h2>
<p>Real campaigns run 3–6 iterative rounds (Design in silico → Synthesize/Build → Measure assays → Retrain calibrated surrogates) instead of one-shot prediction:</p>
<div class="formula-box">Acquisition: &nbsp; UCB(<em>x</em>) = μ(<em>x</em>) + β · σ(<em>x</em>) &nbsp;&nbsp;|&nbsp;&nbsp; Multi-Objective: Non-Dominated Pareto Front / EHVI</div>
<ul>
  <li><strong>Never pick greedy Top-96:</strong> Top-K by score collapses onto 1–2 mutations, so one failure kills the whole plate. Enforce clustering caps (edit distance for proteins; Tanimoto &lt; 0.65 for drugs).</li>
  <li><strong>Use the 60 / 30 / 10 plate portfolio:</strong> ~60% high-confidence exploit (high μ, low σ), ~30% exploratory upside (high UCB / novel combinations), ~10% wild-type &amp; prior-champion controls to normalize plate drift.</li>
</ul>
{_callout("warn", "The 5-Item Pre-Synthesis Flight Check", "1) Grouped split verified (no homolog/scaffold/donor leak) &nbsp;·&nbsp; 2) Beats Ridge/ECFP/zero-shot/mean baseline &nbsp;·&nbsp; 3) Log-scale physical targets &nbsp;·&nbsp; 4) Synthesis &amp; developability gates passed &nbsp;·&nbsp; 5) Diverse plate + wild-type controls included.")}
""",
        )
    )

    # PAGE 8: PUBLIC DATASETS, ECOSYSTEM & BRIEF PRACTICE NOTE
    pages.append(
        _page(
            8,
            "7 · Datasets, Open Ecosystem & Putting It Into Practice",
            f"""
{_sec_banner("SECTION 07", "RESOURCES & NEXT STEPS", "Public Datasets, Benchmarks & Open-Source Ecosystem", "Where to get clean biological data, the standard libraries across science, and three concrete starter projects.")}
<h2>7.1 Essential Public Biological Databases &amp; ML Benchmarks</h2>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Modality</th><th>Core Open Databases</th><th>Standard ML Benchmarks</th></tr></thead>
  <tbody>
    <tr><td><strong>Proteins</strong></td><td>UniProt / UniRef50, BFD, MGnify, OAS (antibodies)</td><td>ProteinGym (217 DMS), FLIP, TAPE</td></tr>
    <tr><td><strong>3D Structures</strong></td><td>RCSB PDB (mmCIF), AlphaFold DB, ESM Atlas</td><td>CASP, CAMEO, CATH 4.2, PDBbind, PoseBusters</td></tr>
    <tr><td><strong>Genomics</strong></td><td>Ensembl, ENCODE, GTEx, ClinVar, gnomAD</td><td>Genomic Benchmarks, BEND</td></tr>
    <tr><td><strong>Small Molecules</strong></td><td>ChEMBL, PubChem, ZINC20, QM9, GEOM</td><td>MoleculeNet, TDC, Polaris</td></tr>
    <tr><td><strong>Single-Cell</strong></td><td>CELLxGENE Census, Human Cell Atlas, Replogle</td><td>scIB, Open Problems in Single-Cell</td></tr>
  </tbody>
</table>
<h2>7.2 Core Open-Source Scientific Ecosystem</h2>
<div class="two-col">
  <div class="mini-card">
    <h3>Domain Data &amp; Physics Tools</h3>
    <ul>
      <li><strong>Biopython / Biotite / Gemmi:</strong> FASTA &amp; PDB/mmCIF I/O.</li>
      <li><strong>RDKit:</strong> SMILES, ECFP4, Murcko scaffolds, QED, PAINS.</li>
      <li><strong>Scanpy / AnnData:</strong> Single-cell <code>.h5ad</code> QC &amp; normalization.</li>
      <li><strong>MMseqs2 / OpenMM / Vina:</strong> Clustering, MD &amp; docking.</li>
    </ul>
  </div>
  <div class="mini-card">
    <h3>Deep Learning Frameworks</h3>
    <ul>
      <li><strong>PyTorch / Hugging Face:</strong> Broadest research checkpoints.</li>
      <li><strong>JAX / Flax / Equinox:</strong> XLA TPU/GPU speed for folding &amp; GNNs.</li>
      <li><strong>Keras 3 (Multi-Backend):</strong> Single codebase running on JAX, PyTorch, or TensorFlow without lock-in.</li>
    </ul>
  </div>
</div>
<h2>7.3 Optional Multi-Backend Practice &amp; Starter Projects</h2>
<p>If you want to run all five modalities from this guide under one consistent API across <strong>JAX, PyTorch, or TensorFlow</strong> without stitching together separate repositories, the open-source <strong>Keras-Bio</strong> library (Apache-2.0, <code>https://anas-rz.github.io/keras-bio/</code>) provides ready-to-run implementations:</p>
{_code('''
# pip install keras-bio   (set KERAS_BACKEND="jax", "torch", or "tensorflow")
from keras_bio.protein.esm2 import ESM2ForMaskedLM, ESMTokenizer

model = ESM2ForMaskedLM(pretrained=True)
outputs = model(ESMTokenizer()(["MKTVRQERLKSIVRILERSK"]))
''', "PYTHON")}
{_callout("tip", "3 Weekend Projects to Lock In These Concepts", "<strong>1)</strong> Score a ProteinGym DMS assay zero-shot and compute Spearman ρ + Top-24 enrichment. &nbsp; <strong>2)</strong> Benchmark ECFP4+Ridge vs. a 2D GNN on a strict Murcko-scaffold MoleculeNet split. &nbsp; <strong>3)</strong> Inverse-fold a crystal backbone and verify self-consistency (<code>scRMSD &lt; 2 Å</code>).")}
""",
        )
    )

    assert len(pages) == 8, f"Expected exactly 8 pages, got {len(pages)}"
    full_joined = "\n".join(pages)
    for bad in ("{_sec_banner", "{_callout", "{_code", "{_svg_wrap"):
        assert bad not in full_joined, f"Unexpanded helper tag found in PDF HTML: {bad}"
    # Guardrail: pages 2..7 (all core content) must be 100% framework-agnostic (zero keras-bio!)
    core_pages = "\n".join(pages[1:7]).lower()
    assert "keras_bio" not in core_pages, "Found keras_bio in core BioML pages 2-7!"
    assert "keras-bio" not in core_pages, "Found keras-bio in core BioML pages 2-7!"
    return pages


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>BioML for Machine Learning Engineers — 8-Page Quick-Start Field Guide</title>
<style>
  @page { size: Letter; margin: 0; }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #0f172a; background: #ffffff;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
  }
  .page {
    width: 8.5in; height: 11in;
    padding: 0.50in 0.58in 0.46in 0.58in;
    position: relative; display: flex; flex-direction: column;
    page-break-after: always; break-after: page;
    overflow: hidden; background: #ffffff;
  }
  .page:last-child { page-break-after: auto; break-after: auto; }

  /* Cover */
  .cover-page {
    background: linear-gradient(145deg, #090e1a 0%, #111c33 55%, #1c1220 100%);
    color: #f8fafc;
    padding: 0.72in 0.72in 0.60in 0.72in;
    justify-content: space-between;
  }
  .cover-top {
    display: flex; justify-content: space-between; align-items: center;
    border-bottom: 1px solid rgba(148,163,184,0.22); padding-bottom: 14px;
  }
  .cover-pill {
    display: inline-block; padding: 6px 14px; border-radius: 999px;
    background: linear-gradient(90deg, #dc2626, #f97316); color: #fff;
    font-family: "JetBrains Mono", monospace; font-size: 9pt; font-weight: 700; letter-spacing: 0.08em;
  }
  .cover-ver { font-family: "JetBrains Mono", monospace; font-size: 8.8pt; color: #94a3b8; letter-spacing: 0.08em; }
  .cover-main { margin: auto 0; }
  .cover-kicker {
    font-family: "JetBrains Mono", monospace; font-size: 9.8pt; font-weight: 700;
    color: #fb923c; letter-spacing: 0.13em; margin-bottom: 12px;
  }
  .cover-title {
    font-size: 38pt; font-weight: 800; line-height: 1.07; margin: 0 0 16px 0;
    letter-spacing: -0.025em; color: #ffffff;
  }
  .cover-sub { font-size: 12pt; line-height: 1.54; color: #cbd5e1; max-width: 6.5in; margin: 0 0 24px 0; }
  .cover-stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 24px; }
  .cover-stats > div {
    background: rgba(30,41,59,0.72); border: 1px solid rgba(148,163,184,0.25);
    border-top: 3px solid #ef4444; border-radius: 10px; padding: 11px 8px; text-align: center;
  }
  .cover-stats strong { display: block; font-size: 19pt; font-weight: 800; color: #f8fafc; }
  .cover-stats span { font-size: 8.4pt; color: #94a3b8; }
  .cover-toc {
    background: rgba(15,23,42,0.75); border: 1px solid rgba(148,163,184,0.24);
    border-radius: 10px; padding: 14px 18px;
  }
  .cover-toc-title {
    font-family: "JetBrains Mono", monospace; font-size: 8.2pt; font-weight: 700;
    color: #fb923c; letter-spacing: 0.1em; margin-bottom: 9px;
  }
  .cover-toc-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 6px 18px;
    font-size: 9.2pt; color: #e2e8f0;
  }
  .cover-toc-grid strong { font-family: "JetBrains Mono", monospace; color: #38bdf8; }
  .cover-foot {
    display: flex; justify-content: space-between; font-size: 8.8pt; color: #94a3b8;
    border-top: 1px solid rgba(148,163,184,0.22); padding-top: 14px; line-height: 1.45;
  }
  .cover-foot strong { color: #f8fafc; }

  /* Running Header / Footer */
  .p-head {
    display: flex; justify-content: space-between;
    font-family: "JetBrains Mono", monospace; font-size: 7.4pt; font-weight: 600;
    color: #64748b; letter-spacing: 0.05em; border-bottom: 1px solid #e2e8f0;
    padding-bottom: 6px; margin-bottom: 10px; flex-shrink: 0;
  }
  .p-body { flex: 1; overflow: hidden; }
  .p-foot {
    display: flex; justify-content: space-between; font-size: 7.8pt; color: #64748b;
    border-top: 1px solid #e2e8f0; padding-top: 6px; margin-top: 8px; flex-shrink: 0;
  }
  .p-num { font-family: "JetBrains Mono", monospace; font-weight: 700; color: #0f172a; }

  /* Section Banner */
  .ch-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #f8fafc; border-left: 5px solid #dc2626;
    border-radius: 9px; padding: 10px 15px; margin-bottom: 10px;
  }
  .ch-meta {
    font-family: "JetBrains Mono", monospace; font-size: 7.4pt; font-weight: 700;
    color: #fb923c; letter-spacing: 0.1em; margin-bottom: 3px;
  }
  .ch-banner h1 { font-size: 15.5pt; line-height: 1.18; margin: 0 0 4px 0; color: #ffffff; }
  .ch-lead { font-size: 8.8pt; line-height: 1.4; color: #cbd5e1; margin: 0; }

  /* Typography */
  h2 {
    font-size: 11.4pt; font-weight: 800; color: #0f172a;
    margin: 9px 0 4px 0; padding-bottom: 2px; border-bottom: 1.5px solid #f1f5f9;
  }
  h3 { font-size: 9.4pt; font-weight: 700; color: #1e293b; margin: 0 0 4px 0; }
  p { font-size: 8.85pt; line-height: 1.46; color: #1e293b; margin: 0 0 6px 0; }
  ul, ol { margin: 3px 0 7px 0; padding-left: 16px; }
  li { font-size: 8.65pt; line-height: 1.42; color: #1e293b; margin-bottom: 3px; }
  code {
    font-family: "JetBrains Mono", monospace; font-size: 7.8pt;
    background: #f1f5f9; color: #b91c1c; padding: 1px 3.5px; border-radius: 3.5px;
  }

  /* Formula */
  .formula-box {
    background: #f8fafc; border: 1px solid #cbd5e1; border-left: 4px solid #0f172a;
    border-radius: 6px; padding: 7px 11px; margin: 6px 0 8px 0;
    font-family: "JetBrains Mono", monospace; font-size: 8.2pt; color: #0f172a; text-align: center;
  }

  /* Code */
  .code-wrap {
    position: relative; background: #0d1117; border-radius: 7px;
    padding: 9px 12px 8px 12px; margin: 6px 0 8px 0; border: 1px solid #1e293b;
  }
  .code-lang {
    position: absolute; top: 5px; right: 9px;
    font-family: "JetBrains Mono", monospace; font-size: 6.5pt; color: #64748b;
  }
  .code-wrap pre { margin: 0; white-space: pre-wrap; }
  .code-wrap code { background: transparent; color: #e2e8f0; padding: 0; font-size: 7.6pt; line-height: 1.42; }

  /* Tables */
  .data-tbl { width: 100%; border-collapse: collapse; margin: 5px 0 8px 0; font-size: 8.2pt; }
  .data-tbl th {
    background: #0f172a; color: #f8fafc; text-align: left;
    padding: 5px 7px; font-weight: 700; font-size: 7.8pt;
  }
  .data-tbl td { padding: 4.5px 7px; border-bottom: 1px solid #e2e8f0; vertical-align: top; line-height: 1.35; }
  .data-tbl tr:nth-child(even) td { background: #f8fafc; }
  .compact-tbl td { padding: 4px 6.5px; font-size: 7.95pt; }

  /* Callouts */
  .callout {
    border-radius: 7px; padding: 7.5px 11px; margin: 6px 0 7px 0;
    border-left: 4px solid #3b82f6; background: #eff6ff;
  }
  .callout-tip { border-left-color: #10b981; background: #ecfdf5; }
  .callout-warn { border-left-color: #dc2626; background: #fef2f2; }
  .callout-title { font-size: 8.4pt; font-weight: 800; color: #0f172a; margin-bottom: 2px; }
  .callout-body { font-size: 8.2pt; line-height: 1.4; color: #1e293b; }

  /* Diagrams */
  .diagram-box { margin: 6px 0 8px 0; text-align: center; }
  .diagram-box svg { display: block; width: 100%; height: auto; border-radius: 9px; }

  /* Cards */
  .two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 9px; margin: 6px 0; }
  .mini-card {
    background: #f8fafc; border: 1px solid #e2e8f0; border-top: 3px solid #dc2626;
    border-radius: 7px; padding: 7.5px 10px;
  }
  .mini-card p { font-size: 8.15pt; margin-bottom: 0; line-height: 1.38; }
  .mini-card li { font-size: 8.1pt; margin-bottom: 2.5px; line-height: 1.36; }
</style>
</head>
<body>
__PAGES__
</body>
</html>
"""


def main() -> None:
    pages = build_pages()
    html = HTML_TEMPLATE.replace("__PAGES__", "\n".join(pages))

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False, encoding="utf-8") as f:
        f.write(html)
        html_path = Path(f.name)

    try:
        cmd = [
            "google-chrome",
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--print-to-pdf-no-header",
            f"--print-to-pdf={OUT_PDF}",
            f"file://{html_path}",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally:
        html_path.unlink(missing_ok=True)

    size_kb = OUT_PDF.stat().st_size / 1024
    print(f"Generated PDF: {OUT_PDF} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
