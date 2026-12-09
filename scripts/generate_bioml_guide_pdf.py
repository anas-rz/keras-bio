"""Generate the free 50-page general BioML Field Guide PDF for ML engineers.

Framework-agnostic technical handbook covering molecular biology fundamentals,
scientific file formats, protein/DNA/3D/molecular/single-cell foundation models,
leak-proof biological evaluation, low-data adaptation, and closed-loop wet-lab
DBTL workflows — with only a brief 2-page open-source ecosystem appendix at the
end (pages 49–50).

Uses HTML/CSS Paged Media rendered via headless Google Chrome so every diagram
is crisp vector SVG and page count is deterministic (exact 50 Letter pages).
"""

from __future__ import annotations

import html as html_lib
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "docs" / "assets" / "downloads" / "keras-bio-bioml-guide.pdf"


# ---------------------------------------------------------------------------
# HTML Layout Helpers
# ---------------------------------------------------------------------------


def _ch_banner(ch_num: int | str, part: str, title: str, subtitle: str) -> str:
    label = f"CHAPTER {int(ch_num):02d}" if isinstance(ch_num, int) else str(ch_num)
    return (
        f'<div class="ch-banner">'
        f'<div class="ch-meta">{part} &nbsp;&middot;&nbsp; {label}</div>'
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
        f"<span>BIOML FIELD GUIDE FOR ML ENGINEERS</span>"
        f"<span>{header_right}</span>"
        f"</header>"
        f'<main class="p-body">{body_html}</main>'
        f'<footer class="p-foot">'
        f"<span>BioML for Machine Learning Engineers &middot; Open Technical Edition</span>"
        f'<span class="p-num">{num} / 50</span>'
        f"</footer>"
        f"</section>"
    )


# ---------------------------------------------------------------------------
# Bespoke Conceptual Vector Diagrams (100% Framework-Agnostic)
# ---------------------------------------------------------------------------


def _svg_central_dogma() -> str:
    return """<svg viewBox="0 0 820 225" width="100%" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="bg1" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#0b1120"/><stop offset="100%" stop-color="#172033"/></linearGradient>
  </defs>
  <rect width="820" height="225" rx="12" fill="url(#bg1)"/>
  <text x="24" y="30" fill="#fb923c" font-family="JetBrains Mono,monospace" font-size="10.5" font-weight="700" letter-spacing="1.2">CONCEPT MAP · FROM MOLECULAR BIOLOGY TO ML TENSORS</text>
  <text x="24" y="48" fill="#94a3b8" font-family="Inter,sans-serif" font-size="11">Each stage of biology induces a distinct vocabulary, sequence length, and geometric symmetry group</text>
  <!-- 5 cards -->
  <g transform="translate(22,68)">
    <rect width="142" height="132" rx="9" fill="#131c2e" stroke="#38bdf8" stroke-width="1.4"/>
    <text x="12" y="24" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700">1. GENOMIC DNA</text>
    <text x="12" y="46" fill="#f8fafc" font-family="Inter,sans-serif" font-size="12" font-weight="700">4-Letter Code</text>
    <text x="12" y="65" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9.5">{A, C, G, T}</text>
    <text x="12" y="84" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.5">L = 1k – 1M+ bp</text>
    <text x="12" y="102" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.5">Reverse-complement</text>
    <text x="12" y="117" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="9">Shape: [B, L]</text>
  </g>
  <path d="M168,134 L182,134" stroke="#64748b" stroke-width="2"/><polygon points="182,129 190,134 182,139" fill="#64748b"/>
  <g transform="translate(192,68)">
    <rect width="142" height="132" rx="9" fill="#131c2e" stroke="#34d399" stroke-width="1.4"/>
    <text x="12" y="24" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700">2. PROTEIN SEQ</text>
    <text x="12" y="46" fill="#f8fafc" font-family="Inter,sans-serif" font-size="12" font-weight="700">20 Amino Acids</text>
    <text x="12" y="65" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9.5">3 nt → 1 codon</text>
    <text x="12" y="84" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.5">L = 50 – 1,500 aa</text>
    <text x="12" y="102" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.5">Evolutionary priors</text>
    <text x="12" y="117" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="9">Shape: [B, L, d]</text>
  </g>
  <path d="M338,134 L352,134" stroke="#64748b" stroke-width="2"/><polygon points="352,129 360,134 352,139" fill="#64748b"/>
  <g transform="translate(362,68)">
    <rect width="142" height="132" rx="9" fill="#131c2e" stroke="#f472b6" stroke-width="1.4"/>
    <text x="12" y="24" fill="#f472b6" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700">3. 3D FOLD</text>
    <text x="12" y="46" fill="#f8fafc" font-family="Inter,sans-serif" font-size="12" font-weight="700">Atomic Geometry</text>
    <text x="12" y="65" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9.5">N–Cα–C–O + χ₁..₄</text>
    <text x="12" y="84" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.5">SE(3) rigid frames</text>
    <text x="12" y="102" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.5">Chiral 3D pockets</text>
    <text x="12" y="117" fill="#f472b6" font-family="JetBrains Mono,monospace" font-size="9">[B, L, 37, 3]</text>
  </g>
  <path d="M508,134 L522,134" stroke="#64748b" stroke-width="2"/><polygon points="522,129 530,134 522,139" fill="#64748b"/>
  <g transform="translate(532,68)">
    <rect width="130" height="132" rx="9" fill="#131c2e" stroke="#a78bfa" stroke-width="1.4"/>
    <text x="11" y="24" fill="#a78bfa" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700">4. LIGANDS</text>
    <text x="11" y="46" fill="#f8fafc" font-family="Inter,sans-serif" font-size="12" font-weight="700">Small Molecules</text>
    <text x="11" y="65" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9.5">Graphs + 3D R</text>
    <text x="11" y="84" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.5">10 – 80 atoms</text>
    <text x="11" y="102" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.5">E(3) + Perm inv.</text>
    <text x="11" y="117" fill="#a78bfa" font-family="JetBrains Mono,monospace" font-size="9">X:[N,d], R:[N,3]</text>
  </g>
  <path d="M666,134 L678,134" stroke="#64748b" stroke-width="2"/><polygon points="678,129 686,134 678,139" fill="#64748b"/>
  <g transform="translate(688,68)">
    <rect width="112" height="132" rx="9" fill="#131c2e" stroke="#fbbf24" stroke-width="1.4"/>
    <text x="10" y="24" fill="#fbbf24" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700">5. CELLS</text>
    <text x="10" y="46" fill="#f8fafc" font-family="Inter,sans-serif" font-size="12" font-weight="700">Single-Cell</text>
    <text x="10" y="65" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9.5">scRNA-seq UMI</text>
    <text x="10" y="84" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.5">~20k–60k genes</text>
    <text x="10" y="102" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.5">&gt;85% zero sparse</text>
    <text x="10" y="117" fill="#fbbf24" font-family="JetBrains Mono,monospace" font-size="9">[N_cells, G]</text>
  </g>
</svg>"""


def _svg_plm_covariation() -> str:
    return """<svg viewBox="0 0 820 215" width="100%" xmlns="http://www.w3.org/2000/svg">
  <rect width="820" height="215" rx="12" fill="#0b1120"/>
  <text x="24" y="28" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="10.5" font-weight="700" letter-spacing="1.1">WHY MASKED LANGUAGE MODELING RECOVERS 3D PROTEIN STRUCTURE</text>
  <!-- Left box: Evolution -->
  <g transform="translate(24,46)">
    <rect width="235" height="148" rx="9" fill="#131c2e" stroke="#334155"/>
    <text x="14" y="22" fill="#f8fafc" font-family="Inter,sans-serif" font-size="11.5" font-weight="700">Evolutionary Survivors (UniRef)</text>
    <text x="14" y="46" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="10">Human:  M K T <tspan fill="#38bdf8" font-weight="700">D</tspan> V ... L <tspan fill="#f472b6" font-weight="700">K</tspan> A</text>
    <text x="14" y="66" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="10">Mouse:  M K T <tspan fill="#38bdf8" font-weight="700">E</tspan> V ... L <tspan fill="#f472b6" font-weight="700">R</tspan> A</text>
    <text x="14" y="86" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="10">Yeast:  M R S <tspan fill="#38bdf8" font-weight="700">K</tspan> I ... V <tspan fill="#f472b6" font-weight="700">D</tspan> A</text>
    <rect x="14" y="102" width="207" height="34" rx="6" fill="#1e293b"/>
    <text x="22" y="117" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">Pos 18 (&#8722;) touches Pos 142 (+) in 3D.</text>
    <text x="22" y="130" fill="#34d399" font-family="Inter,sans-serif" font-size="9.5">Charge flips together across species!</text>
  </g>
  <path d="M266,120 L292,120" stroke="#fb923c" stroke-width="2"/><polygon points="292,115 301,120 292,125" fill="#fb923c"/>
  <!-- Middle box: MLM Transformer -->
  <g transform="translate(304,46)">
    <rect width="232" height="148" rx="9" fill="#131c2e" stroke="#fb923c" stroke-width="1.3"/>
    <text x="14" y="22" fill="#fb923c" font-family="Inter,sans-serif" font-size="11.5" font-weight="700">Masked Transformer (RoPE)</text>
    <text x="14" y="45" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="10">M K T [MASK] V ... L K A</text>
    <rect x="14" y="58" width="204" height="38" rx="6" fill="#1e293b"/>
    <text x="22" y="74" fill="#f8fafc" font-family="Inter,sans-serif" font-size="9.5" font-weight="700">Self-Attention learns co-variation</text>
    <text x="22" y="88" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.2">Head h attends strongly from 18 &#8596; 142</text>
    <text x="14" y="116" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">Objective: maximize</text>
    <text x="14" y="134" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="9.5">log p(x_i | x_{∖i}) over 15% masks</text>
  </g>
  <path d="M542,120 L568,120" stroke="#34d399" stroke-width="2"/><polygon points="568,115 577,120 568,125" fill="#34d399"/>
  <!-- Right box: Emergent capabilities -->
  <g transform="translate(580,46)">
    <rect width="216" height="148" rx="9" fill="#131c2e" stroke="#34d399" stroke-width="1.3"/>
    <text x="14" y="22" fill="#34d399" font-family="Inter,sans-serif" font-size="11.5" font-weight="700">Emergent Downstream Power</text>
    <rect x="12" y="34" width="192" height="30" rx="5" fill="#1e293b"/>
    <text x="20" y="53" fill="#f8fafc" font-family="Inter,sans-serif" font-size="9.8"><tspan fill="#34d399" font-weight="700">1.</tspan> Zero-shot mutation fitness</text>
    <rect x="12" y="70" width="192" height="30" rx="5" fill="#1e293b"/>
    <text x="20" y="89" fill="#f8fafc" font-family="Inter,sans-serif" font-size="9.8"><tspan fill="#38bdf8" font-weight="700">2.</tspan> Unsupervised 3D contact maps</text>
    <rect x="12" y="106" width="192" height="30" rx="5" fill="#1e293b"/>
    <text x="20" y="125" fill="#f8fafc" font-family="Inter,sans-serif" font-size="9.8"><tspan fill="#f472b6" font-weight="700">3.</tspan> Rich per-residue embeddings</text>
  </g>
</svg>"""


def _svg_dna_context() -> str:
    return """<svg viewBox="0 0 820 205" width="100%" xmlns="http://www.w3.org/2000/svg">
  <rect width="820" height="205" rx="12" fill="#0b1120"/>
  <text x="24" y="28" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="10.5" font-weight="700" letter-spacing="1.1">GENOMIC LONG-RANGE REGULATION: QUADRATIC ATTENTION VS. SUB-QUADRATIC OPERATORS</text>
  <!-- DNA strand -->
  <line x1="36" y1="68" x2="784" y2="68" stroke="#475569" stroke-width="4" stroke-linecap="round"/>
  <rect x="64" y="53" width="108" height="30" rx="6" fill="#0ea5e9"/>
  <text x="118" y="72" text-anchor="middle" fill="#fff" font-family="Inter,sans-serif" font-size="10.5" font-weight="700">Distal Enhancer</text>
  <rect x="332" y="56" width="140" height="24" rx="5" fill="#1e293b" stroke="#64748b"/>
  <text x="402" y="72" text-anchor="middle" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9.5">50,000 – 500,000 bp</text>
  <rect x="595" y="53" width="84" height="30" rx="6" fill="#f59e0b"/>
  <text x="637" y="72" text-anchor="middle" fill="#0f172a" font-family="Inter,sans-serif" font-size="10.5" font-weight="700">Promoter</text>
  <rect x="692" y="53" width="84" height="30" rx="6" fill="#10b981"/>
  <text x="734" y="72" text-anchor="middle" fill="#fff" font-family="Inter,sans-serif" font-size="10.5" font-weight="700">Gene Exon</text>
  <path d="M118,53 C180,26 575,26 637,53" fill="none" stroke="#fb923c" stroke-width="1.8" stroke-dasharray="5,4"/>
  <!-- Bottom two comparison cards -->
  <g transform="translate(24,104)">
    <rect width="376" height="82" rx="8" fill="#1e1b2e" stroke="#ef4444" stroke-width="1.2"/>
    <text x="14" y="22" fill="#f87171" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700">STANDARD SELF-ATTENTION: O(L²) MEMORY</text>
    <text x="14" y="42" fill="#e2e8f0" font-family="Inter,sans-serif" font-size="10">Works well for 512 bp – 4 kb (DNABERT / NT) using k-mers or BPE.</text>
    <text x="14" y="60" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.5">At L = 1,000,000 bp: L² = 10¹² attention entries (infeasible without</text>
    <text x="14" y="73" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.5">aggressive pooling, losing single-nucleotide SNP resolution).</text>
  </g>
  <g transform="translate(420,104)">
    <rect width="376" height="82" rx="8" fill="#0f2426" stroke="#10b981" stroke-width="1.2"/>
    <text x="14" y="22" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700">FFT LONG CONVOLUTIONS &amp; SSMs: O(L log L) / O(L)</text>
    <text x="14" y="42" fill="#e2e8f0" font-family="Inter,sans-serif" font-size="10">HyenaDNA, Mamba/Caduceus, Evo keep 1-bp single-nucleotide tokens.</text>
    <text x="14" y="60" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.5">Global receptive field via FFT convolution y = F⁻¹(F(u) ⊙ F(h))</text>
    <text x="14" y="73" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9.5">captures 100k–1M bp enhancer–promoter loops in linear-ish memory.</text>
  </g>
</svg>"""


def _svg_data_leakage() -> str:
    return """<svg viewBox="0 0 820 205" width="100%" xmlns="http://www.w3.org/2000/svg">
  <rect width="820" height="205" rx="12" fill="#0b1120"/>
  <text x="24" y="28" fill="#f87171" font-family="JetBrains Mono,monospace" font-size="10.5" font-weight="700" letter-spacing="1.1">WHY RANDOM SPLITS FAIL IN BIOML: HOMOLOGY &amp; SCAFFOLD LEAKAGE</text>
  <!-- Left: Bad Random Split -->
  <g transform="translate(24,44)">
    <rect width="376" height="142" rx="9" fill="#231318" stroke="#ef4444" stroke-width="1.3"/>
    <text x="14" y="22" fill="#f87171" font-family="Inter,sans-serif" font-size="11.5" font-weight="700">✗ Random 80/20 Split (Illusion of High Accuracy)</text>
    <text x="14" y="42" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9.5">Cluster A (95% identical):  [Train] [Train] [Test!]</text>
    <text x="14" y="60" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9.5">Cluster B (same scaffold):  [Train] [Test!] [Train]</text>
    <text x="14" y="78" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9.5">Cluster C (same patient):   [Train] [Train] [Test!]</text>
    <rect x="14" y="94" width="348" height="36" rx="6" fill="#3b1219"/>
    <text x="22" y="110" fill="#fecaca" font-family="Inter,sans-serif" font-size="9.5">Model memorizes near-duplicates instead of biophysics.</text>
    <text x="22" y="123" fill="#fca5a5" font-family="JetBrains Mono,monospace" font-size="9">Benchmark R² = 0.94  →  Wet-Lab Prospective ρ = 0.12</text>
  </g>
  <!-- Right: Proper Grouped Split -->
  <g transform="translate(420,44)">
    <rect width="376" height="142" rx="9" fill="#0d221c" stroke="#10b981" stroke-width="1.3"/>
    <text x="14" y="22" fill="#34d399" font-family="Inter,sans-serif" font-size="11.5" font-weight="700">✓ Clustered / Scaffold / Donor Split (Real Generalization)</text>
    <text x="14" y="42" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9.5">Cluster A (&lt;30% seq id):    [Train] [Train] [Train]</text>
    <text x="14" y="60" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9.5">Cluster B (novel core):     [Val  ] [Val  ] [Val  ]</text>
    <text x="14" y="78" fill="#cbd5e1" font-family="JetBrains Mono,monospace" font-size="9.5">Cluster C (unseen family):  [Test ] [Test ] [Test ]</text>
    <rect x="14" y="94" width="348" height="36" rx="6" fill="#103329"/>
    <text x="22" y="110" fill="#a7f3d0" font-family="Inter,sans-serif" font-size="9.5">Zero homology or chemical-core overlap across splits.</text>
    <text x="22" y="123" fill="#6ee7b7" font-family="JetBrains Mono,monospace" font-size="9">Proteins: MMseqs2 · Drugs: Murcko · Cells: Held-out Donor</text>
  </g>
</svg>"""


def _svg_folding_pipeline() -> str:
    return """<svg viewBox="0 0 820 222" width="100%" xmlns="http://www.w3.org/2000/svg">
  <rect width="820" height="222" rx="12" fill="#0b1120"/>
  <text x="24" y="28" fill="#f472b6" font-family="JetBrains Mono,monospace" font-size="10.5" font-weight="700" letter-spacing="1.1">MODERN 3D PROTEIN FOLDING ARCHITECTURE (ALPHAFOLD2 / ESMFOLD PARADIGM)</text>
  <g transform="translate(22,48)">
    <rect width="150" height="122" rx="8" fill="#131c2e" stroke="#38bdf8" stroke-width="1.3"/>
    <text x="12" y="22" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="700">1. INPUT PRIORS</text>
    <text x="12" y="44" fill="#f8fafc" font-family="Inter,sans-serif" font-size="10.5" font-weight="700">MSA or Protein LM</text>
    <text x="12" y="64" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">Single repr s: [L, c_s]</text>
    <text x="12" y="82" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">Pair repr z: [L, L, c_z]</text>
    <text x="12" y="104" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9">Relative seq offset</text>
  </g>
  <path d="M176,109 L194,109" stroke="#94a3b8" stroke-width="2"/><polygon points="194,104 202,109 194,114" fill="#94a3b8"/>
  <g transform="translate(205,48)">
    <rect width="192" height="122" rx="8" fill="#131c2e" stroke="#a78bfa" stroke-width="1.3"/>
    <text x="12" y="22" fill="#a78bfa" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="700">2. FOLDING TRUNK (48×)</text>
    <text x="12" y="44" fill="#f8fafc" font-family="Inter,sans-serif" font-size="10.5" font-weight="700">Evoformer Blocks</text>
    <text x="12" y="64" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">• Pair-biased Seq Attention</text>
    <text x="12" y="81" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">• Outer Product Mean (s→z)</text>
    <text x="12" y="98" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">• Triangle Mult &amp; Attention</text>
    <text x="12" y="113" fill="#a78bfa" font-family="JetBrains Mono,monospace" font-size="8.8">Enforces 3D triangle ineq.</text>
  </g>
  <path d="M401,109 L419,109" stroke="#94a3b8" stroke-width="2"/><polygon points="419,104 427,109 419,114" fill="#94a3b8"/>
  <g transform="translate(430,48)">
    <rect width="186" height="122" rx="8" fill="#131c2e" stroke="#f472b6" stroke-width="1.3"/>
    <text x="12" y="22" fill="#f472b6" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="700">3. STRUCTURE MODULE</text>
    <text x="12" y="44" fill="#f8fafc" font-family="Inter,sans-serif" font-size="10.5" font-weight="700">SE(3) IPA (8× shared)</text>
    <text x="12" y="64" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">• Local frames T_i=(R_i, t_i)</text>
    <text x="12" y="81" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">• Invariant Point Attention</text>
    <text x="12" y="98" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">• Quaternion frame updates</text>
    <text x="12" y="113" fill="#f472b6" font-family="JetBrains Mono,monospace" font-size="8.8">7 torsion angles → Atom37</text>
  </g>
  <path d="M620,109 L638,109" stroke="#94a3b8" stroke-width="2"/><polygon points="638,104 646,109 638,114" fill="#94a3b8"/>
  <g transform="translate(649,48)">
    <rect width="149" height="122" rx="8" fill="#131c2e" stroke="#34d399" stroke-width="1.3"/>
    <text x="12" y="22" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="700">4. OUTPUT HEADS</text>
    <text x="12" y="44" fill="#f8fafc" font-family="Inter,sans-serif" font-size="10.5" font-weight="700">Coords + Confidence</text>
    <text x="12" y="64" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">• All heavy atoms [L,37,3]</text>
    <text x="12" y="81" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">• pLDDT (0–100 local)</text>
    <text x="12" y="98" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">• PAE &amp; pTM (global)</text>
    <text x="12" y="113" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="8.8">FAPE SE(3) loss</text>
  </g>
  <!-- Recycling arrow -->
  <path d="M523,170 L523,204 L301,204 L301,176" fill="none" stroke="#fb923c" stroke-width="1.6" stroke-dasharray="4,3"/>
  <polygon points="296,178 301,170 306,178" fill="#fb923c"/>
  <text x="412" y="196" text-anchor="middle" fill="#fb923c" font-family="JetBrains Mono,monospace" font-size="9" font-weight="700">RECYCLING (R = 3–4 passes: s, z, binned Cβ distogram)</text>
</svg>"""


def _svg_inverse_folding() -> str:
    return """<svg viewBox="0 0 820 198" width="100%" xmlns="http://www.w3.org/2000/svg">
  <rect width="820" height="198" rx="12" fill="#0b1120"/>
  <text x="24" y="28" fill="#fb923c" font-family="JetBrains Mono,monospace" font-size="10.5" font-weight="700" letter-spacing="1.1">FORWARD FOLDING VS. INVERSE FOLDING &amp; SELF-CONSISTENCY LOOP</text>
  <g transform="translate(24,46)">
    <rect width="228" height="132" rx="9" fill="#131c2e" stroke="#f472b6" stroke-width="1.3"/>
    <text x="14" y="22" fill="#f472b6" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="700">TARGET 3D BACKBONE (+ LIGAND)</text>
    <text x="14" y="45" fill="#f8fafc" font-family="Inter,sans-serif" font-size="10.5" font-weight="700">Geometry Without Sequence</text>
    <text x="14" y="66" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">• Backbone N, Cα, C, O coords</text>
    <text x="14" y="83" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">• k-NN graph (k=48 neighbors)</text>
    <text x="14" y="100" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">• Optional M=25 ligand/metal atoms</text>
    <text x="14" y="117" fill="#94a3b8" font-family="JetBrains Mono,monospace" font-size="9">E(3)-invariant distance RBFs</text>
  </g>
  <path d="M258,112 L286,112" stroke="#38bdf8" stroke-width="2"/><polygon points="286,107 295,112 286,117" fill="#38bdf8"/>
  <g transform="translate(298,46)">
    <rect width="224" height="132" rx="9" fill="#131c2e" stroke="#38bdf8" stroke-width="1.3"/>
    <text x="14" y="22" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="700">INVERSE FOLDING DECODER</text>
    <text x="14" y="45" fill="#f8fafc" font-family="Inter,sans-serif" font-size="10.5" font-weight="700">p(sequence | 3D backbone)</text>
    <text x="14" y="66" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">• Message-passing graph encoder</text>
    <text x="14" y="83" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">• Randomized autoregressive order</text>
    <text x="14" y="100" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">• Fixed active-site &amp; symmetry masks</text>
    <text x="14" y="117" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="9">Temperature τ ∈ [0.1, 0.3]</text>
  </g>
  <path d="M528,112 L556,112" stroke="#34d399" stroke-width="2"/><polygon points="556,107 565,112 556,117" fill="#34d399"/>
  <g transform="translate(568,46)">
    <rect width="228" height="132" rx="9" fill="#131c2e" stroke="#34d399" stroke-width="1.3"/>
    <text x="14" y="22" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="700">IN SILICO VALIDATION</text>
    <text x="14" y="45" fill="#f8fafc" font-family="Inter,sans-serif" font-size="10.5" font-weight="700">Re-Fold &amp; Score Self-Consistency</text>
    <text x="14" y="66" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">• Fold designed seqs (AF2 / ESMFold)</text>
    <text x="14" y="83" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">• Align back to target backbone</text>
    <text x="14" y="100" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="9.2">Pass: scRMSD &lt; 2.0 Å &amp; pLDDT &gt; 80</text>
    <text x="14" y="117" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9">Filter aggregation / wet-lab risks</text>
  </g>
</svg>"""


def _svg_e3_symmetry() -> str:
    return """<svg viewBox="0 0 820 198" width="100%" xmlns="http://www.w3.org/2000/svg">
  <rect width="820" height="198" rx="12" fill="#0b1120"/>
  <text x="24" y="28" fill="#a78bfa" font-family="JetBrains Mono,monospace" font-size="10.5" font-weight="700" letter-spacing="1.1">E(3) GEOMETRIC SYMMETRY IN 3D MOLECULAR MACHINE LEARNING</text>
  <!-- Invariance card -->
  <g transform="translate(24,44)">
    <rect width="376" height="136" rx="9" fill="#131c2e" stroke="#38bdf8" stroke-width="1.3"/>
    <text x="14" y="22" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700">INVARIANCE: f(Q·x + t) = f(x)</text>
    <text x="14" y="44" fill="#f8fafc" font-family="Inter,sans-serif" font-size="10.5" font-weight="700">Scalar Physical Properties Do Not Change</text>
    <text x="14" y="65" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">Rotating or translating a molecule in space leaves its</text>
    <text x="14" y="80" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">quantum energy E, binding affinity ΔG, and LogP identical.</text>
    <rect x="14" y="94" width="348" height="30" rx="5" fill="#1e293b"/>
    <text x="22" y="113" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="9.2">Built from pairwise distances ‖x_i − x_j‖ &amp; bond angles</text>
  </g>
  <!-- Equivariance card -->
  <g transform="translate(420,44)">
    <rect width="376" height="136" rx="9" fill="#131c2e" stroke="#f472b6" stroke-width="1.3"/>
    <text x="14" y="22" fill="#f472b6" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700">EQUIVARIANCE: g(Q·x + t) = Q·g(x) + t</text>
    <text x="14" y="44" fill="#f8fafc" font-family="Inter,sans-serif" font-size="10.5" font-weight="700">3D Vectors &amp; Coordinates Rotate Together</text>
    <text x="14" y="65" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">Atomic forces F_i = −∇E, dipole moments, and denoised</text>
    <text x="14" y="80" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">conformer coordinates MUST rotate identically with Q.</text>
    <rect x="14" y="94" width="348" height="30" rx="5" fill="#1e293b"/>
    <text x="22" y="113" fill="#f472b6" font-family="JetBrains Mono,monospace" font-size="9.2">EGNN updates: x_i ← x_i + Σ (x_i − x_j) · φ_x(m_ij)</text>
  </g>
</svg>"""


def _svg_single_cell() -> str:
    return """<svg viewBox="0 0 820 198" width="100%" xmlns="http://www.w3.org/2000/svg">
  <rect width="820" height="198" rx="12" fill="#0b1120"/>
  <text x="24" y="28" fill="#fbbf24" font-family="JetBrains Mono,monospace" font-size="10.5" font-weight="700" letter-spacing="1.1">SINGLE-CELL FOUNDATION MODELING: FROM SPARSE COUNTS TO CELL-STATE REPRESENTATIONS</text>
  <g transform="translate(22,46)">
    <rect width="174" height="132" rx="8" fill="#131c2e" stroke="#fbbf24" stroke-width="1.3"/>
    <text x="12" y="22" fill="#fbbf24" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="700">1. RAW UMI MATRIX</text>
    <text x="12" y="44" fill="#f8fafc" font-family="Inter,sans-serif" font-size="10.5" font-weight="700">C ∈ ℝ^(Cells × Genes)</text>
    <text x="12" y="64" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.3">• ~20,000+ genes/cell</text>
    <text x="12" y="81" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.3">• 85–95% zeros (dropout)</text>
    <text x="12" y="98" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.3">• Varying library depth</text>
    <text x="12" y="115" fill="#94a3b8" font-family="Inter,sans-serif" font-size="9">• Donor &amp; lab batch shift</text>
  </g>
  <path d="M200,112 L218,112" stroke="#94a3b8" stroke-width="2"/><polygon points="218,107 226,112 218,117" fill="#94a3b8"/>
  <g transform="translate(229,46)">
    <rect width="194" height="132" rx="8" fill="#131c2e" stroke="#38bdf8" stroke-width="1.3"/>
    <text x="12" y="22" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="700">2. TWO TOKENIZATIONS</text>
    <text x="12" y="44" fill="#f8fafc" font-family="Inter,sans-serif" font-size="10.2" font-weight="700">A) Rank-Value (Geneformer)</text>
    <text x="12" y="61" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.2">Sort genes by median-norm rank</text>
    <line x1="12" y1="74" x2="180" y2="74" stroke="#334155"/>
    <text x="12" y="92" fill="#f8fafc" font-family="Inter,sans-serif" font-size="10.2" font-weight="700">B) Value-Binned (scGPT)</text>
    <text x="12" y="109" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.2">Emb(gene_id) + Emb(expr_bin)</text>
    <text x="12" y="123" fill="#94a3b8" font-family="Inter,sans-serif" font-size="8.8">Drop zero-count genes per cell</text>
  </g>
  <path d="M427,112 L445,112" stroke="#94a3b8" stroke-width="2"/><polygon points="445,107 453,112 445,117" fill="#94a3b8"/>
  <g transform="translate(456,46)">
    <rect width="166" height="132" rx="8" fill="#131c2e" stroke="#a78bfa" stroke-width="1.3"/>
    <text x="12" y="22" fill="#a78bfa" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="700">3. GENE TRANSFORMER</text>
    <text x="12" y="44" fill="#f8fafc" font-family="Inter,sans-serif" font-size="10.5" font-weight="700">No Positional Order*</text>
    <text x="12" y="64" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.3">• Masked gene modeling</text>
    <text x="12" y="81" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.3">• Co-expression attention</text>
    <text x="12" y="98" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.3">• Cell-level pooling</text>
    <text x="12" y="116" fill="#94a3b8" font-family="Inter,sans-serif" font-size="8.8">*Rank order used in (A)</text>
  </g>
  <path d="M626,112 L644,112" stroke="#94a3b8" stroke-width="2"/><polygon points="644,107 652,112 644,117" fill="#94a3b8"/>
  <g transform="translate(655,46)">
    <rect width="143" height="132" rx="8" fill="#131c2e" stroke="#34d399" stroke-width="1.3"/>
    <text x="12" y="22" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="700">4. CELL TASKS</text>
    <text x="12" y="46" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">• Cell-type annotation</text>
    <text x="12" y="66" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">• Batch integration</text>
    <text x="12" y="86" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">• In silico knockouts</text>
    <text x="12" y="106" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.5">• Perturb-seq Δx</text>
  </g>
</svg>"""


def _svg_dbtl_loop() -> str:
    return """<svg viewBox="0 0 820 205" width="100%" xmlns="http://www.w3.org/2000/svg">
  <rect width="820" height="205" rx="12" fill="#0b1120"/>
  <text x="24" y="28" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="10.5" font-weight="700" letter-spacing="1.1">CLOSED-LOOP WET-LAB ACTIVE LEARNING: DESIGN → BUILD → TEST → LEARN (DBTL)</text>
  <g transform="translate(24,46)">
    <rect width="176" height="114" rx="9" fill="#131c2e" stroke="#38bdf8" stroke-width="1.4"/>
    <text x="12" y="22" fill="#38bdf8" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700">1. DESIGN (IN SILICO)</text>
    <text x="12" y="44" fill="#f8fafc" font-family="Inter,sans-serif" font-size="10.5" font-weight="700">Generate &amp; Rank</text>
    <text x="12" y="64" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.3">• Propose 10k–100k variants</text>
    <text x="12" y="80" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.3">• UCB/EI + Pareto + diversity</text>
    <text x="12" y="96" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.3">• Select 96–384 batch</text>
  </g>
  <path d="M204,103 L222,103" stroke="#94a3b8" stroke-width="2"/><polygon points="222,98 230,103 222,108" fill="#94a3b8"/>
  <g transform="translate(233,46)">
    <rect width="176" height="114" rx="9" fill="#131c2e" stroke="#a78bfa" stroke-width="1.4"/>
    <text x="12" y="22" fill="#a78bfa" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700">2. BUILD (SYNTHESIS)</text>
    <text x="12" y="44" fill="#f8fafc" font-family="Inter,sans-serif" font-size="10.5" font-weight="700">DNA or Chemistry</text>
    <text x="12" y="64" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.3">• Codon-optimize &amp; order DNA</text>
    <text x="12" y="80" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.3">• Or synthesize small molecules</text>
    <text x="12" y="96" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.3">• Express &amp; purify (1–3 wks)</text>
  </g>
  <path d="M413,103 L431,103" stroke="#94a3b8" stroke-width="2"/><polygon points="431,98 439,103 431,108" fill="#94a3b8"/>
  <g transform="translate(442,46)">
    <rect width="176" height="114" rx="9" fill="#131c2e" stroke="#fbbf24" stroke-width="1.4"/>
    <text x="12" y="22" fill="#fbbf24" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700">3. TEST (WET LAB)</text>
    <text x="12" y="44" fill="#f8fafc" font-family="Inter,sans-serif" font-size="10.5" font-weight="700">Measure Assays</text>
    <text x="12" y="64" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.3">• Activity, KD, Tm, expression</text>
    <text x="12" y="80" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.3">• Control replicates &amp; QC</text>
    <text x="12" y="96" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.3">• Log-transform physical units</text>
  </g>
  <path d="M622,103 L640,103" stroke="#94a3b8" stroke-width="2"/><polygon points="640,98 648,103 640,108" fill="#94a3b8"/>
  <g transform="translate(651,46)">
    <rect width="145" height="114" rx="9" fill="#131c2e" stroke="#34d399" stroke-width="1.4"/>
    <text x="12" y="22" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700">4. LEARN (ML)</text>
    <text x="12" y="44" fill="#f8fafc" font-family="Inter,sans-serif" font-size="10.5" font-weight="700">Update Surrogates</text>
    <text x="12" y="64" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.3">• Fine-tune / LoRA</text>
    <text x="12" y="80" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.3">• Calibrate μ(x), σ(x)</text>
    <text x="12" y="96" fill="#cbd5e1" font-family="Inter,sans-serif" font-size="9.3">• Audit prospective ρ</text>
  </g>
  <!-- Return cycle arrow -->
  <path d="M723,160 L723,186 L112,186 L112,167" fill="none" stroke="#34d399" stroke-width="1.8" stroke-dasharray="5,4"/>
  <polygon points="107,169 112,160 117,169" fill="#34d399"/>
  <text x="418" y="181" text-anchor="middle" fill="#34d399" font-family="JetBrains Mono,monospace" font-size="9.2" font-weight="700">ITERATE ROUNDS 1 → 2 → 3 → 4 UNTIL ALL MULTI-OBJECTIVE TARGET THRESHOLDS ARE MET</text>
</svg>"""


# ---------------------------------------------------------------------------
# 50 Pages Builder (Pages 1–48: 100% General BioML; Pages 49–50: Ecosystem Appendix)
# ---------------------------------------------------------------------------


def build_pages() -> list[str]:
    pages: list[str] = []

    # ======================================================================
    # PAGE 1: COVER PAGE
    # ======================================================================
    pages.append(
        """
<section class="page cover-page">
  <div class="cover-top">
    <span class="cover-pill">FREE 50-PAGE EDITION &middot; GENERAL BIOML FIELD GUIDE</span>
    <span class="cover-ver">2026 OPEN TECHNICAL HANDBOOK</span>
  </div>
  <div class="cover-main">
    <div class="cover-kicker">FROM FIRST BIOLOGICAL TENSORS TO WET-LAB DISCOVERY</div>
    <h1 class="cover-title">BioML for Machine Learning Engineers</h1>
    <p class="cover-sub">
      A framework-agnostic engineering field guide to computational biology: translating DNA, proteins, 3D atomic geometry, small molecules, single-cell omics, leak-proof evaluation, low-data adaptation, and closed-loop wet-lab campaigns into crisp ML mental models.
    </p>
    <div class="cover-stats">
      <div><strong>11</strong><span>Core Chapters</span></div>
      <div><strong>5</strong><span>Bio Modalities</span></div>
      <div><strong>50</strong><span>Focused Pages</span></div>
      <div><strong>0</strong><span>Framework Lock-In</span></div>
    </div>
    <div class="cover-topics">
      <span>Molecular Biology</span>
      <span>Protein LMs</span>
      <span>Long-Context Genomics</span>
      <span>SE(3) 3D Folding</span>
      <span>Inverse Folding</span>
      <span>Equivariant GNNs</span>
      <span>Single-Cell Omics</span>
      <span>Wet-Lab DBTL</span>
    </div>
  </div>
  <div class="cover-foot">
    <div>
      <strong>General Framework-Agnostic Reference</strong><br/>
      Written for ML engineers, AI researchers, and computational scientists
    </div>
    <div style="text-align:right">
      <strong>Open Educational Release</strong><br/>
      Published via the Keras-Bio Open Documentation Initiative
    </div>
  </div>
</section>
"""
    )

    # ======================================================================
    # PAGE 2: PREFACE & ORIENTATION
    # ======================================================================
    pages.append(
        _page(
            2,
            "Preface & Orientation",
            f"""
<h2>Why This Field Guide Exists</h2>
<p>If you already build neural networks—transformers, graph neural networks, diffusion models, embeddings, and evaluation harnesses—you already hold 80% of the skills needed to do high-impact work in computational biology. What trips up most machine learning engineers entering biotech is rarely deep learning math. It is the <strong>domain translation gap</strong>: unfamiliar biological jargon, quirky scientific file formats, physical symmetry constraints (<em>E</em>(3) / <em>SE</em>(3)), noisy wet-lab labels, and subtle biological data-leakage traps that make random train/test splits look deceptively great on paper while failing completely in the lab.</p>
<p>This 50-page guide bridges that gap cleanly and neutrally. It is <strong>not</strong> a 900-page biochemistry textbook and <strong>not</strong> a manual for any single software package. Every concept is presented from first principles—mapping biological reality directly onto tensor shapes, mathematical symmetries, algorithmic tradeoffs, and real wet-lab constraints.</p>
{_svg_wrap(_svg_central_dogma(), "Figure 0.1 — The five primary modalities of modern BioML, their discrete or geometric representations, and characteristic tensor shapes.")}
<div class="two-col">
  <div class="mini-card">
    <h3>Who Should Read This</h3>
    <ul>
      <li><strong>ML &amp; AI Engineers</strong> moving into biotech, pharma, therapeutics, or synthetic biology who want rapid, rigorous domain fluency.</li>
      <li><strong>Research Scientists</strong> working across modalities who need a unified mental map from sequences to 3D geometry and cells.</li>
      <li><strong>Computational Biologists</strong> connecting classic bioinformatics pipelines to modern foundation models and active learning.</li>
    </ul>
  </div>
  <div class="mini-card">
    <h3>How This Handbook Is Structured</h3>
    <ul>
      <li><strong>Part I (Ch. 1–2):</strong> Core biology as data, wet-lab assays, and standard scientific file formats.</li>
      <li><strong>Part II (Ch. 3–5):</strong> Protein LMs, long-context genomics, and leak-proof biological evaluation.</li>
      <li><strong>Part III (Ch. 6–8):</strong> 3D folding, <em>SE</em>(3) geometry, inverse folding, and small-molecule GNNs.</li>
      <li><strong>Part IV (Ch. 9–11 + Appendix):</strong> Single-cell omics, low-N adaptation, closed-loop DBTL, and open-source tools.</li>
    </ul>
  </div>
</div>
""",
        )
    )

    # ======================================================================
    # PAGE 3: TABLE OF CONTENTS
    # ======================================================================
    pages.append(
        _page(
            3,
            "Table of Contents",
            """
<h2>Table of Contents</h2>
<div class="toc-grid">
  <div class="toc-part">FRONT MATTER</div>
  <div class="toc-row"><span>Preface &amp; How Biology Maps to ML</span><span>p. 2</span></div>
  <div class="toc-row"><span>Master Reference: Modalities, Tensors &amp; Symmetries</span><span>p. 4</span></div>

  <div class="toc-part">PART I &middot; BIOLOGY AS DATA &amp; SCIENTIFIC FORMATS</div>
  <div class="toc-row"><span><strong>Ch. 1</strong> &nbsp; The Central Dogma, Amino Acids, Codons &amp; Wet-Lab Assays</span><span>p. 5–8</span></div>
  <div class="toc-row"><span><strong>Ch. 2</strong> &nbsp; Biological File Formats (FASTA, PDB/mmCIF, SMILES/SDF, scRNA)</span><span>p. 9–12</span></div>

  <div class="toc-part">PART II &middot; SEQUENCE MODELS, GENOMICS &amp; EVALUATION</div>
  <div class="toc-row"><span><strong>Ch. 3</strong> &nbsp; Protein Language Models (Masked, Encoder–Decoder, Causal)</span><span>p. 13–17</span></div>
  <div class="toc-row"><span><strong>Ch. 4</strong> &nbsp; Genomic Foundation Models &amp; Long-Context DNA Architectures</span><span>p. 18–21</span></div>
  <div class="toc-row"><span><strong>Ch. 5</strong> &nbsp; Leak-Proof Biological Evaluation, Metrics &amp; The 7 Pitfalls</span><span>p. 22–24</span></div>

  <div class="toc-part">PART III &middot; 3D GEOMETRY, PROTEIN DESIGN &amp; SMALL MOLECULES</div>
  <div class="toc-row"><span><strong>Ch. 6</strong> &nbsp; 3D Structure Prediction, Evoformer &amp; <em>SE</em>(3) Invariant Point Attention</span><span>p. 25–29</span></div>
  <div class="toc-row"><span><strong>Ch. 7</strong> &nbsp; Inverse Folding, Ligand-Aware Pockets &amp; <em>SE</em>(3) Backbone Diffusion</span><span>p. 30–34</span></div>
  <div class="toc-row"><span><strong>Ch. 8</strong> &nbsp; Small-Molecule ML, <em>E</em>(3)-Equivariant GNNs &amp; Medicinal Chemistry</span><span>p. 35–38</span></div>

  <div class="toc-part">PART IV &middot; SINGLE-CELL OMICS, LOW-DATA ADAPTATION &amp; WET-LAB DBTL</div>
  <div class="toc-row"><span><strong>Ch. 9</strong> &nbsp; Single-Cell RNA-seq Foundation Models &amp; Perturbation Biology</span><span>p. 39–42</span></div>
  <div class="toc-row"><span><strong>Ch. 10</strong> &nbsp; Low-N Adaptation, LoRA Fine-Tuning &amp; Calibrated Uncertainty</span><span>p. 43–45</span></div>
  <div class="toc-row"><span><strong>Ch. 11</strong> &nbsp; Closed-Loop Design–Build–Test–Learn (DBTL) Active Learning</span><span>p. 46–48</span></div>

  <div class="toc-part">APPENDIX &middot; OPEN-SOURCE BIOML ECOSYSTEM</div>
  <div class="toc-row"><span><strong>App. A</strong> &nbsp; Public Datasets, Core Libraries &amp; Multi-Backend Workflows</span><span>p. 49–50</span></div>
</div>
""",
        )
    )

    # ======================================================================
    # PAGE 4: MASTER TENSOR & SYMMETRY CHEAT SHEET
    # ======================================================================
    pages.append(
        _page(
            4,
            "Master Reference: Modalities, Tensors & Symmetries",
            f"""
<h2>Master Tensor &amp; Symmetry Reference for BioML</h2>
<p>Keep this reference handy whenever you read a computational biology paper. Every biological data object reduces to a well-defined tensor shape, symmetry group, and benchmark family:</p>
<table class="data-tbl">
  <thead>
    <tr><th>Modality</th><th>Typical Tensor Shape</th><th>Required Symmetry</th><th>Canonical Benchmarks</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Protein Sequence</strong></td><td><code>[B, L]</code> int tokens (vocab ~20–33)</td><td>Sequence order; length generalization</td><td>ProteinGym (DMS), FLIP, TAPE</td></tr>
    <tr><td><strong>Multiple Seq Align (MSA)</strong></td><td><code>[B, N_msa, L]</code> aligned homologs</td><td>Row-permutation invariant across species</td><td>CASP, CAMEO, EVE</td></tr>
    <tr><td><strong>DNA / Genome</strong></td><td><code>[B, L]</code> (1k – 1M+ bp)</td><td>Reverse-complement equivariance/invariance</td><td>Genomic Benchmarks, BEND, ClinVar</td></tr>
    <tr><td><strong>Protein 3D Backbone</strong></td><td><code>[B, L, 4, 3]</code> (N, Cα, C, O)</td><td><em>SE</em>(3) rigid rotation + translation (chiral!)</td><td>CASP14/15, CATH 4.2, PDBbind</td></tr>
    <tr><td><strong>All-Atom Protein</strong></td><td><code>[B, L, 14, 3]</code> or <code>[B, L, 37, 3]</code></td><td><em>SE</em>(3) (reflection flips L- to D-amino acids)</td><td>Atom-level RMSD, MolProbity</td></tr>
    <tr><td><strong>2D Small Molecule</strong></td><td>Nodes <code>[N, d_v]</code>, Edges <code>[N, N, d_e]</code></td><td>Graph node-permutation invariance</td><td>MoleculeNet, TDC, Polaris</td></tr>
    <tr><td><strong>3D Small Molecule</strong></td><td><code>z:[N]</code>, <code>R:[N, 3]</code></td><td><em>E</em>(3) or <em>SE</em>(3) (chiral stereoisomers)</td><td>QM9, GEOM-Drugs, PoseBusters</td></tr>
    <tr><td><strong>Single-Cell Omics</strong></td><td>Sparse <code>[N_cells, G]</code> (~20k–60k genes)</td><td>Gene-set permutation invariance</td><td>scIB, Perturb-seq (Norman/Replogle)</td></tr>
  </tbody>
</table>
<h2>Five Core Differences Between BioML and General NLP / Vision</h2>
<ol>
  <li><strong>Physical symmetry is non-negotiable:</strong> Rotating a protein in 3D space does not change its stability; reversing and complementing a DNA strand reads the same double helix.</li>
  <li><strong>Data is deeply non-i.i.d.:</strong> Evolutionary descent and chemical series create tight clusters. Random splits leak homologs and analogs into your test set.</li>
  <li><strong>Labels are expensive and heteroscedastic:</strong> Wet-lab assays cost &#36;5–&#36;500+ per data point, have 10–30% measurement noise, and vary across assay protocols.</li>
  <li><strong>Extrapolation beats interpolation:</strong> You rarely care about predicting the average variant—you want the top 1% breakthrough mutant outside the training distribution.</li>
  <li><strong>Multi-objective constraints rule reality:</strong> A drug that binds tightly but is toxic, insoluble, or unsynthesizable is useless. Real campaigns optimize 4–8 properties at once.</li>
</ol>
{_callout("note", "Notation Used Throughout This Book", "<code>B</code> = batch size, <code>L</code> = sequence length (residues or base pairs), <code>N</code> = atom count, <code>d</code> = embedding dimension, <code>R ∈ SO(3)</code> = 3×3 rotation matrix with det(<em>R</em>) = +1, <code>t ∈ ℝ³</code> = translation vector, <code>Q ∈ O(3)</code> = orthogonal transform (rotations + reflections).")}
""",
        )
    )

    # ======================================================================
    # CHAPTER 1: PAGES 5–8 (CENTRAL DOGMA, AMINO ACIDS, CODONS, WET-LAB)
    # ======================================================================
    pages.append(
        _page(
            5,
            "Ch. 1 · The Central Dogma for ML Engineers",
            f"""
{_ch_banner(1, "PART I · BIOLOGY AS DATA", "The Central Dogma & Wet-Lab Reality", "How genetic information flows from 1D DNA strings to 3D molecular machines, and what physical measurements actually serve as ML training labels.")}
<h2>1.1 Information Flow in Living Systems</h2>
<p>At the molecular level, biology is a hierarchical compiler that turns discrete 1D digital storage into self-assembling 3D nanomachines operating inside cells:</p>
<div class="formula-box">DNA (4-letter genome, up to 3×10⁹ bp) &nbsp;→&nbsp; Transcription (mRNA) &nbsp;→&nbsp; Translation (3 nt = 1 codon) &nbsp;→&nbsp; Protein (20-letter chain) &nbsp;→&nbsp; 3D Fold &amp; Function</div>
<ul>
  <li><strong>DNA (Deoxyribonucleic Acid):</strong> A double-stranded polymer built from four nucleotides—<strong>A</strong>denine, <strong>C</strong>ytosine, <strong>G</strong>uanine, and <strong>T</strong>hymine. Base pairing is complementary (<code>A↔T</code>, <code>C↔G</code>) and antiparallel (one strand runs <code>5'→3'</code>, its partner runs <code>3'→5'</code>). Only ~1.5% of the human genome directly encodes proteins; the remaining ~98.5% regulates <em>when, where, and how strongly</em> genes turn on.</li>
  <li><strong>RNA (Transcription &amp; Splicing):</strong> RNA polymerase copies a gene into messenger RNA (replacing <code>T</code> with Uracil <code>U</code>). In eukaryotes, non-coding <strong>introns</strong> are spliced out and coding <strong>exons</strong> are stitched together—alternative splicing lets one gene produce multiple protein isoforms.</li>
  <li><strong>Proteins (Translation &amp; Folding):</strong> Ribosomes read mRNA in non-overlapping triplets (<strong>codons</strong>) to assemble a linear chain of amino acids (N-terminus → C-terminus). Within milliseconds, hydrophobic packing, hydrogen bonds, electrostatics, and disulfide bridges fold that 1D chain into a specific 3D structure.</li>
</ul>
<h2>1.2 Structure Determines Function — Almost Always</h2>
<p>Enzymes catalyze reactions because three or four catalytic residues sit within 0.3 Å of the substrate transition state. Antibodies neutralize viruses because six flexible hypervariable loops (<strong>CDRs</strong>) complement the 3D surface of an antigen. Yet ~30% of eukaryotic proteins also contain <strong>intrinsically disordered regions (IDRs)</strong> that function as dynamic conformational ensembles rather than a single static crystal structure—a crucial nuance when evaluating static 3D structure predictors.</p>
{_callout("tip", "Mental Model for ML Engineers", "Think of <strong>DNA</strong> as source code with complex preprocessor directives (enhancers, promoters, splice sites), <strong>protein sequence</strong> as compiled bytecode, <strong>3D folding</strong> as physical runtime execution in ℝ³, and <strong>single-cell expression</strong> as live system telemetry across thousands of concurrent processes.")}
""",
        )
    )

    pages.append(
        _page(
            6,
            "Ch. 1 · The 20 Canonical Amino Acids",
            """
<h2>1.3 The 20 Amino Acids: Physicochemical Cheat Sheet</h2>
<p>Unlike English tokens where word meanings are arbitrary conventions, the 20 canonical amino acid tokens are <strong>physical chemical building blocks</strong>. Every amino acid shares an identical backbone (<code>N–Cα–C(=O)</code>) and differs only in its side chain (<strong>R-group</strong>), which determines polarity, charge, size, and structural flexibility:</p>
<table class="data-tbl compact-tbl">
  <thead>
    <tr><th>Group</th><th>1-Letter</th><th>3-Letter</th><th>Name</th><th>Key Structural / Functional Role</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Hydrophobic (Core)</strong></td><td><code>A, V, I, L, M</code></td><td>ALA, VAL, ILE, LEU, MET</td><td>Ala, Val, Ile, Leu, Met</td><td>Pack tightly inside water-excluding hydrophobic cores; Met starts translation</td></tr>
    <tr><td><strong>Aromatic</strong></td><td><code>F, W, Y</code></td><td>PHE, TRP, TYR</td><td>Phe, Trp, Tyr</td><td>Large rings; π-stacking, UV absorbance (Trp), binding-interface anchors (Tyr)</td></tr>
    <tr><td><strong>Positive (Basic)</strong></td><td><code>K, R, H</code></td><td>LYS, ARG, HIS</td><td>Lys, Arg, His</td><td>Salt bridges, DNA/RNA binding; His pK<sub>a</sub> ≈ 6.0 acts as catalytic proton shuttle</td></tr>
    <tr><td><strong>Negative (Acidic)</strong></td><td><code>D, E</code></td><td>ASP, GLU</td><td>Asp, Glu</td><td>Metal-ion coordination (Mg²⁺, Zn²⁺, Ca²⁺), enzyme active sites, surface solubility</td></tr>
    <tr><td><strong>Polar Uncharged</strong></td><td><code>S, T, N, Q</code></td><td>SER, THR, ASN, GLN</td><td>Ser, Thr, Asn, Gln</td><td>Hydrogen bonding; Ser/Thr phosphorylation sites; Asn N-linked glycosylation</td></tr>
    <tr><td><strong>Special</strong></td><td><code>C</code></td><td>CYS</td><td>Cysteine</td><td>Forms covalent disulfide bonds (<code>S–S</code>); free unpaired Cys causes aggregation</td></tr>
    <tr><td><strong>Special</strong></td><td><code>G</code></td><td>GLY</td><td>Glycine</td><td>Side chain is a single H atom; extreme backbone flexibility in tight turns</td></tr>
    <tr><td><strong>Special</strong></td><td><code>P</code></td><td>PRO</td><td>Proline</td><td>Rigid cyclic backbone; breaks α-helices and enforces structural kinks</td></tr>
  </tbody>
</table>
<h2>1.4 Four Levels of Protein Architecture</h2>
<ul>
  <li><strong>Primary structure:</strong> The 1D amino acid string from N-terminus to C-terminus (e.g., <code>MKTVRQERLK...</code>).</li>
  <li><strong>Secondary structure:</strong> Local repeating H-bond motifs—<strong>α-helices</strong> (3.6 residues/turn), <strong>β-sheets</strong> (parallel/antiparallel strands), and flexible <strong>loops/turns</strong>.</li>
  <li><strong>Tertiary structure:</strong> Complete 3D fold of a single polypeptide chain, driven primarily by burying hydrophobic residues away from water.</li>
  <li><strong>Quaternary structure:</strong> Multi-chain complexes—homodimers (identical chains), antibody heavy+light chains, or receptor–ligand assemblies.</li>
</ul>
<div class="two-col">
  <div class="mini-card">
    <h3>Why Chirality Matters (L vs. D)</h3>
    <p>Every non-glycine natural amino acid is left-handed (<strong>L-chiral</strong>). A mirror reflection turns a valid protein into an unphysical D-protein. That is why protein structure models use <strong><em>SE</em>(3)</strong> (rotations + translations, det <em>R</em> = +1) rather than reflection-allowing <em>E</em>(3).</p>
  </div>
  <div class="mini-card">
    <h3>Non-Standard Tokens in Real Data</h3>
    <p>Real databases also contain <code>X</code> (unknown residue), <code>B</code> (Asp or Asn), <code>Z</code> (Glu or Gln), <code>U</code> (Selenocysteine), and <code>O</code> (Pyrrolysine). Always check how your tokenizer maps rare letters before computing likelihoods.</p>
  </div>
</div>
""",
        )
    )

    pages.append(
        _page(
            7,
            "Ch. 1 · Codons, DNA & Reverse Translation",
            f"""
<h2>1.5 The Genetic Code, Codon Degeneracy &amp; Synthesis Constraints</h2>
<p>Because there are 4³ = 64 possible DNA triplets (<strong>codons</strong>) encoding only 20 amino acids plus 3 stop signals (<code>TAA</code>, <code>TAG</code>, <code>TGA</code>), the genetic code is <strong>degenerate</strong> (many-to-one). Leucine, Serine, and Arginine each have 6 synonymous codons, while Methionine (<code>ATG</code>, also the start codon) and Tryptophan (<code>TGG</code>) have only 1.</p>
{_code('''
# Minimal pure-Python reverse-complement and 3-frame translation check
COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")

def reverse_complement(dna: str) -> str:
    """Every double-stranded DNA region has two valid 5'->3' readings."""
    return dna.translate(COMPLEMENT)[::-1]

CODON_TABLE = {
    "ATG": "M", "TTT": "F", "TTC": "F", "GCT": "A", "GCC": "A",
    "AAA": "K", "AAG": "K", "TGG": "W", "TAA": "*", "TAG": "*", "TGA": "*",
}

def gc_content(dna: str) -> float:
    s = dna.upper()
    return (s.count("G") + s.count("C")) / max(len(s), 1)
''', "PYTHON")}
<h2>1.6 Reading Frames, Frameshifts &amp; Reverse-Complement Symmetry</h2>
<ul>
  <li><strong>Six reading frames:</strong> An unannotated stretch of DNA can be read in 3 offsets (+0, +1, +2) on the forward strand and 3 offsets on the reverse-complement strand. Inserting or deleting 1 or 2 nucleotides causes a <strong>frameshift mutation</strong> that scrambles every downstream amino acid, whereas a 3-nt indel adds or removes exactly one residue.</li>
  <li><strong>Reverse-complement invariance:</strong> Many regulatory tasks (e.g., whether a transcription factor binds a 200-bp DNA window) are physically identical on the forward strand and its reverse complement. Averaging model predictions over <code>x</code> and <code>revcomp(x)</code>—or baking equivariance into the architecture—consistently boosts accuracy.</li>
</ul>
<h2>1.7 Practical DNA Synthesis Constraints (Before Ordering Variants)</h2>
<p>When ML engineers design proteins or promoters and hand them to a wet lab, the DNA must be chemically synthesized and expressed in a host organism (e.g., <em>E. coli</em>, yeast, or mammalian CHO cells). Variants routinely fail synthesis or expression if you ignore:</p>
<ul>
  <li><strong>Codon usage bias:</strong> Rare host codons stall ribosomes and crash protein yield by 10× even when the amino acid sequence is identical.</li>
  <li><strong>GC extremes:</strong> Global or local sliding-window GC content below ~30% or above ~65% triggers synthesis vendor rejection due to stable DNA hairpins.</li>
  <li><strong>Homopolymer runs &amp; repeats:</strong> Stretches like <code>AAAAAAAA</code> or long direct repeats cause polymerase slippage and cloning failures.</li>
  <li><strong>Accidental restriction sites:</strong> Forbidden 6-bp enzyme cut sites (e.g., <code>GAATTC</code> for EcoRI) inside the gene break standard Golden Gate / Gibson assembly.</li>
</ul>
""",
        )
    )

    pages.append(
        _page(
            8,
            "Ch. 1 · Wet-Lab Assays, Thermodynamics & Epistasis",
            f"""
<h2>1.8 Wet-Lab Labels: Expensive, Noisy, and Non-Linear</h2>
<p>In web-scale NLP or vision, labels are abundant and cheap. In BioML, every supervised training point comes from a physical experiment—synthesizing DNA or compounds, running cellular or biochemical assays, and recording instruments—costing <strong>&#36;5 to &#36;500+ per data point</strong> and taking days to weeks.</p>
<table class="data-tbl compact-tbl">
  <thead>
    <tr><th>Domain</th><th>Common Experimental Target</th><th>Desired Direction</th><th>Proper ML Transform</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Enzymes</strong></td><td><em>k</em><sub>cat</sub>/<em>K<sub>m</sub></em> (catalytic efficiency), <em>T<sub>m</sub></em> (°C)</td><td>Maximize both</td><td><code>log10(kcat/Km)</code>; linear °C for <em>T<sub>m</sub></em></td></tr>
    <tr><td><strong>Antibodies</strong></td><td><em>K<sub>D</sub></em> (dissociation constant, nM), titer (mg/L)</td><td>Minimize <em>K<sub>D</sub></em>, max titer</td><td>p<em>K<sub>D</sub></em> = −log<sub>10</sub>(<em>K<sub>D</sub></em> in M)</td></tr>
    <tr><td><strong>Small Molecules</strong></td><td>IC<sub>50</sub> / EC<sub>50</sub> (nM), LogP, clearance, hERG</td><td>Task-dependent</td><td>pIC<sub>50</sub> = −log<sub>10</sub>(IC<sub>50</sub> in M)</td></tr>
    <tr><td><strong>Genomics</strong></td><td>Reporter fluorescence, ChIP-seq / ATAC-seq signal</td><td>Match cell-type profile</td><td><code>log1p</code> or Poisson/negative-binomial loss</td></tr>
    <tr><td><strong>Single-Cell</strong></td><td>Perturb-seq transcriptional shift Δ<strong>x</strong></td><td>Match perturbation state</td><td>Log-normalized expression shift</td></tr>
  </tbody>
</table>
<div class="formula-box">Thermodynamic Foundation: &nbsp; Δ<em>G</em> = <em>RT</em> ln <em>K<sub>D</sub></em> &nbsp;&nbsp;⇒&nbsp;&nbsp; 10× tighter binding ≈ −1.36 kcal/mol at 25°C</div>
{_callout("warn", "Critical Rule: Always Train Binding &amp; Potency Models in Log Space", "Training MSE directly on raw nanomolar <em>K<sub>D</sub></em> or IC<sub>50</sub> values is a classic rookie mistake. A 10,000 nM weak binder dominates gradients 1,000× more than the difference between a 10 nM hit and a 1 nM clinical lead—yet physically, free energy Δ<em>G</em> is strictly linear in log <em>K<sub>D</sub></em>.")}
<h2>1.9 Epistasis: Why Single-Mutation Effects Don't Simply Add</h2>
<p>Suppose mutation <code>A</code> improves enzyme activity by +0.8 and mutation <code>B</code> improves it by +0.6. Does the double mutant <code>A+B</code> score +1.4? Often <strong>no</strong>—it may score +2.1 (positive/synergistic epistasis) or completely unfold to 0.0 (negative/sign epistasis) because two bulky side chains clash sterically in 3D space.</p>
<ul>
  <li><strong>Additive models</strong> (linear regression on one-hot mutations) capture first-order site effects well for 1–2 mutations from wild type, but break down rapidly at 4+ simultaneous mutations.</li>
  <li><strong>Nonlinear sequence &amp; structure models</strong> (pretrained protein LMs, 3D GNNs, and epistatic surrogates) capture higher-order residue–residue interactions—making them essential for multi-mutant combinatorial design.</li>
  <li><strong>Assay censoring &amp; dynamic range:</strong> Wet-lab assays saturate at floor/ceiling limits (e.g., "<em>K<sub>D</sub></em> &gt; 10 μM" or "below limit of detection"). Treat censored values carefully (Tobit / censored loss or ranking loss) rather than blindly imputing zeros.</li>
</ul>
""",
        )
    )

    # ======================================================================
    # CHAPTER 2: PAGES 9–12 (BIOLOGICAL FILE FORMATS & PREPROCESSING)
    # ======================================================================
    pages.append(
        _page(
            9,
            "Ch. 2 · Sequence Formats & Evolutionary Databases",
            f"""
{_ch_banner(2, "PART I · BIOLOGY AS DATA", "Biological File Formats & Data Preprocessing", "How real biological datasets are stored on disk, how to parse them cleanly without silent corruption, and where the major open databases live.")}
<h2>2.1 Sequence Formats: FASTA, FASTQ &amp; Multiple Sequence Alignments</h2>
<ul>
  <li><strong>FASTA (<code>.fasta</code>, <code>.fa</code>, <code>.fna</code>, <code>.faa</code>):</strong> The universal plain-text format for DNA and protein sequences. Every record starts with a <code>&gt;header</code> metadata line followed by one or more wrapped sequence lines.</li>
  <li><strong>FASTQ (<code>.fastq</code>):</strong> Raw sequencing-machine reads. Each record has 4 lines: header (<code>@id</code>), nucleotide string, separator (<code>+</code>), and ASCII-encoded Phred per-base quality scores (Q30 = 99.9% base-call accuracy).</li>
  <li><strong>MSA (<code>.a3m</code>, <code>.sto</code>):</strong> A 2D matrix of homologous sequences from different species aligned column-by-column. Uppercase letters align to query positions, <code>-</code> denotes deletions, and lowercase letters in <code>.a3m</code> represent insertions relative to the query.</li>
</ul>
{_code('''
# Minimal streaming FASTA parser (handles multi-line wrapped records cleanly)
def parse_fasta(text: str) -> list[tuple[str, str]]:
    records, header, chunks = [], None, []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(chunks)))
            header, chunks = line[1:], []
        else:
            chunks.append(line)
    if header is not None:
        records.append((header, "".join(chunks)))
    return records
''', "PYTHON")}
<h2>2.2 Understanding Sequence Redundancy (UniRef100 vs. UniRef90 vs. UniRef50)</h2>
<p>Raw biological sequence repositories are wildly imbalanced: human hemoglobin or SARS-CoV-2 spike protein can appear millions of times with tiny single-letter variations, while rare extremophile enzymes appear once. Training naively on raw sequences wastes compute memorizing over-sequenced organisms.</p>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Database</th><th>Size (Approx.)</th><th>Clustering Rule</th><th>Primary Use in BioML</th></tr></thead>
  <tbody>
    <tr><td><strong>UniRef100</strong></td><td>~400M seqs</td><td>100% identical merged</td><td>Exhaustive MSA search &amp; deduping</td></tr>
    <tr><td><strong>UniRef90</strong></td><td>~190M clusters</td><td>≥90% identity grouped</td><td>Sampling diverse cluster members during PLM training</td></tr>
    <tr><td><strong>UniRef50</strong></td><td>~65M clusters</td><td>≥50% identity grouped</td><td>Balanced pretraining &amp; homology-safe train/test splits</td></tr>
    <tr><td><strong>BFD / MGnify</strong></td><td>~2.5B+ seqs</td><td>Metagenomic environmental</td><td>Deep MSAs for folding &amp; scaling billion-param LMs</td></tr>
  </tbody>
</table>
""",
        )
    )

    pages.append(
        _page(
            10,
            "Ch. 2 · 3D Structure Formats: PDB, mmCIF & Atom Tensors",
            f"""
<h2>2.3 3D Structures: Legacy PDB vs. Modern mmCIF</h2>
<p>Experimental 3D structures (from X-ray crystallography, Cryo-EM, and NMR) are archived in the <strong>Protein Data Bank (RCSB PDB, ~225,000+ structures)</strong> in two formats:</p>
<ul>
  <li><strong>Legacy <code>.pdb</code>:</strong> Fixed-column 80-character format from the 1970s. Breaks on large complexes (&gt;99,999 atoms or &gt;62 chains) and has rigid column widths.</li>
  <li><strong>Modern <code>.cif</code> (mmCIF):</strong> Schema-driven key-value / table format (<code>_atom_site.*</code>) that handles massive ribosome/viral complexes, multi-character chain IDs, exact chemical component metadata, and ligand connectivity. <strong>Default to mmCIF for new pipelines.</strong></li>
</ul>
<h2>2.4 Translating Atomic Files into Fixed ML Tensors</h2>
<p>Different amino acids have between 4 heavy atoms (Glycine) and 14 heavy atoms (Tryptophan). To batch proteins cleanly on GPUs/TPUs without ragged arrays, structural ML uses two standardized padded tensor conventions (plus binary existence masks):</p>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Representation</th><th>Shape</th><th>Contents &amp; Tradeoff</th></tr></thead>
  <tbody>
    <tr><td><strong>Backbone-4</strong></td><td><code>[L, 4, 3]</code></td><td><code>[N, Cα, C, O]</code> — minimal rigid backbone used by inverse-folding &amp; diffusion models</td></tr>
    <tr><td><strong>Atom14</strong></td><td><code>[L, 14, 3]</code></td><td>Compact per-residue indexing (0..13 ordered per AA type); fast for torsion kinematics</td></tr>
    <tr><td><strong>Atom37</strong></td><td><code>[L, 37, 3]</code></td><td>Canonical global slot for every heavy atom type across all 20 AAs; sequence-independent</td></tr>
  </tbody>
</table>
<h2>2.5 Five Structure-Parsing Traps Every ML Engineer Hits</h2>
<ol>
  <li><strong>Missing residues / disordered loops:</strong> X-ray density often misses flexible loops. Residue numbers jump (e.g., 104 → 112), so always track a <code>coord_mask</code> and never assume contiguous indices!</li>
  <li><strong><code>ATOM</code> vs. <code>HETATM</code> records:</strong> Polymer chains are <code>ATOM</code>; non-polymer ligands, catalytic metals (<code>ZN</code>, <code>MG</code>, <code>FE</code>), cofactors (<code>ATP</code>, <code>NAD</code>, <code>HEM</code>), and solvent waters (<code>HOH</code>) are <code>HETATM</code>. Strip bulk water <code>HOH</code>, but <strong>never accidentally drop catalytic metals or bound substrates</strong> when modeling enzymes!</li>
  <li><strong>Alternate conformations (<code>altLoc</code>):</strong> Some crystal atoms appear twice (<code>A</code> and <code>B</code> with 0.6/0.4 occupancy). Deduplicate by keeping the highest-occupancy conformer.</li>
  <li><strong>Insertion codes:</strong> Antibody numbering schemes (Chothia/IMGT) insert residues like <code>100A</code>, <code>100B</code>, <code>100C</code>. Key residues by <code>(chain_id, res_seq, icode)</code>, not integer <code>res_seq</code> alone.</li>
  <li><strong>Biological assembly vs. asymmetric unit:</strong> A crystal's asymmetric unit may hold only half a dimer (or 4 crystal-packed copies). Verify you loaded the true biological assembly.</li>
</ol>
{_callout("tip", "Quick Sanity Check on Any Parsed Structure", "Consecutive bonded Cα–Cα atoms in a valid protein chain are always almost exactly <strong>3.8 Å</strong> apart (2.9 Å for rare cis-proline). Distances &gt; 4.5 Å immediately flag a chain break or missing loop.")}
""",
        )
    )

    pages.append(
        _page(
            11,
            "Ch. 2 · Small-Molecule Representations: SMILES, Graphs & 3D",
            f"""
<h2>2.6 How Small Molecules Become ML Inputs</h2>
<p>Unlike linear biopolymers (DNA and proteins), small-molecule drugs are arbitrary <strong>2D chemical graphs</strong> embedded in <strong>3D space</strong>. Four complementary representations dominate modern chemoinformatics and drug-discovery ML:</p>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Format</th><th>Example (Aspirin)</th><th>Strengths &amp; Limitations</th></tr></thead>
  <tbody>
    <tr><td><strong>SMILES</strong></td><td><code>CC(=O)Oc1ccccc1C(=O)O</code></td><td>Compact string for Transformers; <em>non-unique</em> (many SMILES per molecule) unless canonicalized</td></tr>
    <tr><td><strong>SELFIES</strong></td><td><code>[C][C][=Branch1]...</code></td><td>100% syntactically valid under arbitrary string edits/sampling; slightly longer tokens</td></tr>
    <tr><td><strong>2D Graph</strong></td><td><code>X:[N,d_v], E:[N,N,d_e]</code></td><td>Exact permutation-invariant topology; captures rings, aromaticity, formal charge, stereochemistry</td></tr>
    <tr><td><strong>3D SDF / XYZ</strong></td><td><code>z:[N], R:[N,3]</code></td><td>Exact 3D conformer geometry for docking &amp; quantum energy; molecules are flexible (multi-conformer!)</td></tr>
  </tbody>
</table>
<h2>2.7 Essential Chemoinformatics Preprocessing Steps</h2>
<p>Raw chemical datasets (ChEMBL, PubChem, pharma internal screens) contain salts, duplicate tautomers, and invalid valences that silently poison ML models. Standardize every dataset before splitting:</p>
<ol>
  <li><strong>Salt stripping &amp; charge neutralization:</strong> <code>CC(=O)O.[Na+]</code> and <code>CC(=O)O</code> are the same active drug. Strip counterions (<code>Na+</code>, <code>Cl-</code>, <code>K+</code>) and retain the largest organic parent fragment.</li>
  <li><strong>Canonicalization &amp; deduplication:</strong> Convert all molecules to canonical isomeric SMILES (preserving <code>@</code>/<code>@@</code> stereocenters and <code>/</code>,<code>\\</code> cis/trans double bonds). Aggregate replicate assay measurements (median in log space) and remove exact duplicates <em>before</em> splitting!</li>
  <li><strong>Tautomer standardization:</strong> Keto–enol or proton-shift tautomers look like different strings even though they rapidly interconvert in water. Canonicalize tautomers to prevent subtle train/test duplicates.</li>
  <li><strong>Stereochemistry awareness:</strong> Enantiomers (mirror-image molecules) can have 100× different binding affinity or opposite safety profiles (e.g., thalidomide). Never strip chirality flags unless the assay is explicitly racemic.</li>
</ol>
{_callout("note", "What About SMILES Enumeration as Data Augmentation?", "Because a single molecular graph has dozens of valid non-canonical SMILES traversal orders, feeding randomized SMILES strings during training acts as a powerful free data augmentation for chemical Transformers—analogous to random crops in computer vision.")}
""",
        )
    )

    pages.append(
        _page(
            12,
            "Ch. 2 · Single-Cell RNA-seq Matrices & Normalization",
            f"""
<h2>2.8 Anatomy of a Single-Cell RNA-seq Count Matrix</h2>
<p>Single-cell RNA sequencing (scRNA-seq) profiles thousands to millions of individual cells at once, yielding a sparse count matrix <strong>C</strong> ∈ ℝ<sup><em>N</em><sub>cells</sub>×<em>N</em><sub>genes</sub></sup> where <em>C<sub>i,g</sub></em> is the integer UMI (Unique Molecular Identifier) transcript count of gene <em>g</em> in cell <em>i</em> (stored typically in AnnData <code>.h5ad</code> or Loom HDF5 files). Three statistical realities make raw counts unusable straight into a neural network:</p>
<ul>
  <li><strong>Extreme sparsity (85–95% zeros):</strong> A typical cell captures only 5–20% of its mRNA molecules (<em>technical dropout</em>). A zero can mean either "gene is truly off" or "transcript was missed during capture."</li>
  <li><strong>Sequencing depth variation:</strong> Total UMI counts per cell can differ by 10× solely due to microfluidic droplet capture efficiency, not real biology.</li>
  <li><strong>Heavy right-skew &amp; batch effects:</strong> Housekeeping genes have counts in the thousands while key transcription factors have counts of 1–5. Furthermore, cells processed on different days, sequencing lanes, or donors exhibit systematic shifts that can dwarf subtle disease signals.</li>
</ul>
<h2>2.9 Standard Single-Cell Preprocessing Pipeline</h2>
{_code('''
import numpy as np

def normalize_scrna(counts: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    """Library-size normalize each cell to 10,000 counts, then apply log1p."""
    counts = np.asarray(counts, dtype=np.float32)
    # 1. Cell-level QC (typically filter low-gene cells & high mitochondrial % first)
    lib_size = np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    # 2. Scale each cell to identical total transcript budget
    normed = counts / lib_size * target_sum
    # 3. Stabilize variance across orders of magnitude
    return np.log1p(normed)

def select_hvg_by_variance(log_expr: np.ndarray, top_k: int = 2000) -> np.ndarray:
    """Keep the top-k most variable genes (simple variance proxy for HVG selection)."""
    gene_var = log_expr.var(axis=0)
    return np.argsort(gene_var)[::-1][:top_k]
''', "PYTHON")}
<ul>
  <li><strong>Quality Control (QC) filters:</strong> Remove empty droplets (&lt;200 detected genes), doublets (two cells stuck in one droplet with abnormally high total counts), and dying cells (&gt;10–20% mitochondrial gene reads, since ruptured membranes leak cytoplasmic mRNA faster than mitochondrial mRNA).</li>
  <li><strong>Highly Variable Genes (HVGs):</strong> Classic models retain the top 2,000–5,000 variable genes to reduce noise, whereas single-cell foundation models ingest all expressed genes per cell via sparse non-zero tokenization.</li>
</ul>
""",
        )
    )

    # ======================================================================
    # CHAPTER 3: PAGES 13–17 (PROTEIN LANGUAGE MODELS)
    # ======================================================================
    pages.append(
        _page(
            13,
            "Ch. 3 · Protein Language Models",
            f"""
{_ch_banner(3, "PART II · SEQUENCE & GENOMIC MODELS", "Protein Language Models & Evolutionary Representations", "How self-supervised pretraining on hundreds of millions of natural protein sequences unlocks zero-shot fitness prediction, contact maps, and sequence design.")}
<h2>3.1 Why Self-Supervised Pretraining Works So Deeply on Proteins</h2>
<p>Evolution has run a 3.5-billion-year parallel mutagenesis experiment across every organism on Earth. Every sequence in UniRef50 or metagenomic databases is a <strong>functional survivor</strong>—mutations that destabilized folding, broke catalytic geometry, or caused toxic aggregation were purged by natural selection. When a neural language model is trained solely to predict masked or next amino acids across hundreds of millions of natural proteins, minimizing cross-entropy forces it to internalize:</p>
<ul>
  <li><strong>Local biophysics:</strong> Secondary structure propensities (α-helix vs. β-sheet), transmembrane hydrophobicity patterns, and signal peptides.</li>
  <li><strong>Long-range evolutionary couplings:</strong> If position 18 and position 142 are in physical contact in 3D space, a charge-reversing mutation at 18 survives only if accompanied by a compensating mutation at 142. Self-attention heads spontaneously learn the 3D residue contact map without ever seeing a crystal structure!</li>
  <li><strong>Zero-shot mutational fitness:</strong> The likelihood change between mutant and wild-type amino acids correlates strongly with experimental stability and catalytic activity across Deep Mutational Scanning (DMS) assays—with zero labeled wet-lab data.</li>
</ul>
{_svg_wrap(_svg_plm_covariation(), "Figure 3.1 — Natural selection couples spatially adjacent residues; masked self-attention recovers both 3D contacts and mutational fitness.")}
""",
        )
    )

    pages.append(
        _page(
            14,
            "Ch. 3 · Masked Protein LMs, RoPE & Zero-Shot Scoring",
            f"""
<h2>3.2 Masked Protein LMs (ESM-2 Paradigm): Architecture &amp; Contacts</h2>
<p>Modern bidirectional protein language models (exemplified by the <strong>ESM-2</strong> family, 8M to 15B parameters) pair Pre-LayerNorm Transformer blocks with <strong>Rotary Position Embeddings (RoPE)</strong>. Because RoPE encodes relative pairwise offsets directly into query/key rotations rather than fixed learned position tables, the model generalizes cleanly to proteins longer than its training crop window.</p>
<p><strong>Unsupervised Contact Prediction:</strong> Concatenating attention maps across all layers and heads, symmetrizing <code>A + Aᵀ</code>, and applying <strong>Average Product Correction (APC)</strong>—which subtracts background sequence-entropy bias—yields features from which a single linear logistic regression predicts 3D residue contacts (&lt;8 Å Cβ distance) accurately.</p>
<h2>3.3 Zero-Shot Mutation Scoring (Masked Marginals &amp; PLL)</h2>
<div class="formula-box">Masked Marginal Log-Odds: &nbsp; <em>s</em>(<em>i</em>, wt → mut) = log <em>p<sub>θ</sub></em>(<em>x<sub>i</sub></em> = mut | <em>x</em><sub>∖<em>i</em></sub>) − log <em>p<sub>θ</sub></em>(<em>x<sub>i</sub></em> = wt | <em>x</em><sub>∖<em>i</em></sub>)</div>
{_code('''
import numpy as np

def masked_marginal_score(log_probs_at_i: np.ndarray, wt_id: int, mut_id: int) -> float:
    """
    log_probs_at_i: [vocab_size] log-softmax logits when position i is [MASK].
    Positive score => evolution favors mutant over wild type in this context.
    """
    return float(log_probs_at_i[mut_id] - log_probs_at_i[wt_id])

def pseudo_log_likelihood(per_pos_masked_log_probs: np.ndarray, token_ids: np.ndarray) -> float:
    """Average log p(x_i | x_minus_i) across all L residues (higher = more natural fold)."""
    L = len(token_ids)
    return float(np.mean([per_pos_masked_log_probs[i, token_ids[i]] for i in range(L)]))
''', "PYTHON")}
<ul>
  <li><strong>Wild-type marginal (1 forward pass):</strong> Fast approximation—read logits from the unmasked wild-type sequence. Great for scanning all 19×<em>L</em> single point mutants in milliseconds.</li>
  <li><strong>Masked marginal (<em>L</em> forward passes):</strong> Mask each mutated site before scoring. Higher accuracy on DMS benchmarks because the wild-type token cannot leak into its own logit.</li>
  <li><strong>Multi-mutant additivity vs. iterative masking:</strong> For 2–5 simultaneous mutations, summing masked marginals works surprisingly well, though epistatic pairs benefit from masking all mutated sites jointly.</li>
</ul>
""",
        )
    )

    pages.append(
        _page(
            15,
            "Ch. 3 · Encoder–Decoder LMs & Protein Embeddings",
            f"""
<h2>3.4 Encoder–Decoder Protein LMs (ProtT5 Paradigm)</h2>
<p>Whereas BERT/ESM-style models mask single residues, T5-style protein models (such as <strong>ProtT5-XL-UniRef50</strong>, ~1.2B encoder parameters) use an <strong>encoder–decoder span-corruption architecture</strong> with <strong>T5 RMSNorm</strong> (variance scaling without mean subtraction or bias) and <strong>bucketed relative position bias</strong> shared across layers.</p>
<p>In practice, the <strong>encoder half alone</strong> has become one of the most durable protein feature extractors in computational biology—excelling at per-residue structure/disorder prediction, subcellular localization, and membrane topology prediction.</p>
<h2>3.5 Pooling Variable-Length Proteins into Fixed Vectors</h2>
<p>A protein embedding tensor has shape <code>[B, L, d]</code> where <code>L</code> varies from 30 to 2,000+. Choosing the right pooling strategy dramatically impacts downstream accuracy:</p>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Pooling Method</th><th>Formula / Mechanism</th><th>Best Used For</th></tr></thead>
  <tbody>
    <tr><td><strong>Masked Mean Pooling</strong></td><td>Average hidden states over real residues only (exclude <code>&lt;cls&gt;</code>, <code>&lt;eos&gt;</code>, <code>&lt;pad&gt;</code>)</td><td>Default baseline for stability, solubility, subcellular localization</td></tr>
    <tr><td><strong>Attention / Light-Attention</strong></td><td>Learned softmax weights over residues + 1D conv local context</td><td>Localization &amp; signal-peptide tasks where 15 N-terminal residues dominate</td></tr>
    <tr><td><strong>Site / Pocket Pooling</strong></td><td>Pool only active-site, interface, or mutated-position embeddings</td><td>Enzyme catalysis, antibody CDR binding, mutation effect regression</td></tr>
    <tr><td><strong>Per-Residue Head</strong></td><td>No pooling — apply MLP/CRF directly to each <code>h_i ∈ ℝ^d</code></td><td>Secondary structure (Q3/Q8), binding-site tagging, disorder prediction</td></tr>
  </tbody>
</table>
{_callout("warn", "Never Include Padding or Special Tokens in Mean Pooling", "If you naively call <code>hidden.mean(axis=1)</code> on a padded batch, short proteins get diluted by padding tokens and your model learns sequence length instead of biology! Always multiply by a binary <code>residue_mask</code> (excluding <code>&lt;cls&gt;</code>, <code>&lt;eos&gt;</code>, and <code>&lt;pad&gt;</code>) before dividing by mask sum.")}
<h2>3.6 Which Layer Should You Extract Embeddings From?</h2>
<p>Do not assume the final layer is always optimal. The very last layer is heavily specialized toward the pretraining masked-token vocabulary head; intermediate-to-late layers (e.g., layer <code>N−1</code> or a learned scalar weighted average across the last 4 layers) frequently outperform the final layer on structural and biophysical transfer tasks.</p>
""",
        )
    )

    pages.append(
        _page(
            16,
            "Ch. 3 · Autoregressive Protein Generation (ProGen2 Paradigm)",
            f"""
<h2>3.7 Generative Protein Language Models</h2>
<p>Bidirectional masked LMs excel at scoring mutations and producing embeddings, but sampling complete novel protein sequences cleanly from scratch requires an <strong>autoregressive causal language model</strong> trained with next-token prediction:</p>
<div class="formula-box">Causal Sequence Likelihood: &nbsp; <em>p<sub>θ</sub></em>(<em>x</em>) = Π<sub><em>t</em>=1..<em>L</em></sub> <em>p<sub>θ</sub></em>(<em>x<sub>t</sub></em> | <em>x</em><sub>&lt;<em>t</em></sub>)</div>
<p>Autoregressive protein models (such as <strong>ProGen2</strong>, 151M to 6.4B parameters, and <strong>RITA</strong>) use causal self-attention with RoPE and parallel attention/MLP blocks. They support two workflows that masked models cannot perform natively:</p>
<ul>
  <li><strong>Unconditional &amp; family-conditioned de novo generation:</strong> Prefixing sequences during training with protein-family control tags (e.g., Pfam or enzyme EC class tags) lets you generate brand-new functional lysozymes or dehydrogenases with &lt;40% sequence identity to any natural protein.</li>
  <li><strong>Variable-length insertion/deletion scoring:</strong> Masked marginals struggle when comparing sequences of different lengths (insertions/deletions). Causal log-likelihood <code>Σ log p(x_t | x_&lt;t)</code> naturally scores indels and domain truncations!</li>
</ul>
<h2>3.8 Decoding Controls: Temperature, Top-k &amp; Nucleus (Top-p) Sampling</h2>
<p>Just like text LLMs, sampling temperature <em>τ</em> controls the diversity-versus-foldability tradeoff—but biological error tolerances are much tighter than prose:</p>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Temperature <em>τ</em></th><th>Sequence Behavior</th><th>Practical Guidance</th></tr></thead>
  <tbody>
    <tr><td><code>0.2 – 0.5</code></td><td>Conservative, high-confidence consensus motifs</td><td>Safest for high foldability; risks repetitive/homopolymer collapse if too low</td></tr>
    <tr><td><code>0.7 – 1.0</code></td><td>Natural-like diversity with strong evolutionary priors</td><td>Sweet spot when paired with <code>top_p = 0.9</code> and downstream folding filters</td></tr>
    <tr><td><code>&gt; 1.2</code></td><td>High novelty, frequent hydrophobic core defects</td><td>Mostly unfolded noise unless heavily filtered or steered by classifier guidance</td></tr>
  </tbody>
</table>
{_callout("tip", "Bidirectional Generation Tip", "ProGen2 models are often trained on both <code>N→C</code> and reversed <code>C→N</code> sequences. Averaging forward and reverse log-likelihoods improves zero-shot fitness correlation and lets you infill either terminus.")}
""",
        )
    )

    pages.append(
        _page(
            17,
            "Ch. 3 · Choosing the Right Protein Model",
            """
<h2>3.9 Protein LMs vs. MSA-Based Models: When Does Each Win?</h2>
<p>A common question from ML engineers: <em>"Should I use a single-sequence Protein LM, or retrieve a Multiple Sequence Alignment (MSA)?"</em> The honest empirical answer depends on how much evolutionary history exists for your target protein:</p>
<table class="data-tbl">
  <thead><tr><th>Scenario</th><th>Single-Sequence PLM</th><th>MSA / Retrieval-Augmented Model</th></tr></thead>
  <tbody>
    <tr><td><strong>Deep natural family (&gt;1,000 homologs)</strong></td><td>Strong zero-shot baseline (milliseconds)</td><td>Often +0.03 to +0.08 Spearman ρ higher on DMS benchmarks (e.g., MSA Transformer, Tranception, VenusREM)</td></tr>
    <tr><td><strong>Orphan / de novo designed proteins</strong></td><td><strong>Clear winner</strong> (no homologs exist!)</td><td>Degrades sharply when MSA depth &lt; 30 sequences</td></tr>
    <tr><td><strong>Large-scale screening (10⁶ mutants)</strong></td><td><strong>Clear winner</strong> (fast GPU/TPU batching)</td><td>MSA search (MMseqs2 / JackHMMER) is a major latency bottleneck</td></tr>
    <tr><td><strong>Antibody CDR loops</strong></td><td>Use antibody-specific LMs (AbLang, IgLM, AntiBERTy)</td><td>Standard MSAs align poorly across hypervariable CDR-H3 loops</td></tr>
  </tbody>
</table>
<h2>3.10 Decision Matrix: Matching Task to Architecture</h2>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Goal</th><th>Recommended Family</th><th>Key Reason</th></tr></thead>
  <tbody>
    <tr><td>Zero-shot point mutation ranking</td><td>Masked PLM (e.g., ESM-2 650M)</td><td>Fastest high-accuracy masked marginal log-odds</td></tr>
    <tr><td>Indel / variable-length fitness scoring</td><td>Causal PLM (e.g., ProGen2)</td><td>Exact full-sequence log-likelihood across different lengths</td></tr>
    <tr><td>Per-residue / structural feature extraction</td><td>Encoder–Decoder or Masked PLM (ProtT5 / ESM-2)</td><td>Rich contextual residue embeddings for linear/MLP probes</td></tr>
    <tr><td>Small-dataset assay fine-tuning (50–1,000 pts)</td><td>Frozen PLM + Ridge/MLP or LoRA</td><td>Prevents catastrophic overfitting to wet-lab noise</td></tr>
    <tr><td>Binding a specific 3D target / ligand</td><td>Structure-conditioned inverse folding (Ch. 7)</td><td>Sequence LMs alone cannot see explicit 3D pocket coordinates</td></tr>
  </tbody>
</table>
<p><strong>Key takeaway from Chapter 3:</strong> Zero-shot protein language models optimize <em>evolutionary plausibility</em> (stability, folding, native function). If your engineering goal diverges from nature—such as catalyzing a synthetic non-natural plastic substrate or operating at pH 3—zero-shot scores serve as a <strong>viability prior</strong> (filtering out broken folds), while supervised assay surrogates steer toward your novel objective.</p>
""",
        )
    )

    # ======================================================================
    # CHAPTER 4: PAGES 18–21 (GENOMIC FOUNDATION MODELS)
    # ======================================================================
    pages.append(
        _page(
            18,
            "Ch. 4 · Genomic Foundation Models & Long-Context DNA",
            f"""
{_ch_banner(4, "PART II · SEQUENCE & GENOMIC MODELS", "Genomic Foundation Models & Long-Context DNA", "Why 4-letter genomic DNA breaks standard NLP transformer assumptions, and how sub-quadratic long-convolution and state-space architectures scale to 1M base pairs.")}
<h2>4.1 Why DNA Is Fundamentally Harder Than English Text</h2>
<p>At first glance, DNA looks like a trivially simple language: just four characters (<code>A, C, G, T</code>). Yet standard NLP recipes fail badly on genomic DNA for four structural reasons:</p>
<ul>
  <li><strong>Ultra-low per-token information density:</strong> Each nucleotide carries at most 2 bits of information, yet meaningful functional units (enhancers, introns, topologically associating domains) span <strong>10,000 to 1,000,000+ base pairs</strong>.</li>
  <li><strong>Single-nucleotide sensitivity:</strong> Changing <em>one single base pair</em> (a SNP) inside a 200,000-bp window—for example, disrupting a 2-bp splice donor (<code>GT</code>) or a transcription-factor motif—can completely silence a gene or cause a severe genetic disorder.</li>
  <li><strong>No whitespace or clear grammar boundaries:</strong> DNA has no spaces, punctuation, or sentence breaks; functional elements overlap on both strands.</li>
  <li><strong>Weak conservation in non-coding regions:</strong> Unlike protein cores where evolution tightly conserves amino acids, ~98% of the human genome is non-coding regulatory DNA with high turnover across species.</li>
</ul>
{_svg_wrap(_svg_dna_context(), "Figure 4.1 — Distal enhancers regulate genes from 50k–500k bp away, motivating O(L log L) FFT convolutions and state-space models.")}
""",
        )
    )

    pages.append(
        _page(
            19,
            "Ch. 4 · Genomic Tokenization Tradeoffs",
            f"""
<h2>4.2 Three Competing Ways to Tokenize DNA</h2>
<p>Every genomic model begins with a fundamental tradeoff between <strong>context length</strong> and <strong>single-base resolution</strong>:</p>
<table class="data-tbl">
  <thead><tr><th>Strategy</th><th>Example Models</th><th>Mechanism</th><th>Pros &amp; Cons</th></tr></thead>
  <tbody>
    <tr><td><strong>Overlapping <em>k</em>-mers</strong></td><td>DNABERT (<em>k</em> ∈ &#123;3,4,5,6&#125;)</td><td>Sliding window of <em>k</em> bases (stride 1); vocab = 4<sup><em>k</em></sup> + 5</td><td>Rich local motif context; masked-LM leaks adjacent bases unless contiguous <em>k</em>-spans are masked</td></tr>
    <tr><td><strong>Non-overlapping / BPE</strong></td><td>Nucleotide Transformer, DNABERT-2</td><td>Fixed 6-mers or Byte-Pair Encoding merges frequent motifs (4–6× compression)</td><td>Extends transformer context 5×; <strong>fragile to 1-bp indels</strong> (a single insertion shifts all downstream BPE boundaries!)</td></tr>
    <tr><td><strong>Single-Nucleotide</strong></td><td>HyenaDNA, Caduceus, Evo, Enformer</td><td>1 token = 1 base pair (<code>A, C, G, T, N</code>)</td><td>Exact 1-bp SNP/indel alignment &amp; splice-site precision; demands sub-quadratic sequence operators for long DNA</td></tr>
  </tbody>
</table>
<h2>4.3 Why Overlapping <em>k</em>-mer Masking Requires Contiguous Spans</h2>
<p>Suppose you tokenize <code>ACGTAC</code> with overlapping 3-mers: <code>[ACG, CGT, GTA, TAC]</code>. If you mask only <code>CGT</code>, the neighboring tokens <code>ACG</code> (ends in <code>CG</code>) and <code>GTA</code> (starts with <code>GT</code>) trivially reveal the missing token with 100% certainty—so the model learns zero biology! Models like DNABERT solve this by always masking <strong>contiguous spans of <em>k</em> consecutive tokens</strong>.</p>
{_code('''
def overlap_kmers(dna: str, k: int = 6) -> list[str]:
    """Overlapping k-mer tokenization (stride 1, length = L - k + 1)."""
    s = dna.upper()
    return [s[i : i + k] for i in range(len(s) - k + 1)]

# Notice how a 1-bp insertion shifts non-overlapping 6-mers completely,
# whereas single-nucleotide tokens keep exact alignment before/after the edit.
ref = "ACGTACGTACGT"
alt = "ACGTTACGTACGT"  # single 'T' insertion at index 4
print("Non-overlap ref:", [ref[i:i+6] for i in range(0, len(ref), 6)])
print("Non-overlap alt:", [alt[i:i+6] for i in range(0, len(alt), 6)])
''', "PYTHON")}
""",
        )
    )

    pages.append(
        _page(
            20,
            "Ch. 4 · Sub-Quadratic Long-Context Architectures",
            f"""
<h2>4.4 Breaking the <em>O</em>(<em>L</em>²) Wall: Implicit Convolutions &amp; SSMs</h2>
<p>To read 100k–1M base pairs at single-nucleotide resolution without blowing out GPU memory, genomic foundation models replace quadratic dot-product self-attention with structured sub-quadratic sequence mixers:</p>
<ul>
  <li><strong>Implicit Long Convolutions (HyenaDNA / Evo):</strong> Rather than storing a huge explicit kernel of length <em>L</em>, a tiny sinusoidal MLP generates a smooth exponentially decaying filter <em>h</em>(<em>t</em>) of arbitrary length <em>L</em> on the fly. Applying this global filter via the Fast Fourier Transform (FFT) runs in <strong><em>O</em>(<em>L</em> log <em>L</em>)</strong> time, interleaved with element-wise multiplicative gating (the <em>Hyena recurrence</em>) for data-controlled expressivity:</li>
</ul>
<div class="formula-box">FFT Global Convolution: &nbsp; (<em>u</em> ∗ <em>h</em>)[<em>t</em>] = ℱ<sup>−1</sup>( ℱ(<em>u</em>) ⊙ ℱ(<em>h</em>) ) &nbsp;&nbsp; in <em>O</em>(<em>L</em> log <em>L</em>)</div>
<ul>
  <li><strong>Selective State-Space Models (Mamba / Caduceus):</strong> Maintain a fixed-size recurrent hidden state updated in <strong><em>O</em>(<em>L</em>)</strong> linear time using input-dependent gating matrices, running bidirectionally (forward + reverse-complement) for exact strand equivariance.</li>
  <li><strong>Hybrid Conv + Attention (Enformer / Borzoi):</strong> Use deep strided 1D CNN towers to downsample 200k–524k bp into 128-bp bins, apply standard Transformer self-attention over the ~1,500–4,096 compressed bins, then upsample back for base-resolution chromatin &amp; RNA-seq tracks.</li>
</ul>
{_code('''
import numpy as np

def fft_long_conv_1d(u: np.ndarray, h: np.ndarray) -> np.ndarray:
    """
    Causal 1D long convolution via FFT in O(L log L) instead of O(L^2).
    u: [L, D] input sequence, h: [L, D] implicit filter kernel.
    """
    L = u.shape[0]
    n_fft = 2 * L  # zero-pad to 2L to avoid circular wrap-around
    U = np.fft.rfft(u, n=n_fft, axis=0)
    H = np.fft.rfft(h, n=n_fft, axis=0)
    return np.fft.irfft(U * H, n=n_fft, axis=0)[:L]
''', "PYTHON")}
{_callout("note", "Supervised Epigenomics vs. Self-Supervised DNA LMs", "An important reality check from recent genomic benchmarks (e.g., BEND): supervised multi-task models trained directly on thousands of experimental ENCODE/Roadmap ChIP-seq, DNase, and CAGE tracks (like Enformer and Borzoi) still frequently beat pure unsupervised DNA language models on human cis-regulatory expression prediction! Pretraining alone cannot discover every cell-type-specific enhancer without functional genomics supervision.")}
""",
        )
    )

    pages.append(
        _page(
            21,
            "Ch. 4 · Variant Effect Prediction & Genomic Best Practices",
            f"""
<h2>4.5 Scoring Genetic Variants (SNPs &amp; Indels)</h2>
<p>A core clinical and agricultural application of genomic ML is predicting whether a mutation (<code>ref → alt</code>) disrupts splicing, alters transcription-factor binding, or causes disease. Two complementary scoring patterns are used in practice:</p>
<ol>
  <li><strong>Zero-Shot Log-Likelihood Ratio (ΔLL):</strong> Center a context window (e.g., 1 kb – 32 kb) around the variant and compute <code>ΔLL = log p_θ(alt) − log p_θ(ref)</code>. Strongly negative ΔLL signals an evolutionarily constrained nucleotide (likely deleterious/pathogenic).</li>
  <li><strong>Siamese Embedding Delta + Supervised Head:</strong> Pass both <code>ref</code> and <code>alt</code> windows through the backbone, extract embeddings <code>h(ref)</code> and <code>h(alt)</code> at the variant position, and feed <code>[h(ref), h(alt), h(alt) − h(ref)]</code> into a small classifier trained on ClinVar, eQTL, or MPRA experimental data.</li>
</ol>
<h2>4.6 Reverse-Complement (RC) Test-Time Averaging</h2>
<p>Because genomic sequencing reads either strand of the double helix, a non-equivariant model can produce slightly different predictions for a sequence and its reverse complement. At inference time, always apply RC ensembling:</p>
<div class="formula-box"><em>ŷ</em><sub>RC</sub>(<em>x</em>) = ½ · [ <em>f<sub>θ</sub></em>(<em>x</em>) + <em>f<sub>θ</sub></em>(revcomp(<em>x</em>)) ]</div>
<h2>4.7 Genomic Splitting &amp; Evaluation Rules</h2>
<ul>
  <li><strong>Split by chromosome, NEVER randomly across sliding windows:</strong> Two overlapping or neighboring 1-kb windows on chromosome 1 share nearly identical chromatin context and sequence motifs. Hold out entire chromosomes (e.g., chr8 &amp; chr9 for test) or distinct gene families.</li>
  <li><strong>Watch out for repetitive elements:</strong> Nearly half of the human genome consists of transposons and repeats (Alu, LINE-1). Without repeat-aware deduplication, a model trained on chr1 can memorize identical Alu copies on chr8.</li>
  <li><strong>Beware class imbalance:</strong> True splice donors, enhancers, and pathogenic variants are often &lt;0.5% of the genome. Report <strong>AUPRC (Precision–Recall AUC)</strong> alongside AUROC—an AUROC of 0.96 can still hide 5% precision at high recall!</li>
</ul>
""",
        )
    )

    # ======================================================================
    # CHAPTER 5: PAGES 22–24 (LEAK-PROOF EVALUATION & 7 PITFALLS)
    # ======================================================================
    pages.append(
        _page(
            22,
            "Ch. 5 · Leak-Proof Biological Evaluation",
            f"""
{_ch_banner(5, "PART II · EVALUATION & RIGOR", "Leak-Proof Biological Evaluation & The 7 Classic Pitfalls", "Why standard ML cross-validation creates false confidence in biology, and how to design validation splits and metrics that predict real wet-lab success.")}
<h2>5.1 The #1 Reason BioML Models Fail in the Wet Lab</h2>
<p>In almost every biological dataset, examples are <strong>not independent and identically distributed (i.i.d.)</strong>. Proteins descend from common ancestors; drug libraries contain dozens of slight chemical analogs around the same core ring; single-cell studies contain thousands of cells from the same 4 patients. When you call <code>train_test_split(..., shuffle=True)</code>, near-clones land in both train and test. Your validation curve skyrockets while real prospective generalization collapses.</p>
{_svg_wrap(_svg_data_leakage(), "Figure 5.1 — Random splits leak homologs, chemical analogs, and patient batches across train/test boundaries; grouped biological splits test true generalization.")}
<h2>5.2 Proper Splitting Protocol by Modality</h2>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Modality</th><th>Leak-Proof Split Strategy</th><th>Standard Tool / Rule</th></tr></thead>
  <tbody>
    <tr><td><strong>Proteins (families)</strong></td><td>Sequence-identity clustering</td><td>MMseqs2 / CD-HIT at ≤30% (hard) or ≤50% identity</td></tr>
    <tr><td><strong>Proteins (mutagenesis)</strong></td><td>Contiguous / position / mutation-depth split</td><td>Train on 1–2 mutations, test on 3–5+ mutations (epistasis!)</td></tr>
    <tr><td><strong>Small Molecules</strong></td><td>Bemis–Murcko scaffold or temporal split</td><td>Hold out entire molecular scaffolds or future synthesis dates</td></tr>
    <tr><td><strong>Genomics</strong></td><td>Chromosome / locus holdout</td><td>Train chr1–chr19, val chr20–21, test chr8–9 (dedup repeats)</td></tr>
    <tr><td><strong>Single-Cell Omics</strong></td><td>Donor / study / unseen-perturbation split</td><td>Hold out entire patients, labs, or unseen CRISPR knockout genes</td></tr>
  </tbody>
</table>
""",
        )
    )

    pages.append(
        _page(
            23,
            "Ch. 5 · Metrics That Predict Wet-Lab Success",
            f"""
<h2>5.3 Choosing Metrics Aligned with Wet-Lab Decisions</h2>
<p>A wet lab rarely cares whether your model achieves low MSE across 50,000 dead, unfolded variants. What actually matters is: <strong>if I only have budget to synthesize and test the top 24 or 96 designs, how many of them beat my current benchmark?</strong></p>
<table class="data-tbl">
  <thead><tr><th>Metric</th><th>What It Measures</th><th>Why It Matters in BioML</th></tr></thead>
  <tbody>
    <tr><td><strong>Spearman Rank ρ</strong></td><td>Monotonic ordering of predictions vs. assay</td><td>Primary metric on ProteinGym &amp; DMS; invariant to nonlinear assay calibration curves</td></tr>
    <tr><td><strong>Top-K Recall / NDCG@K</strong></td><td>Hit rate inside the top-K ranked designs</td><td>Directly mirrors a 96-well plate experimental screening budget</td></tr>
    <tr><td><strong>AUPRC</strong></td><td>Precision–Recall area under curve</td><td>Essential for rare-hit virtual screening (0.1% active drugs) &amp; genomic elements</td></tr>
    <tr><td><strong>Calibration (ECE / NLL)</strong></td><td>Whether predicted σ(<em>x</em>) matches true error</td><td>Mandatory for Bayesian optimization / active learning acquisition functions</td></tr>
    <tr><td><strong>Cα-RMSD &amp; TM-score</strong></td><td>3D structural accuracy (Å and 0–1 scale)</td><td>TM-score &gt; 0.5 indicates same fold; length-normalized unlike raw RMSD</td></tr>
  </tbody>
</table>
<h2>5.4 Computing Spearman ρ and Top-K Enrichment in Pure NumPy</h2>
{_code('''
import numpy as np

def spearman_rho(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Rank correlation without external dependencies (tie-free fast form)."""
    r_true = np.argsort(np.argsort(y_true)).astype(np.float64)
    r_pred = np.argsort(np.argsort(y_pred)).astype(np.float64)
    r_true -= r_true.mean()
    r_pred -= r_pred.mean()
    denom = np.linalg.norm(r_true) * np.linalg.norm(r_pred) + 1e-12
    return float(np.dot(r_true, r_pred) / denom)

def enrichment_factor_at_k(y_true_binary: np.ndarray, scores: np.ndarray, k: int) -> float:
    """How many times richer in true hits is the top-K selection vs. random picking?"""
    base_rate = float(np.mean(y_true_binary)) + 1e-12
    top_k_idx = np.argsort(scores)[::-1][:k]
    top_k_rate = float(np.mean(y_true_binary[top_k_idx]))
    return top_k_rate / base_rate
''', "PYTHON")}
{_callout("tip", "Always Beat Simple Baselines First", "Before celebrating a complex deep-learning architecture, compare against three fast baselines: (1) <strong>Ridge regression on one-hot/ECFP fingerprints</strong>, (2) <strong>zero-shot pretrained likelihoods</strong>, and (3) for single-cell Perturb-seq, the <strong>mean perturbation shift across training genes</strong>. You will be shocked how often complex models fail to beat simple baselines under strict grouped splits.")}
""",
        )
    )

    pages.append(
        _page(
            24,
            "Ch. 5 · The 7 Classic BioML Failure Modes Checklist",
            """
<h2>5.5 Pre-Flight Audit: The 7 Classic BioML Pitfalls</h2>
<p>Run this 7-point diagnostic before publishing a benchmark or sending any candidate list to a synthesis vendor:</p>
<div class="two-col">
  <div class="mini-card">
    <h3>1. Homology / Scaffold Leakage</h3>
    <p>Did you verify max sequence identity (&lt;30–50%) or max Tanimoto fingerprint similarity (&lt;0.5–0.7) between train and test? Always log nearest-neighbor train-to-test similarity.</p>
  </div>
  <div class="mini-card">
    <h3>2. Mixing Incompatible Assays</h3>
    <p>Pooling IC<sub>50</sub> values from two labs using different substrate concentrations or cell lines injects huge label shifts. Model assay ID explicitly or train rank/pairwise losses within each assay.</p>
  </div>
  <div class="mini-card">
    <h3>3. Uncalibrated Out-of-Distribution Greed</h3>
    <p>A point-estimate neural surrogate extrapolated 8 mutations away from training data will hallucinate wild high scores. Always pair surrogates with uncertainty estimates and generative priors.</p>
  </div>
  <div class="mini-card">
    <h3>4. Missing Co-Factors, Ions &amp; Context</h3>
    <p>Evaluating an enzyme crystal structure after stripping its bound Zn²⁺ ion or NADP cofactor designs side chains straight through the catalytic pocket.</p>
  </div>
  <div class="mini-card">
    <h3>5. Linear-Scale Binding Targets</h3>
    <p>Training regression on raw nanomolar <em>K<sub>D</sub></em> or IC<sub>50</sub> instead of log-scale p<em>K<sub>D</sub></em> / pIC<sub>50</sub> destroys sensitivity in the potent clinical regime (0.1–50 nM).</p>
  </div>
  <div class="mini-card">
    <h3>6. Ignoring Synthesis &amp; Developability</h3>
    <p>Optimizing binding affinity alone produces insoluble, aggregating, PAINS-reactive, or unsynthesizable hits. Apply hard developability gates early.</p>
  </div>
</div>
<div class="mini-card" style="margin-top:8px;">
  <h3>7. Measuring Reconstruction Instead of Prospective Discovery</h3>
  <p>In generative design (proteins, molecules, or cells), high native sequence recovery (e.g., 55%) or low perplexity does <em>not</em> guarantee novel hits work in vitro. Whenever possible, validate computationally with orthogonal physical/folding filters (scRMSD, docking physics, MD stability) and track prospective wet-lab hit rate round over round.</p>
</div>
""",
        )
    )

    # ======================================================================
    # CHAPTER 6: PAGES 25–29 (3D FOLDING & SE(3) GEOMETRY)
    # ======================================================================
    pages.append(
        _page(
            25,
            "Ch. 6 · 3D Structure Prediction & SE(3) Geometry",
            f"""
{_ch_banner(6, "PART III · 3D GEOMETRY, DESIGN & MOLECULES", "3D Protein Structure Prediction & SE(3) Deep Learning", "How modern folding architectures bridge 1D sequences to atomic 3D coordinates using Evoformer triangular reasoning, rigid frames, and Invariant Point Attention.")}
<h2>6.1 The Architecture of Modern Protein Folding</h2>
<p>Before AlphaFold2 (2021), protein structure prediction relied on fragmented pipelines: predict rough contact maps, then run slow physics-based fragment assembly. Modern end-to-end folding networks (AlphaFold2/3, ESMFold, OpenFold, RoseTTAFold, Boltz) unify sequence reasoning and 3D Euclidean geometry inside one differentiable architecture operating on two coupled tensors:</p>
<ul>
  <li><strong>Single representation <strong>s</strong> ∈ ℝ<sup><em>L</em>×<em>c<sub>s</sub></em></sup>:</strong> Per-residue contextual features (e.g., <code>c_s = 384–1024</code>), initialized from either an MSA (AlphaFold2) or a frozen large Protein Language Model (ESMFold, ~10–60× faster with no MSA search!).</li>
  <li><strong>Pair representation <strong>z</strong> ∈ ℝ<sup><em>L</em>×<em>L</em>×<em>c<sub>z</sub></em></sup>:</strong> Every residue–residue relationship (<em>i, j</em>) encoding predicted distances, relative orientations, and hydrogen-bond geometry (e.g., <code>c_z = 128</code>).</li>
</ul>
{_svg_wrap(_svg_folding_pipeline(), "Figure 6.1 — End-to-end 3D folding: Evoformer triangular blocks enforce geometric consistency on pair features before SE(3) IPA places atoms.")}
""",
        )
    )

    pages.append(
        _page(
            26,
            "Ch. 6 · Triangular Updates & Rigid Backbone Frames",
            """
<h2>6.2 Why Pair Matrices Need Triangular Updates</h2>
<p>An unconstrained pairwise matrix <strong>z</strong><sub><em>ij</em></sub> can easily violate 3D Euclidean geometry—predicting that residue <em>i</em> is 4 Å from <em>k</em> and <em>k</em> is 4 Å from <em>j</em>, yet <em>i</em> is 40 Å from <em>j</em> (breaking the triangle inequality!). The Evoformer solves this by coupling every triangle of residues (<em>i, j, k</em>) in every trunk block:</p>
<ul>
  <li><strong>Triangular Multiplicative Updates (Outgoing &amp; Incoming):</strong> Updates edge <em>z<sub>ij</sub></em> by summing gated element-wise products along shared third nodes <em>k</em>: <code>Δz<sub>ij</sub> ∝ Σ<sub>k</sub> a<sub>ik</sub> ⊙ b<sub>jk</sub></code> (cost: <em>O</em>(<em>L</em>³)).</li>
  <li><strong>Triangular Self-Attention (Starting &amp; Ending Nodes):</strong> Attends along rows and columns of the <em>L</em> × <em>L</em> pair matrix with an additive pair bias from the third edge <em>z<sub>jk</sub></em>.</li>
</ul>
<h2>6.3 Parameterizing Protein Backbones as <em>SE</em>(3) Rigid Frames</h2>
<p>Rather than predicting unstructured Cartesian (<em>x, y, z</em>) point clouds directly, folding models represent each amino acid's rigid backbone triangle (<code>N – Cα – C</code>) as a local 3D coordinate frame <em>T<sub>i</sub></em> = (<em>R<sub>i</sub></em>, <strong>t</strong><sub><em>i</em></sub>) ∈ <em>SE</em>(3):</p>
<ul>
  <li><strong>Rotation <em>R<sub>i</sub></em> ∈ <em>SO</em>(3):</strong> A 3×3 orthonormal matrix (<em>R<sup>T</sup>R = I</em>, det <em>R</em> = +1) built via Gram–Schmidt orthogonalization from the <code>Cα → C</code> and <code>Cα → N</code> bond vectors.</li>
  <li><strong>Translation <strong>t</strong><sub><em>i</em></sub> ∈ ℝ³:</strong> The 3D Cartesian coordinate of the residue's Cα atom.</li>
</ul>
<div class="formula-box">Local → Global: &nbsp; <em>T<sub>i</sub></em> ∘ <strong>p</strong> = <em>R<sub>i</sub></em><strong>p</strong> + <strong>t</strong><sub><em>i</em></sub> &nbsp;&nbsp;|&nbsp;&nbsp; Global → Local: &nbsp; <em>T<sub>i</sub></em><sup>−1</sup> ∘ <strong>q</strong> = <em>R<sub>i</sub><sup>T</sup></em>(<strong>q</strong> − <strong>t</strong><sub><em>i</em></sub>)</div>
<h2>6.4 Frame Aligned Point Error (FAPE): An Exact <em>SE</em>(3)-Invariant Loss</h2>
<p>Standard MSE on global (<em>x, y, z</em>) coordinates is useless unless you align the predicted structure to ground truth first. <strong>FAPE</strong> compares every predicted atom <em>j</em> expressed inside every residue's local frame <em>T<sub>i</sub></em> against the ground-truth atom expressed in the true frame <em>T<sub>i</sub></em><sup>true</sup>:</p>
<div class="formula-box">FAPE = mean<sub><em>i, j</em></sub> clip( ‖ <em>T<sub>i</sub></em><sup>−1</sup> ∘ <strong>x</strong><sub><em>j</em></sub> − (<em>T<sub>i</sub></em><sup>true</sup>)<sup>−1</sup> ∘ <strong>x</strong><sub><em>j</em></sub><sup>true</sup> ‖ , max = 10 Å )</div>
<p>FAPE is strictly invariant to global rotations and translations, sensitive to chirality (penalizing mirror-image folds!), and clamped at 10 Å so distant flexible domains don't destabilize local geometry gradients.</p>
""",
        )
    )

    pages.append(
        _page(
            27,
            "Ch. 6 · Invariant Point Attention & Torsion Kinematics",
            f"""
<h2>6.5 Invariant Point Attention (IPA)</h2>
<p>Inside the Structure Module, all residue frames start initialized at the origin ("black-hole initialization": <em>R<sub>i</sub></em> = <em>I</em>, <strong>t</strong><sub><em>i</em></sub> = <strong>0</strong>) and are iteratively refined across 8 weight-shared layers of <strong>Invariant Point Attention (IPA)</strong>. Standard dot-product attention compares only abstract feature vectors; IPA augments attention logits with <strong>3D geometric query and key points</strong> predicted in each residue's local frame <em>T<sub>i</sub></em>, lifted into global space, and compared by squared Euclidean distance:</p>
<div class="formula-box"><em>a<sub>ij</sub></em> = softmax<sub><em>j</em></sub>( <em>q<sub>i</sub><sup>T</sup>k<sub>j</sub></em>/√<em>c</em> + <em>b<sub>ij</sub></em> − (γ<sub><em>h</em></sub><em>w<sub>C</sub></em>/2) Σ<sub><em>p</em></sub> ‖<em>T<sub>i</sub></em>∘<strong>q</strong><sub><em>i</em></sub><sup><em>p</em></sup> − <em>T<sub>j</sub></em>∘<strong>k</strong><sub><em>j</em></sub><sup><em>p</em></sup>‖² )</div>
<p>Why is IPA mathematically guaranteed to respect 3D physics? Because applying any global rigid transformation <em>T<sub>g</sub></em> ∈ <em>SE</em>(3) to all frames preserves Euclidean distances (‖<em>T<sub>g</sub>T<sub>i</sub></em><strong>q</strong> − <em>T<sub>g</sub>T<sub>j</sub></em><strong>k</strong>‖ = ‖<em>T<sub>i</sub></em><strong>q</strong> − <em>T<sub>j</sub></em><strong>k</strong>‖) and projecting aggregated global value points back via <em>T<sub>i</sub></em><sup>−1</sup> cancels <em>T<sub>g</sub></em> completely. Thus:</p>
<ul>
  <li>Scalar hidden features and attention weights are <strong>100% <em>SE</em>(3)-invariant</strong>.</li>
  <li>The backbone frame updates (predicted as small local quaternion rotations + local translations composed on the right: <code>T_i ← T_i ∘ ΔT_i</code>) are <strong>100% <em>SE</em>(3)-equivariant</strong>!</li>
</ul>
<h2>6.6 From Backbone Frames to All-Atom Side Chains</h2>
<p>Once backbone frames converge, an <strong>Angle ResNet</strong> predicts 7 normalized torsion angle pairs <code>(sin α, cos α)</code> per residue: backbone/peptide angles (<code>ω, φ, ψ</code>) plus up to 4 side-chain dihedral angles (<code>χ₁, χ₂, χ₃, χ₄</code>). Composing fixed idealized bond-length/bond-angle rigid transforms sequentially down each side chain places all heavy atoms cleanly into <code>Atom14</code> / <code>Atom37</code> coordinates with zero bond-length distortion.</p>
{_callout("note", "Evolution Toward Diffusion Folding (AlphaFold3 / Boltz / Chai)", "Next-generation biomolecular folding models extend this architecture to joint <strong>protein + DNA + RNA + small-molecule ligand + ion complexes</strong> by replacing the deterministic IPA structure module with an <strong>all-atom conditional diffusion module</strong> trained directly on heavy-atom coordinates with data-augmented global rotations.")}
""",
        )
    )

    pages.append(
        _page(
            28,
            "Ch. 6 · Structure Confidence & Kabsch RMSD Alignment",
            f"""
<h2>6.7 Interpreting Structure Confidence Scores</h2>
<p>A breakthrough feature of modern folding models is that they accurately predict <em>their own error</em>—letting you filter tens of thousands of candidate designs automatically:</p>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Metric</th><th>Range &amp; Good Cutoff</th><th>Exact Meaning</th></tr></thead>
  <tbody>
    <tr><td><strong>pLDDT</strong></td><td>0–100 (<strong>&gt; 80</strong> confident; &lt; 50 disordered)</td><td>Per-residue local atomic confidence; low values often indicate real intrinsic disorder</td></tr>
    <tr><td><strong>pTM</strong></td><td>0–1 (<strong>&gt; 0.70</strong> reliable fold)</td><td>Predicted TM-score of global domain packing across the full chain</td></tr>
    <tr><td><strong>ipTM</strong></td><td>0–1 (<strong>&gt; 0.75–0.80</strong> strong binder)</td><td>Interface pTM between two distinct chains (gold standard for protein binder filtering)</td></tr>
    <tr><td><strong>PAE / iPAE</strong></td><td>0–30 Å (<strong>&lt; 10 Å</strong> tight interface)</td><td>Expected distance error at residue <em>j</em> when aligned on residue <em>i</em>'s frame</td></tr>
  </tbody>
</table>
<h2>6.8 Exact Kabsch Superposition &amp; Cα-RMSD in Pure NumPy</h2>
<p>To measure how closely a predicted 3D backbone <code>P ∈ ℝ^(L×3)</code> matches a ground-truth structure <code>Q ∈ ℝ^(L×3)</code>, you must find the optimal proper rotation <em>R</em> ∈ <em>SO</em>(3) minimizing squared error via SVD (the <strong>Kabsch algorithm</strong>):</p>
{_code('''
import numpy as np

def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Optimal SE(3)-aligned C-alpha RMSD (in Angstroms) between P and Q: [L, 3]."""
    P_c = P - P.mean(axis=0, keepdims=True)
    Q_c = Q - Q.mean(axis=0, keepdims=True)
    H = P_c.T @ Q_c                       # 3x3 cross-covariance matrix
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])            # enforce det(R) = +1 (no mirror reflection!)
    R = Vt.T @ D @ U.T
    P_aligned = P_c @ R.T
    return float(np.sqrt(np.mean(np.sum((P_aligned - Q_c) ** 2, axis=-1))))
''', "PYTHON")}
<p><strong>RMSD vs. TM-score:</strong> RMSD is sensitive to a single floppy tail (a 10-residue disordered loop can blow RMSD from 1.2 Å to 7 Å even when the core fold is exact). <strong>TM-score</strong> weights short distances nonlinearly and normalizes by sequence length, making <code>TM-score &gt; 0.5</code> a reliable threshold for identical global fold topology.</p>
""",
        )
    )

    pages.append(
        _page(
            29,
            "Ch. 6 · Recycling, Multi-Chain Complexes & Scaling",
            """
<h2>6.9 Iterative Recycling: Free Depth Without Extra Parameters</h2>
<p><strong>Recycling</strong> feeds the folding trunk's output representations (<strong>s</strong>, <strong>z</strong>) plus a binned Cβ pairwise distogram from the predicted 3D coordinates back into Evoformer block 0 for <em>R</em> = 3–4 iterative passes (stopping gradients on earlier passes during training). Conceptually, recycling turns a 48-layer network into an unrolled 192-layer iterative geometric solver—dramatically sharpening domain-packing accuracy with zero extra weights.</p>
<h2>6.10 Folding Multi-Chain Complexes (Binders, Dimers &amp; Antibodies)</h2>
<p>How do single-chain folding models predict multi-chain complexes?</p>
<ul>
  <li><strong>Chain-break offset trick:</strong> Concatenate chains with a large jump in residue index (e.g., +200 or +512 between chain A and chain B) so relative-position embeddings treat the two chains as unbonded separate polymers while still allowing full cross-chain attention!</li>
  <li><strong>Paired MSAs (for evolutionary complexes):</strong> When folding two naturally interacting proteins, pairing orthologs from the same species lets co-variation signals reveal the binding interface.</li>
  <li><strong>Warning on de novo / antibody complexes:</strong> Antibodies against novel antigens have <em>no</em> co-evolutionary signal across species, which is why predicting antibody–antigen docking remains noticeably harder than folding single-domain bacterial enzymes.</li>
</ul>
<h2>6.11 Compute &amp; Memory Scaling Realities</h2>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Protein Length <em>L</em></th><th>Pair Tensor <em>L</em>²</th><th>Triangle Ops <em>L</em>³</th><th>Practical Engineering Guidance</th></tr></thead>
  <tbody>
    <tr><td><code>100 – 300 aa</code></td><td>10⁴ – 9×10⁴</td><td>Fast (~1–5 s)</td><td>Runs smoothly on single consumer GPU (8–16 GB VRAM)</td></tr>
    <tr><td><code>400 – 700 aa</code></td><td>1.6×10⁵ – 5×10⁵</td><td>Moderate (~10–40 s)</td><td>Use <code>bfloat16</code>/<code>float16</code> mixed precision &amp; attention chunking</td></tr>
    <tr><td><code>1,000+ aa</code></td><td>&gt;10⁶ pairs</td><td>Heavy (OOM risk)</td><td>Chunk triangular axial ops along batch/row dims or split into structural domains</td></tr>
  </tbody>
</table>
<p><strong>Watch out for static-structure bias:</strong> Many proteins adopt multiple functional states (open vs. closed enzymes, active vs. inactive kinases). A single static prediction gives one low-energy snapshot; MSA subsampling or generative conformational ensembles are needed to sample alternate states.</p>
""",
        )
    )

    # ======================================================================
    # CHAPTER 7: PAGES 30–34 (INVERSE FOLDING & DE NOVO DESIGN)
    # ======================================================================
    pages.append(
        _page(
            30,
            "Ch. 7 · Inverse Folding & De Novo Protein Design",
            f"""
{_ch_banner(7, "PART III · 3D GEOMETRY, DESIGN & MOLECULES", "Inverse Folding, Ligand-Aware Pockets & De Novo Design", "Flipping the folding problem around: generating new amino acid sequences that fold onto target 3D backbones, bind small molecules, or scaffold brand-new geometries.")}
<h2>7.1 Formulating Inverse Folding</h2>
<p>Forward folding asks: <em>"Given a sequence, what 3D shape does it fold into?"</em> <strong>Inverse folding</strong> asks the reverse: <em>"Given a desired 3D backbone geometry (and optionally a bound target protein, DNA strand, metal ion, or drug substrate), which amino acid sequences will fold tightly into that exact shape?"</em></p>
<div class="formula-box">Inverse Folding Objective: &nbsp; Sample &nbsp; <em>x</em> ∼ <em>p<sub>θ</sub></em>(<em>x</em><sub>1..<em>L</em></sub> | <strong>X</strong><sub>backbone</sub>, <strong>X</strong><sub>ligand</sub>, fixed_mask)</div>
<p>Crucially, inverse folding is <strong>one-to-many</strong>: dozens of wildly different sequences (sharing only 25–40% sequence identity with the native protein!) can fold to the exact same 3D backbone with even higher thermal stability and solubility than nature.</p>
{_svg_wrap(_svg_inverse_folding(), "Figure 7.1 — The modern generative protein design loop: inverse-fold sequences onto a target backbone, then re-fold in silico to verify self-consistency.")}
""",
        )
    )

    pages.append(
        _page(
            31,
            "Ch. 7 · 3D Graph Message Passing (ProteinMPNN Paradigm)",
            """
<h2>7.2 How ProteinMPNN Achieves High Recovery in Milliseconds</h2>
<p>Modern inverse-folding models (exemplified by <strong>ProteinMPNN</strong> and <strong>ESM-IF</strong>) convert a 3D protein backbone into a sparse <strong><em>k</em>-nearest-neighbor graph</strong> (typically <em>k</em> = 48 spatial neighbors per residue by Cα distance):</p>
<ul>
  <li><strong>Purely <em>E</em>(3)-invariant edge features:</strong> For every directed edge (<em>i → j</em>), compute 25 pairwise Euclidean distances between all 5×5 combinations of <code>{N, Cα, C, O, virtual Cβ}</code>, expanded through Gaussian Radial Basis Functions (RBFs), plus clipped relative sequence separation and a same-chain indicator.</li>
  <li><strong>Virtual Cβ placement:</strong> Even before any side chain is known, the tetrahedral geometry of <code>(N, Cα, C)</code> determines the exact direction the side chain will point—encoding whether two residues face <em>toward</em> each other or away!</li>
  <li><strong>Backbone noise augmentation during training:</strong> Adding ~0.1–0.2 Å Gaussian jitter to crystal coordinates prevents the model from memorizing exact experimental bond-length artifacts and makes it far more robust on imperfectly diffused de novo backbones.</li>
</ul>
<h2>7.3 Randomized Autoregressive Decoding &amp; Design Constraints</h2>
<p>Unlike text LMs that decode strictly left-to-right, protein residues interact across long spatial loops. ProteinMPNN samples a <strong>random decoding permutation</strong> at every step and attends causally in that spatial order. This unlocks powerful engineering controls natively at inference time:</p>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Design Control</th><th>Mechanism</th><th>Real-World Use Case</th></tr></thead>
  <tbody>
    <tr><td><strong>Fixed positions</strong></td><td>Decode fixed residues first with ground-truth tokens clamped</td><td>Keep catalytic triad or epitope motif 100% intact while redesigning the scaffold</td></tr>
    <tr><td><strong>Amino acid bias / omission</strong></td><td>Add −∞ or per-AA bias to logits (e.g., omit <code>C</code>)</td><td>Remove unpaired Cysteines (aggregation) or boost surface solubility (SolubleMPNN)</td></tr>
    <tr><td><strong>Tied / symmetric positions</strong></td><td>Sum logits across symmetry-equivalent chains before sampling</td><td>Design homodimers, cyclic oligomers, and viral-like symmetric nanocages</td></tr>
    <tr><td><strong>Multi-chain conditioning</strong></td><td>Keep target chain fixed while decoding binder chain</td><td>Optimize protein–protein binder interfaces with 10–100× higher experimental success</td></tr>
  </tbody>
</table>
""",
        )
    )

    pages.append(
        _page(
            32,
            "Ch. 7 · Ligand-Aware All-Atom Design (LigandMPNN Paradigm)",
            f"""
<h2>7.4 Why Backbone-Only Inverse Folding Fails on Enzymes</h2>
<p>Standard ProteinMPNN sees <em>only</em> protein backbone atoms—it is completely blind to small-molecule substrates, cofactors (<code>ATP</code>, <code>NADP</code>, <code>heme</code>), DNA/RNA helices, and catalytic metal ions (<code>Zn²⁺</code>, <code>Mg²⁺</code>, <code>Fe²⁺</code>). If you ask a backbone-only model to redesign a zinc metalloenzyme, it happily packs bulky hydrophobic tryptophans straight through the empty space where the zinc ion and substrate belong!</p>
<h2>7.5 Conditioning Every Residue on Explicit Atomic Context</h2>
<p><strong>LigandMPNN</strong> (Dauparas et al., 2025) extends message-passing inverse folding by giving every protein residue <em>i</em> explicit awareness of its <strong><em>M</em> = 25 nearest non-polymer atoms</strong>:</p>
<ul>
  <li><strong>Periodic-table element features:</strong> Encodes atomic number <em>Z</em>, periodic group, and period—so the model generalizes across chemically analogous ions (e.g., Zn²⁺, Mg²⁺, Co²⁺) and halogen/heteroatom substitutions.</li>
  <li><strong>Local-frame geometric orientation:</strong> Computes both backbone-to-ligand distance RBFs and 3D unit vectors projected into residue <em>i</em>'s local <code>(N, Cα, C)</code> coordinate frame—capturing exact directional hydrogen bonds, π-stacking planes, and octahedral metal coordination geometry.</li>
  <li><strong>Context message-passing layers:</strong> Alternate protein–protein graph layers with protein–ligand and ligand–ligand attention layers before autoregressive sequence decoding and side-chain rotamer packing.</li>
</ul>
{_callout("tip", "Side-Chain Packing Verification", "Designing a binding pocket sequence is only half the story: always inspect the packed side-chain 3D rotamers around the ligand (e.g., H-bond distance 2.7–3.3 Å, metal coordination 2.0–2.4 Å, zero steric clashes &lt; 2.2 Å) before ordering genes.")}
<h2>7.6 Soluble &amp; Membrane-Aware Variants</h2>
<p>Training inverse-folding weights specifically on <strong>soluble cytoplasmic proteins</strong> (excluding transmembrane helices) biases surface designs away from sticky hydrophobic patches—dramatically improving <em>E. coli</em> soluble expression yields, often turning &lt;5% wet-lab expression success into &gt;50%.</p>
""",
        )
    )

    pages.append(
        _page(
            33,
            "Ch. 7 · De Novo SE(3) Frame Diffusion & Flow Matching",
            """
<h2>7.7 Generating Brand-New Protein Backbones from Scratch</h2>
<p>What if no natural protein in the PDB has the 3D shape you need—for instance, you want to build a brand-new miniprotein binder against a cancer receptor, or position three catalytic residues at an exact quantum-mechanics transition-state geometry? That requires <strong>de novo backbone generation</strong> (RFdiffusion, FrameDiff, FrameFlow, Chroma, Proteina).</p>
<h2>7.8 How <em>SE</em>(3) Frame Diffusion / Flow Matching Works</h2>
<p>Instead of diffusing unstructured atom clouds, backbone generative models diffuse directly over the product manifold of rigid residue frames <em>T<sub>i</sub></em> = (<em>R<sub>i</sub></em>, <strong>t</strong><sub><em>i</em></sub>) ∈ <em>SE</em>(3)<sup><em>L</em></sup>:</p>
<ul>
  <li><strong>Translation process in ℝ³:</strong> Standard Gaussian diffusion or linear flow matching moves Cα positions <strong>t</strong><sub><em>t</em></sub> smoothly between structured coordinates <strong>t</strong><sub>0</sub> and isotropic 3D noise 𝒩(<strong>0</strong>, <em>I</em>).</li>
  <li><strong>Rotation process on <em>SO</em>(3):</strong> Because rotations live on a curved Lie group (not flat Euclidean space!), models use the <strong>IGSO(3)</strong> (Isotropic Gaussian on <em>SO</em>(3)) distribution or geodesic interpolation on <em>SO</em>(3) between <em>R</em><sub>0</sub> and uniform random rotations.</li>
  <li><strong>Denoising network:</strong> An <em>SE</em>(3)-equivariant trunk (IPA or pretrained folding weights fine-tuned as a denoiser) predicts clean frames (<em>R̂</em><sub>0</sub>, <strong>t̂</strong><sub>0</sub>) from noisy frames at time <em>t</em>, often using <em>self-conditioning</em> (feeding the previous step's clean prediction back in).</li>
</ul>
<h2>7.9 Conditioning Mechanisms for Practical Design</h2>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Task</th><th>Conditioning Input</th><th>Example Application</th></tr></thead>
  <tbody>
    <tr><td><strong>Unconditional Generation</strong></td><td>Target chain length <em>L</em></td><td>Novel hyper-stable folds &amp; scaffold libraries</td></tr>
    <tr><td><strong>Motif Scaffolding</strong></td><td>Clamped native frames (<em>R</em><sub>0</sub>, <strong>t</strong><sub>0</sub>) on functional residues</td><td>Immunogen vaccines &amp; catalytic active-site scaffolding</td></tr>
    <tr><td><strong>Target-Conditioned Binder</strong></td><td>Fixed target surface + "hotspot" residue mask</td><td>De novo therapeutic binders (IL-7R, PD-L1, toxins)</td></tr>
    <tr><td><strong>Symmetric Oligomers</strong></td><td>Symmetrize noise &amp; frames (C<sub>n</sub>, D<sub>n</sub>, icosahedral)</td><td>Self-assembling protein cages &amp; multivalent vaccines</td></tr>
  </tbody>
</table>
""",
        )
    )

    pages.append(
        _page(
            34,
            "Ch. 7 · Self-Consistency & In Silico Developability Filtering",
            """
<h2>7.10 The Designability Funnel: Filtering Before Ordering DNA</h2>
<p>Generating 1,000 backbones and 8 inverse-folded sequences per backbone produces 8,000 candidates—far more than a wet lab can test. The industry-standard computational filtering funnel eliminates &gt;95% of non-folding failures in silico:</p>
<ol>
  <li><strong>Self-Consistency Re-Folding (<code>scRMSD</code> / <code>scTM</code>):</strong> Fold every inverse-folded sequence with an orthogonal single-sequence or MSA-free structure predictor (e.g., ESMFold or AlphaFold2 in single-sequence mode) and compute Kabsch Cα-RMSD against the designed backbone. Keep designs with <strong><code>scRMSD &lt; 2.0 Å</code></strong> (and <strong><code>pLDDT &gt; 80</code></strong>).</li>
  <li><strong>Interface Confidence (for Binders):</strong> Re-fold the binder + target complex together. Across published binder campaigns, <strong><code>iPAE &lt; 10 Å</code></strong> and <strong><code>ipTM &gt; 0.80</code></strong> are the strongest computational predictors of experimental binding!</li>
  <li><strong>Sequence Naturalness &amp; Biophysical Developability:</strong>
    <ul>
      <li>Check Protein LM pseudo-log-likelihood (flags unnatural surface motifs).</li>
      <li>Screen net charge and isoelectric point (pI far from buffer pH improves solubility).</li>
      <li>Flag aggregation-prone hydrophobic surface patches, unpaired Cysteines, and N-glycosylation motifs (<code>N-X-S/T</code>) in therapeutic antibodies.</li>
    </ul>
  </li>
</ol>
<h2>7.11 Typical Wet-Lab Funnel Yield</h2>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Stage</th><th>Typical Volume</th><th>Primary Gate</th></tr></thead>
  <tbody>
    <tr><td>1. Backbone generation (Diffusion / Flow)</td><td>500 – 5,000 backbones</td><td>Secondary-structure diversity, no clashes</td></tr>
    <tr><td>2. Inverse folding (ProteinMPNN / LigandMPNN)</td><td>4,000 – 40,000 seqs</td><td>Low sequence entropy / perplexity</td></tr>
    <tr><td>3. Re-folding &amp; interface validation</td><td>200 – 1,000 passing</td><td><code>scRMSD &lt; 2 Å</code>, <code>pLDDT &gt; 80</code>, <code>iPAE &lt; 10 Å</code></td></tr>
    <tr><td>4. Developability &amp; diversity clustering</td><td>24 – 96 ordered genes</td><td>Cluster seqs + check solubility / synthesis</td></tr>
  </tbody>
</table>
""",
        )
    )

    # ======================================================================
    # CHAPTER 8: PAGES 35–38 (SMALL-MOLECULE ML & EQUIVARIANT GNNS)
    # ======================================================================
    pages.append(
        _page(
            35,
            "Ch. 8 · Small-Molecule ML & Equivariant GNNs",
            f"""
{_ch_banner(8, "PART III · 3D GEOMETRY, DESIGN & MOLECULES", "Small-Molecule ML, Equivariant GNNs & Medicinal Chemistry", "From SMILES transformers and 2D fingerprints to E(3)-equivariant 3D graph neural networks and the medicinal-chemistry filters that separate drugs from assay artifacts.")}
<h2>8.1 Four Paradigms of Molecular Machine Learning</h2>
<p>Small-molecule drug discovery spans a wide spectrum of tasks—from fast 2D ADMET screening over 10 million catalog compounds to sub-kcal/mol quantum energy and 3D protein-pocket docking. No single architecture dominates every regime:</p>
<ul>
  <li><strong>Fingerprints + Tree/Linear Models (ECFP4 + XGBoost/RF):</strong> Still shockingly competitive on small (&lt;2,000 compounds) tabular ADMET datasets and fast scaffold similarity searches. Always include as your first baseline!</li>
  <li><strong>Chemical Language Models (ChemBERTa, MolFormer):</strong> Pretrained via masked language modeling or multi-task regression on 10M–1B SMILES strings (ZINC, PubChem); strong transfer when labeled data is scarce.</li>
  <li><strong>2D Message-Passing GNNs (MPNN, Chemprop/D-MPNN, GIN):</strong> Operate directly on molecular graphs (atoms = nodes, bonds = edges), avoiding SMILES string-ordering quirks.</li>
  <li><strong>3D Equivariant Geometric GNNs (EGNN, SchNet, PaiNN, NequIP, MACE):</strong> Process exact 3D atomic coordinates for quantum energies, forces, conformer generation, and 3D structure-based binding.</li>
</ul>
{_svg_wrap(_svg_e3_symmetry(), "Figure 8.1 — Physical symmetry constraints: scalar molecular properties must be E(3)-invariant while 3D forces and coordinates must be E(3)-equivariant.")}
""",
        )
    )

    pages.append(
        _page(
            36,
            "Ch. 8 · Fingerprints, Tanimoto Similarity & 2D GNNs",
            f"""
<h2>8.2 Morgan / ECFP Fingerprints &amp; Activity Cliffs</h2>
<p><strong>Extended-Connectivity Fingerprints (ECFP4 / Morgan radius-2)</strong> hash every atom's circular neighborhood up to 2 bonds away into a fixed binary bit vector (typically 1,024 or 2,048 bits). Pairwise chemical similarity between two molecules is measured by the <strong>Tanimoto (Jaccard) coefficient</strong>:</p>
<div class="formula-box">Tanimoto(<em>a</em>, <em>b</em>) = |<em>a</em> ∩ <em>b</em>| / |<em>a</em> ∪ <em>b</em>| &nbsp;&nbsp;∈ [0, 1]</div>
{_code('''
import numpy as np

def tanimoto_matrix(fps: np.ndarray) -> np.ndarray:
    """Pairwise Tanimoto similarity for binary fingerprints: fps [N, B] -> [N, N]."""
    X = (fps > 0).astype(np.float32)
    inter = X @ X.T
    bits = X.sum(axis=1, keepdims=True)
    union = bits + bits.T - inter
    return inter / np.maximum(union, 1e-8)
''', "PYTHON")}
<p><strong>The Activity Cliff Problem:</strong> Two molecules with Tanimoto similarity &gt; 0.85 (differing by a single methyl group—a "magic methyl") can differ in binding potency by <strong>100× to 1,000×</strong>! Because smooth embeddings naturally place similar graphs close together, standard MSE metrics often hide catastrophic errors on activity cliffs. Always evaluate specifically on matched molecular pairs (MMPs) and scaffold splits.</p>
<h2>8.3 How 2D Molecular Message Passing Works</h2>
<p>A 2D Molecular GNN initializes node features <strong>h</strong><sub><em>v</em></sub><sup>(0)</sup> (atomic number, degree, formal charge, hybridization, aromaticity, H-count) and edge features <strong>e</strong><sub><em>uv</em></sub> (bond order, conjugated, in-ring, stereo), then iterates <em>T</em> = 3–6 message-passing layers:</p>
<ul>
  <li><strong>Message aggregation:</strong> Each atom gathers nonlinear messages from its bonded neighbors: <code>m_v = Σ<sub>u∈N(v)</sub> M(h_v, h_u, e_uv)</code>.</li>
  <li><strong>Directed-Edge MPNN (Chemprop / D-MPNN):</strong> Passes messages along <em>directed bonds</em> (avoiding immediate backtrack tottering <code>u→v→u</code>), consistently outperforming vanilla node-MPNNs on ADMET benchmarks.</li>
  <li><strong>Graph readout:</strong> Sum or attention pooling over all atoms yields a permutation-invariant molecular vector (sum pooling preserves molecular size/mass better than mean pooling for extensive properties!).</li>
</ul>
""",
        )
    )

    pages.append(
        _page(
            37,
            "Ch. 8 · 3D Equivariant Molecular GNNs (EGNN & SchNet)",
            """
<h2>8.4 3D Geometric Molecular Networks</h2>
<p>2D graphs cannot distinguish stereoisomers cleanly, capture steric clashes, or compute quantum mechanical energies that depend on exact inter-atomic distances (e.g., 1/<em>r</em> electrostatics and 1/<em>r</em>⁶ dispersion). 3D geometric GNNs build edges using a radial distance cutoff (e.g., 5–6 Å) and enforce physical symmetry directly inside each layer:</p>
<ul>
  <li><strong>SchNet (Continuous-Filter Invariant GNN):</strong> Expands inter-atomic distances <code>d_ij = ‖x_i − x_j‖</code> via Gaussian RBFs to generate continuous convolutional filters. Strictly <em>E</em>(3)-invariant; ideal for predicting scalar energies (QM9, molecular dynamics potentials) and computing exact conservative forces via automatic differentiation <code>F_i = −∂E / ∂x_i</code>.</li>
  <li><strong>EGNN (<em>E</em>(<em>n</em>)-Equivariant Graph Neural Network):</strong> Updates both invariant node embeddings <strong>h</strong><sub><em>i</em></sub> and equivariant 3D coordinates <strong>x</strong><sub><em>i</em></sub> using only scalar pairwise squared distances <code>‖x_i − x_j‖²</code> and directional difference vectors:</li>
</ul>
<div class="formula-box"><strong>m</strong><sub><em>ij</em></sub> = φ<sub><em>e</em></sub>(<strong>h</strong><sub><em>i</em></sub>, <strong>h</strong><sub><em>j</em></sub>, ‖<strong>x</strong><sub><em>i</em></sub> − <strong>x</strong><sub><em>j</em></sub>‖², <strong>e</strong><sub><em>ij</em></sub>) &nbsp;&nbsp;→&nbsp;&nbsp; <strong>x</strong><sub><em>i</em></sub><sup>(<em>l</em>+1)</sup> = <strong>x</strong><sub><em>i</em></sub><sup>(<em>l</em>)</sup> + Σ<sub><em>j</em>≠<em>i</em></sub> (<strong>x</strong><sub><em>i</em></sub><sup>(<em>l</em>)</sup> − <strong>x</strong><sub><em>j</em></sub><sup>(<em>l</em>)</sup>) / (<em>d<sub>ij</sub></em> + ε) · φ<sub><em>x</em></sub>(<strong>m</strong><sub><em>ij</em></sub>)</div>
<ul>
  <li><strong>Higher-Order Spherical Tensor GNNs (NequIP, MACE, Equiformer):</strong> Represent angular 3-body and 4-body geometry with spherical harmonics <em>Y<sub>lm</sub></em> and Clebsch–Gordan tensor products—achieving state-of-the-art quantum force-field accuracy with 100× fewer training samples.</li>
</ul>
<h2>8.5 Practical Traps in 3D Molecular ML</h2>
<ul>
  <li><strong>Conformer mismatch:</strong> A flexible drug has dozens of low-energy 3D conformers in solution, and its <em>bioactive</em> bound conformation inside a protein pocket is rarely its lowest-energy vacuum conformer. Using a single noisy RDKit ETKDG 3D conformer can actually perform <em>worse</em> than a clean 2D GNN on ADMET tasks!</li>
  <li><strong>Chiral reflection blindness:</strong> Pure distance-only models (SchNet, vanilla EGNN) are invariant to mirror reflections <em>O</em>(3), meaning they assign identical outputs to left- and right-handed enantiomers unless signed torsion / cross-product features are included.</li>
  <li><strong>Physical docking validity (PoseBusters):</strong> Always check generated 3D poses for unphysical bond lengths, ring planarity, internal steric clashes, and protein-pocket overlaps—many early ML docking models scored high RMSD while generating chemically impossible distorted rings!</li>
</ul>
""",
        )
    )

    pages.append(
        _page(
            38,
            "Ch. 8 · Medicinal Chemistry Gates & Multi-Objective ADMET",
            """
<h2>8.6 Why Potency Alone Never Makes a Drug</h2>
<p>A molecule with 1 nM potency against a target enzyme fails in clinical development 99% of the time if it cannot dissolve in water, cannot cross cell membranes, is rapidly shredded by liver CYP450 enzymes, triggers cardiac hERG channel toxicity, or reacts non-specifically with every assay protein in sight. Real drug discovery is <strong>Multi-Parameter Optimization (MPO)</strong> across potency + <strong>ADMET</strong> (Absorption, Distribution, Metabolism, Excretion, Toxicity).</p>
<h2>8.7 Essential Medicinal Chemistry Filters for ML Pipelines</h2>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Filter / Score</th><th>Rule / Target Range</th><th>What It Catches</th></tr></thead>
  <tbody>
    <tr><td><strong>Lipinski Rule of 5</strong></td><td>MW ≤ 500 Da, LogP ≤ 5, HBD ≤ 5, HBA ≤ 10</td><td>Oral bioavailability &amp; passive membrane permeability</td></tr>
    <tr><td><strong>QED</strong></td><td>0.0 – 1.0 (target <strong>&gt; 0.55–0.70</strong>)</td><td>Smooth continuous composite drug-likeness score</td></tr>
    <tr><td><strong>TPSA</strong></td><td>&lt; 140 Å² (oral) · &lt; 90 Å² (CNS / brain)</td><td>Polar surface area governing gut &amp; blood–brain barrier crossing</td></tr>
    <tr><td><strong>PAINS / Brenk Alerts</strong></td><td>0 structural alerts preferred</td><td>Reactive covalent warheads, redox cyclers, fluorescent assay-interference false positives</td></tr>
    <tr><td><strong>SA Score</strong></td><td>1 (easy) – 10 (hard); target <strong>&lt; 4.5</strong></td><td>Synthetic accessibility — stops generative models inventing impossible bridged rings</td></tr>
  </tbody>
</table>
<h2>8.8 Common Failure Modes of Generative Drug Models</h2>
<ul>
  <li><strong>Reward hacking on docking scores:</strong> Optimizing AutoDock Vina or a surrogate score directly causes generative models to spit out giant, greasy, multi-ring molecules (high MW, high LogP) that score well artificially via non-specific hydrophobic contacts.</li>
  <li><strong>Synthesizability gap:</strong> Unconstrained atom-by-atom 3D generation frequently invents strained, unstable molecules that no chemist can synthesize in &lt;15 steps. Reaction-based / building-block-aware synthesis trees (e.g., Enamine REAL combinatorial spaces) dramatically improve real wet-lab orderability.</li>
</ul>
""",
        )
    )

    # ======================================================================
    # CHAPTER 9: PAGES 39–42 (SINGLE-CELL OMICS FOUNDATION MODELS)
    # ======================================================================
    pages.append(
        _page(
            39,
            "Ch. 9 · Single-Cell Omics Foundation Models",
            f"""
{_ch_banner(9, "PART IV · SINGLE-CELL, ADAPTATION & WET-LAB DBTL", "Single-Cell Omics & Perturbation Foundation Models", "How transformers trained on tens of millions of human cells model gene-regulatory networks, batch-invariant cell states, and CRISPR genetic perturbations.")}
<h2>9.1 From Bulk Tissue Averages to Single-Cell Resolution</h2>
<p>Traditional bulk RNA sequencing grinds up millions of cells into a single smoothie—averaging tumor cells, infiltrating T-cells, macrophages, and healthy fibroblasts into one noisy vector. <strong>Single-cell RNA-seq (scRNA-seq)</strong> resolves the exact transcriptional program of each individual cell, enabling ML models to map cell differentiation trajectories, discover rare disease cell states, and predict how a cell responds to a drug or CRISPR gene knockout.</p>
<p>Public atlases such as <strong>CELLxGENE Census</strong> now contain <strong>50M–100M+ profiled human and mouse cells</strong> across every major organ, sparking a wave of single-cell foundation models (Geneformer, scGPT, scFoundation, UCE, STATE).</p>
{_svg_wrap(_svg_single_cell(), "Figure 9.1 — Converting sparse single-cell UMI matrices into gene-token sequences for masked transformer pretraining and perturbation tasks.")}
""",
        )
    )

    pages.append(
        _page(
            40,
            "Ch. 9 · Rank-Value Encoding vs. Expression Value Binning",
            f"""
<h2>9.2 Two Core Designs for Tokenizing a Cell</h2>
<p>Unlike DNA or protein strings, genes in a cell have <strong>no natural 1D sequential order</strong>—a cell is an unordered set of <code>(gene_id, expression_level)</code> pairs. Single-cell foundation models convert that set into transformer tokens in two distinct ways:</p>
<table class="data-tbl">
  <thead><tr><th>Design</th><th>Representative Model</th><th>How Expression Is Encoded</th><th>Strengths &amp; Tradeoffs</th></tr></thead>
  <tbody>
    <tr><td><strong>Rank-Value Encoding</strong></td><td>Geneformer</td><td>Divide each gene's count by its corpus-wide median expression, then sort non-zero genes from highest to lowest rank (truncating at 2,048 or 4,096 tokens)</td><td>Naturally robust to technical sequencing-depth and batch scaling; discards exact relative magnitude gaps between adjacent ranks</td></tr>
    <tr><td><strong>Value-Binned Tokens</strong></td><td>scGPT</td><td>Discretize each cell's non-zero log-expression into <em>B</em> = 51 quantile bins; token input = <code>Emb(gene_id) + Emb(bin_id)</code> (no positional embedding!)</td><td>Preserves continuous expression amplitude &amp; enables generative expression prediction; requires careful bin calibration across assays</td></tr>
  </tbody>
</table>
{_code('''
import numpy as np

def rank_value_encode_cell(counts: np.ndarray, gene_medians: np.ndarray, max_len: int = 2048) -> np.ndarray:
    """
    Geneformer-style rank-value encoding for one cell.
    Promotes genes that are unusually active in THIS cell compared to typical cells.
    """
    nz = np.flatnonzero(counts > 0)
    # Normalize library depth, then divide by corpus non-zero median per gene
    rel_expr = (counts[nz] / max(counts.sum(), 1.0) * 1e4) / np.maximum(gene_medians[nz], 1e-6)
    order = nz[np.argsort(rel_expr)[::-1]]
    return order[:max_len]
''', "PYTHON")}
<h2>9.3 Why Corpus-Median Normalization Matters</h2>
<p>Housekeeping genes (ribosomal and cytoskeletal proteins) are expressed at massive levels in <em>every</em> cell. Sorting raw counts would fill the top 300 positions of every cell with identical housekeeping genes. Dividing by each gene's corpus-wide median pushes <strong>cell-type-specific transcription factors and signaling receptors</strong> to the top of the sequence—giving attention heads maximum biological signal.</p>
""",
        )
    )

    pages.append(
        _page(
            41,
            "Ch. 9 · Core Single-Cell Downstream Tasks",
            """
<h2>9.4 Four High-Value Applications of Single-Cell Models</h2>
<ol>
  <li><strong>Zero-Shot &amp; Fine-Tuned Cell-Type Annotation:</strong> Transferring expert cell-type labels (e.g., CD4+ memory T-cell vs. exhausted CD8+ T-cell) from reference atlases onto newly sequenced clinical biopsy samples.</li>
  <li><strong>Multi-Study Batch Integration:</strong> Embedding cells from different hospitals, sequencing platforms (10x Chromium v2/v3, Smart-seq2), and donors into a unified latent space where biological cell types align while technical lab batch effects vanish (evaluated via <strong>scIB</strong> bio-conservation vs. batch-correction scores).</li>
  <li><strong>In Silico Gene Knockouts (Deletion / Overexpression):</strong> In rank-encoded models, deleting a candidate target gene token (or shifting its rank to #1) and measuring the cosine shift in cell embedding toward a healthy state prioritizes candidate drug targets before wet-lab CRISPR screening.</li>
  <li><strong>Perturb-seq Transcriptional Shift Prediction:</strong> Given an unperturbed control cell state <strong>x</strong><sub>ctrl</sub> and a genetic knockout or small-molecule drug identity <em>p</em>, predict the post-perturbation gene-expression vector <strong>x</strong><sub>ctrl</sub> + Δ<strong>x̂</strong>(<em>p</em>)—including unseen two-gene combinations (<code>A+B</code>) to find synthetic lethality in oncology!</li>
</ol>
<h2>9.5 Extending Beyond RNA: Spatial &amp; Multi-Omic Single-Cell Data</h2>
<p>RNA abundance alone tells only part of the cellular story—mRNA levels correlate only moderately (<em>r</em> ≈ 0.4–0.6) with actual protein levels, and dissociated single-cell prep destroys physical tissue architecture:</p>
<ul>
  <li><strong>CITE-seq &amp; Multiome (ATAC + RNA):</strong> Jointly measure chromatin accessibility (which enhancers are open) or surface proteins alongside RNA inside the exact same cell.</li>
  <li><strong>Spatial Transcriptomics (Visium, Xenium, MERFISH):</strong> Record both gene expression and exact 2D/3D (<em>x, y</em>) tissue coordinates—combining single-cell graphs with spatial neighborhood message passing to study tumor microenvironments.</li>
</ul>
""",
        )
    )

    pages.append(
        _page(
            42,
            "Ch. 9 · Critical Pitfalls & Reality Checks in Single-Cell ML",
            f"""
<h2>9.6 Honest Benchmarks: Where Single-Cell Foundation Models Struggle</h2>
<p>Single-cell foundation models are exciting—and heavily hyped. Independent benchmarking studies (e.g., Kedzierska et al., Boiarsky et al., Ahlmann-Eltze et al.) have exposed critical failure modes every ML engineer should test for immediately:</p>
<ul>
  <li><strong>The "Mean Perturbation" Baseline Trap:</strong> In Perturb-seq benchmarks, simply predicting the <em>average transcriptional shift across all training perturbations</em> (ignoring the identity of the knocked-out gene completely!) often beats complex deep foundation models unless you measure correlation strictly on <strong>differentially expressed (DE) genes</strong> relative to control!</li>
  <li><strong>PCA + scVI Competitiveness:</strong> On standard cell-type clustering and batch integration, classic variational autoencoders (<strong>scVI</strong>) or simple PCA + Harmony frequently match or outperform 50M-parameter zero-shot transformers at 100× lower compute cost.</li>
  <li><strong>Donor &amp; Cell-Cycle Confounding:</strong> If all diseased biopsies come from Hospital A and all healthy controls come from Hospital B, a classifier achieves 99.9% accuracy purely by learning Hospital A's sequencing batch artifact.</li>
</ul>
{_callout("warn", "Mandatory Single-Cell Evaluation Checklist", "1) Always split by <strong>patient/donor</strong> (for clinical tasks) or <strong>unseen target gene</strong> (for perturbation tasks)—never randomly across individual cells!<br/>2) Always compare perturbation predictions against the <strong>training-mean shift</strong> and <strong>linear regression on gene embeddings</strong>.<br/>3) Measure accuracy on <strong>top-20/50 differentially expressed genes</strong> (Pearson Δ on DEGs), not raw correlation across 20,000 unchanged background genes (which trivially exceeds 0.95!).")}
<h2>9.7 When Single-Cell Foundation Models Truly Shine</h2>
<p>Pretrained single-cell models deliver their strongest genuine gains in <strong>cross-dataset transfer</strong> (annotating rare cell states with &lt;50 labeled cells in a new tissue), <strong>unseen gene-network inference</strong> (leveraging co-expression priors learned over 30M+ cells), and <strong>multimodal alignment</strong> linking transcriptomes with genetic variants or chemical perturbations.</p>
""",
        )
    )

    # ======================================================================
    # CHAPTER 10: PAGES 43–45 (LOW-DATA ADAPTATION, LORA & UNCERTAINTY)
    # ======================================================================
    pages.append(
        _page(
            43,
            "Ch. 10 · Low-Data Adaptation & Fine-Tuning",
            f"""
{_ch_banner(10, "PART IV · SINGLE-CELL, ADAPTATION & WET-LAB DBTL", "Low-Data Adaptation, LoRA & Calibrated Uncertainty", "How to adapt billion-parameter biological foundation models reliably on 50 to 2,000 noisy wet-lab labels—and know exactly when your model is guessing.")}
<h2>10.1 The Wet-Lab Low-N Adaptation Ladder</h2>
<p>In almost every real biotech project, you start with a pretrained foundation model (50M–1B+ parameters) and a precious wet-lab assay dataset of <strong>30 to 2,000 measurements</strong>. Blindly unfreezing the whole backbone memorizes assay noise in two epochs and destroys pretrained evolutionary/chemical knowledge. Match your adaptation complexity strictly to dataset size <em>N</em>:</p>
<table class="data-tbl">
  <thead><tr><th>Labeled Dataset Size <em>N</em></th><th>Recommended Strategy</th><th>Why It Wins</th></tr></thead>
  <tbody>
    <tr><td><code>N = 0</code> (Zero-Shot)</td><td>Pretrained PLL / masked marginals / folding confidence</td><td>Zero overfitting; immediate enrichment before any assay data exists</td></tr>
    <tr><td><code>N = 20 – 250</code></td><td>Frozen embeddings + L2 Ridge / GP / small MLP + zero-shot feature</td><td>Combining 1 scalar zero-shot prior + regularized linear probe is shockingly strong</td></tr>
    <tr><td><code>N = 250 – 5,000</code></td><td><strong>LoRA (Low-Rank Adaptation)</strong> on attention projections + task head</td><td>Adapts internal representations (&lt;1% trainable params) without catastrophic forgetting</td></tr>
    <tr><td><code>N &gt; 10,000</code></td><td>Higher-rank LoRA or full fine-tuning with layer-wise LR decay</td><td>Sufficient signal to reshape deep domain features safely</td></tr>
  </tbody>
</table>
{_callout("tip", "The Augmented Zero-Shot Trick (Hsu et al.)", "On small mutagenesis datasets (50–300 points), concatenating the model's <strong>scalar zero-shot log-likelihood score</strong> directly alongside frozen embeddings (or one-hot features) inside a Ridge regression consistently outperforms either pure embeddings or fine-tuning alone!")}
""",
        )
    )

    pages.append(
        _page(
            44,
            "Ch. 10 · Low-Rank Adaptation (LoRA) Mechanics",
            f"""
<h2>10.2 How LoRA Adapts Foundation Models Safely</h2>
<p><strong>Low-Rank Adaptation (LoRA)</strong> freezes every pretrained weight matrix <em>W</em><sub>0</sub> ∈ ℝ<sup><em>d</em><sub>in</sub>×<em>d</em><sub>out</sub></sup> and injects a trainable low-rank residual update parameterized by two thin matrices <em>A</em> and <em>B</em> of rank <em>r</em> ≪ min(<em>d</em><sub>in</sub>, <em>d</em><sub>out</sub>):</p>
<div class="formula-box"><em>W</em> = <em>W</em><sub>0</sub> + (α / <em>r</em>) · <em>A B</em>, &nbsp;&nbsp; <em>A</em> ∈ ℝ<sup><em>d</em><sub>in</sub>×<em>r</em></sup> (random init), &nbsp;&nbsp; <em>B</em> ∈ ℝ<sup><em>r</em>×<em>d</em><sub>out</sub></sup> (zero init)</div>
<p>Because <em>B</em> is initialized to exact zeros, at step 0 the adapted model behaves <em>identically</em> to the pretrained backbone—preserving evolutionary or chemical priors cleanly. After training, <code>(α/r) · AB</code> can be algebraically folded back into <em>W</em><sub>0</sub> for <strong>zero inference latency overhead</strong>, or saved separately as a tiny <strong>1–5 MB adapter artifact</strong> per wet-lab assay!</p>
<h2>10.3 Practical BioML LoRA Hyperparameters</h2>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Hyperparameter</th><th>Recommended BioML Starting Point</th><th>Engineering Rationale</th></tr></thead>
  <tbody>
    <tr><td><strong>Rank <em>r</em></strong></td><td><code>r = 4</code> (small N) to <code>r = 8–16</code> (medium N)</td><td>Lower rank acts as strong implicit regularization against wet-lab noise</td></tr>
    <tr><td><strong>Alpha α</strong></td><td><code>α = 2r</code> (e.g., <code>r=8, α=16</code>)</td><td>Stable update scaling across rank ablations</td></tr>
    <tr><td><strong>Target layers</strong></td><td>Query/Key/Value/Out projections (<code>q, k, v, o</code>)</td><td>Captures most adaptation capacity while keeping &lt;1% of parameters trainable</td></tr>
    <tr><td><strong>Learning rate</strong></td><td><code>1e-4</code> to <code>5e-4</code> with cosine decay &amp; warmup</td><td>LoRA tolerates ~5–10× higher LR than full fine-tuning</td></tr>
    <tr><td><strong>Regularization</strong></td><td>Weight decay <code>0.01–0.1</code>, LoRA dropout <code>0.1</code>, early stop on Spearman ρ</td><td>Prevents memorization on noisy plates; monitor rank correlation, not MSE alone</td></tr>
  </tbody>
</table>
<h2>10.4 Ranking Losses for Noisy Multi-Batch Assays</h2>
<p>When combining assay plates measured on different days with slightly shifted baselines, absolute MSE struggles. Pairing MSE with a <strong>pairwise Bradley–Terry / margin ranking loss</strong> (comparing pairs measured on the same plate) often lifts prospective Spearman ρ substantially.</p>
""",
        )
    )

    pages.append(
        _page(
            45,
            "Ch. 10 · Calibrated Uncertainty Quantification",
            f"""
<h2>10.5 Why Uncertainty Is Mandatory in Scientific Discovery</h2>
<p>In consumer web ML, a slightly wrong ranking barely costs anything. In biotech, synthesizing 96 candidates selected from a hallucinated out-of-distribution region wastes <strong>&#36;30,000 and 4 weeks</strong>. A scientific surrogate must return both a predicted mean <strong>μ(<em>x</em>)</strong> and a calibrated epistemic uncertainty <strong>σ(<em>x</em>)</strong> telling you how far <em>x</em> sits from observed experimental data.</p>
<table class="data-tbl">
  <thead><tr><th>Uncertainty Method</th><th>How It Works</th><th>Practical Tradeoff</th></tr></thead>
  <tbody>
    <tr><td><strong>Deep Ensemble (<em>K</em> = 5–10)</strong></td><td>Train <em>K</em> independent heads/LoRA models (different seeds + bootstrap/CV folds); take mean &amp; std</td><td><strong>Gold standard</strong> in practice: simple, well-calibrated OOD, easy to parallelize</td></tr>
    <tr><td><strong>Gaussian Process (GP)</strong></td><td>Exact Bayesian posterior over frozen embeddings (RBF / Matérn / Tanimoto kernel)</td><td>Closed-form calibrated uncertainty; ideal for <em>N</em> &lt; 5,000; grows <em>O</em>(<em>N</em>³) beyond that</td></tr>
    <tr><td><strong>Evidential / Heteroscedastic</strong></td><td>Predict (μ, log σ²) directly via Gaussian NLL loss</td><td>Captures aleatoric assay noise cleanly; still benefits from ensembling for epistemic uncertainty</td></tr>
    <tr><td><strong>Conformal Prediction</strong></td><td>Use a held-out calibration split to construct distribution-free finite-sample intervals</td><td>Mathematically guaranteed coverage (e.g., 90% intervals) with zero model changes</td></tr>
  </tbody>
</table>
<h2>10.6 Two Kinds of Uncertainty: Aleatoric vs. Epistemic</h2>
<ul>
  <li><strong>Aleatoric uncertainty (irreducible assay noise):</strong> Repeating the exact same variant 3 times on a plate still fluctuates by ±0.2 log units. Collecting more distant data won't eliminate it—only technical replicates do.</li>
  <li><strong>Epistemic uncertainty (model ignorance):</strong> High disagreement across ensemble members because the candidate lies in an unexplored sequence or chemical region. <strong>Active learning targets epistemic uncertainty</strong> to decide where exploring is worth the synthesis budget.</li>
</ul>
{_callout("note", "Always Check Calibration Before Running Active Learning", "Plot predicted σ(<em>x</em>) against actual absolute test error |<em>y</em> − μ(<em>x</em>)| on a grouped validation split. If error does not rise monotonically with σ(<em>x</em>), re-calibrate temperature scaling or switch from MC Dropout to a true Deep Ensemble / GP.")}
""",
        )
    )

    # ======================================================================
    # CHAPTER 11: PAGES 46–48 (CLOSED-LOOP WET-LAB DBTL)
    # ======================================================================
    pages.append(
        _page(
            46,
            "Ch. 11 · Closed-Loop Wet-Lab DBTL Campaigns",
            f"""
{_ch_banner(11, "PART IV · SINGLE-CELL, ADAPTATION & WET-LAB DBTL", "Closed-Loop Wet-Lab Design–Build–Test–Learn (DBTL)", "Orchestrating iterative rounds of generative proposal, surrogate scoring, uncertainty-aware acquisition, and experimental feedback to hit real multi-objective targets.")}
<h2>11.1 From One-Shot Prediction to Iterative Discovery</h2>
<p>Real biological engineering is rarely solved in a single pass. Whether optimizing a thermostable industrial enzyme, affinity-maturing an antibody, or advancing a small-molecule hit to a clinical lead, teams run <strong>3 to 6 iterative Design–Build–Test–Learn (DBTL) rounds</strong>. Each round converts a fixed experimental plate budget (typically 48–384 designs) into both better molecules <em>and</em> richer training data for the next round.</p>
{_svg_wrap(_svg_dbtl_loop(), "Figure 11.1 — Closed-loop DBTL: each wet-lab round narrows uncertainty across the fitness landscape while climbing multi-objective Pareto fronts.")}
<h2>11.2 How Round Strategy Evolves Across a Campaign</h2>
<ul>
  <li><strong>Round 0 / Round 1 (Broad Exploration):</strong> Zero-shot generative priors (PLM likelihoods, inverse folding, or virtual docking) plus wide diversity to map viable regions and avoid dead folds.</li>
  <li><strong>Rounds 2–3 (Balanced Explore–Exploit):</strong> Train calibrated ensemble surrogates on Round 1 assay data; propose combinatorial 2–5 mutation recombinations or scaffold-hopping analogs via UCB/EI.</li>
  <li><strong>Rounds 4+ (Multi-Objective Exploitation):</strong> Tighten developability gates (stability, expression, selectivity, ADMET) and polish Pareto-optimal clinical/industrial lead candidates.</li>
</ul>
""",
        )
    )

    pages.append(
        _page(
            47,
            "Ch. 11 · Acquisition Functions & Multi-Objective Pareto Selection",
            f"""
<h2>11.3 Balancing Exploration and Exploitation</h2>
<p>Given an ensemble surrogate outputting mean μ(<em>x</em>) and epistemic standard deviation σ(<em>x</em>) for 50,000 candidate designs, an <strong>acquisition function</strong> scores which candidates deserve a precious wet-lab well:</p>
<div class="formula-box">Upper Confidence Bound (UCB): &nbsp; α<sub>UCB</sub>(<em>x</em>) = μ(<em>x</em>) + β · σ(<em>x</em>) &nbsp;&nbsp;|&nbsp;&nbsp; Lower Confidence Bound (Risk-Averse): &nbsp; μ(<em>x</em>) − β · σ(<em>x</em>)</div>
<ul>
  <li><strong>UCB (<code>β &gt; 0</code>):</strong> Optimism under uncertainty—rewards high predicted fitness <em>plus</em> high epistemic upside. Use higher β (e.g., 1.0–2.0) in early rounds, lower β (0.0–0.5) in final lead-selection rounds.</li>
  <li><strong>Expected Improvement (EI):</strong> Computes the expected positive gain over the current best observed wet-lab value <em>y</em><sup>*</sup> under 𝒩(μ(<em>x</em>), σ²(<em>x</em>)).</li>
  <li><strong>Thompson Sampling (Batch Native):</strong> For a batch of 96 designs, draw 96 independent posterior function samples (or individual ensemble members) and pick each sample's argmax—yielding automatic batch diversity!</li>
</ul>
<h2>11.4 Multi-Objective Optimization: Non-Dominated Pareto Fronts</h2>
<p>Real campaigns optimize competing objectives simultaneously (e.g., <strong>activity ↑</strong>, <strong>thermostability <em>T<sub>m</sub></em> ↑</strong>, and <strong>expression yield ↑</strong>—or <strong>potency ↑</strong>, <strong>solubility ↑</strong>, and <strong>toxicity ↓</strong>). A candidate <em>A</em> <strong>Pareto-dominates</strong> <em>B</em> if <em>A</em> is at least as good as <em>B</em> on every objective and strictly better on at least one. Selecting candidates on the <strong>Pareto front</strong> (or maximizing <strong>Expected Hypervolume Improvement, EHVI</strong>) avoids brittle hand-tuned scalar weight sums.</p>
{_code('''
import numpy as np

def pareto_front_mask(objectives: np.ndarray) -> np.ndarray:
    """Return boolean mask of non-dominated points (higher is better on all columns)."""
    N = objectives.shape[0]
    is_pareto = np.ones(N, dtype=bool)
    for i in range(N):
        if is_pareto[i]:
            # Point j dominates i if all(j >= i) and any(j > i)
            dominated = np.all(objectives >= objectives[i], axis=1) & np.any(
                objectives > objectives[i], axis=1
            )
            if np.any(dominated):
                is_pareto[i] = False
    return is_pareto
''', "PYTHON")}
""",
        )
    )

    pages.append(
        _page(
            48,
            "Ch. 11 · Batch Diversity & Production DBTL Checklist",
            f"""
<h2>11.5 Why Greedy Top-K Fails for Batch Synthesis</h2>
<p>If you simply pick the top 96 sequences by UCB score, you will almost always order 96 near-identical variants clustered around the exact same 1 or 2 mutations—so if that single hypothesis fails in the wet lab, the <strong>entire 96-well plate fails together!</strong></p>
<p>Always enforce <strong>diversity-aware batch selection</strong>:</p>
<ul>
  <li><strong>Cluster-and-pick / Max-Min Diversity:</strong> Cluster top-scoring candidates (by Hamming/Levenshtein edit distance for proteins, or Tanimoto similarity &lt; 0.65 for small molecules) and cap selections per cluster.</li>
  <li><strong>Portfolio Allocation (The 60 / 30 / 10 Rule):</strong> Reserve ~60% of a plate for high-confidence exploit candidates (strong μ, low σ), ~30% for exploratory upside (high UCB / novel mutation combinations or scaffolds), and ~10% for positive wild-type controls, negative controls, and high-uncertainty calibration probes!</li>
  <li><strong>Always include internal controls on every plate:</strong> Wild-type and prior-round champion controls let you normalize plate-to-plate drift and measure true cumulative progress across rounds.</li>
</ul>
<h2>11.6 End-to-End BioML Production Readiness Checklist</h2>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Stage</th><th>Mandatory Verification Before Shipping</th></tr></thead>
  <tbody>
    <tr><td><strong>1. Data &amp; Formats</strong></td><td>Deduplicated canonical sequences/SMILES; salts stripped; catalytic metals/cofactors preserved; exact log-scale targets</td></tr>
    <tr><td><strong>2. Splits &amp; Baselines</strong></td><td>Homology/scaffold/donor-grouped splits; verified improvement over Ridge/ECFP/zero-shot/mean baselines</td></tr>
    <tr><td><strong>3. Physics &amp; Symmetry</strong></td><td>Unit tests confirming <em>SE</em>(3)/<em>E</em>(3) invariance, reverse-complement consistency, and zero mask-padding leakage</td></tr>
    <tr><td><strong>4. Calibration</strong></td><td>Ensemble σ(<em>x</em>) correlates positively with OOD error on held-out clusters; censored assay bounds handled</td></tr>
    <tr><td><strong>5. Wet-Lab Gates</strong></td><td>Synthesis checks (GC, homopolymers, SA score, PAINS), developability filters, diverse portfolio + plate controls</td></tr>
  </tbody>
</table>
{_callout("tip", "The Golden Rule of BioML Engineering", "Tight feedback loops beat giant models. A clean, calibrated pipeline that turns Round 1 wet-lab measurements into a diverse Round 2 plate in 48 hours will consistently outperform an uncalibrated 10B-parameter model run once in isolation.")}
""",
        )
    )

    # ======================================================================
    # APPENDIX (PAGES 49–50 — ONLY 2 PAGES AT THE END: ECOSYSTEM & BRIEF KERAS-BIO NOTE)
    # ======================================================================
    pages.append(
        _page(
            49,
            "Appendix · Open-Source BioML Datasets & Ecosystem",
            f"""
{_ch_banner("APPENDIX", "ECOSYSTEM & PRACTICAL RESOURCES", "Open-Source BioML Datasets, Benchmarks & Tooling", "Where to get clean public biological data, standard scientific benchmarks, and the open-source libraries used across academia and industry.")}
<h2>A.1 Essential Public Biological Datasets &amp; Benchmarks</h2>
<table class="data-tbl compact-tbl">
  <thead><tr><th>Modality</th><th>Core Databases</th><th>Standard ML Benchmarks</th></tr></thead>
  <tbody>
    <tr><td><strong>Proteins (Seq)</strong></td><td>UniProt / UniRef50, BFD, MGnify, OAS (antibodies)</td><td>ProteinGym (217 DMS assays), FLIP, TAPE, PEER</td></tr>
    <tr><td><strong>3D Structures</strong></td><td>RCSB PDB (mmCIF), AlphaFold DB, ESM Metagenomic Atlas</td><td>CASP14/15/16, CAMEO, CATH 4.2, PDBbind, PoseBusters</td></tr>
    <tr><td><strong>Genomics</strong></td><td>RefSeq, Ensembl, ENCODE, GTEx, ClinVar, gnomAD</td><td>Genomic Benchmarks, BEND, Nucleotide Transformer Tasks</td></tr>
    <tr><td><strong>Small Molecules</strong></td><td>ChEMBL, PubChem, ZINC20, Enamine REAL, QM9, GEOM</td><td>MoleculeNet, Therapeutics Data Commons (TDC), Polaris</td></tr>
    <tr><td><strong>Single-Cell</strong></td><td>CELLxGENE Census, Human Cell Atlas, Replogle / Norman</td><td>scIB (integration), Open Problems in Single-Cell Analysis</td></tr>
  </tbody>
</table>
<h2>A.2 Standard Open-Source Scientific Libraries</h2>
<div class="two-col">
  <div class="mini-card">
    <h3>Data Parsing &amp; Domain Utilities</h3>
    <ul>
      <li><strong>Biopython / Biotite / Gemmi:</strong> FASTA, PDB/mmCIF parsing, alignments, and sequence utilities.</li>
      <li><strong>RDKit:</strong> Standard C++/Python toolkit for SMILES, fingerprints, scaffolds, QED, and 3D conformers.</li>
      <li><strong>Scanpy / AnnData / Muon:</strong> Standard Python stack for single-cell <code>.h5ad</code> preprocessing and QC.</li>
      <li><strong>MMseqs2 / Foldseek:</strong> Ultra-fast sequence and 3D structure clustering for leak-proof splits.</li>
    </ul>
  </div>
  <div class="mini-card">
    <h3>Modeling &amp; Simulation Frameworks</h3>
    <ul>
      <li><strong>PyTorch / Hugging Face:</strong> Largest catalog of individual research checkpoints (ESM, OpenFold, Boltz, ChemBERTa, scGPT).</li>
      <li><strong>JAX / Flax / Equinox:</strong> XLA-compiled TPU/GPU scaling for folding, MD, and equivariant GNNs.</li>
      <li><strong>OpenMM / Rosetta / AutoDock Vina:</strong> Physics-based molecular dynamics, energy minimization, and docking validation.</li>
      <li><strong>Keras 3 (Multi-Backend):</strong> Write one model/pipeline and execute seamlessly on JAX, PyTorch, or TensorFlow.</li>
    </ul>
  </div>
</div>
""",
        )
    )

    pages.append(
        _page(
            50,
            "Appendix · Putting BioML Into Practice",
            f"""
<h2>A.3 Putting These Concepts Into Practice Across Backends</h2>
<p>One practical hurdle when implementing the workflows in this handbook is engineering fragmentation: protein models, genomic models, 3D folding networks, inverse-folding models, molecular GNNs, and single-cell transformers are typically scattered across separate research repositories with conflicting dependency pins and framework lock-in.</p>
<p>If you want to experiment with every modality covered in this guide—<strong>proteins, DNA, 3D folding, inverse folding, small molecules, single-cell omics, LoRA fine-tuning, and DBTL workflows</strong>—using a single consistent API across <strong>JAX, PyTorch, or TensorFlow</strong>, the open-source <strong>Keras-Bio</strong> library (Apache-2.0) provides native multi-backend implementations verified against published checkpoints:</p>
{_code('''
# Optional multi-backend quickstart (runs identically on JAX, PyTorch, or TensorFlow)
# pip install keras-bio
import os
os.environ["KERAS_BACKEND"] = "jax"  # or "torch" / "tensorflow"

from keras_bio.protein.esm2 import ESM2ForMaskedLM, ESMTokenizer

model = ESM2ForMaskedLM(pretrained=True)
tokens = ESMTokenizer()(["MKTVRQERLKSIVRILERSK"])
outputs = model(tokens)
''', "PYTHON")}
<div class="two-col">
  <div class="mini-card">
    <h3>Where to Keep Learning</h3>
    <ul>
      <li><strong>Interactive Guides &amp; Notebooks:</strong> <code>https://anas-rz.github.io/keras-bio/</code></li>
      <li><strong>Source Code (Apache-2.0):</strong> <code>https://github.com/anas-rz/keras-bio</code></li>
      <li><strong>Pretrained Weights Hub:</strong> <code>https://huggingface.co/anasrz</code></li>
    </ul>
  </div>
  <div class="mini-card">
    <h3>Suggested First 3 Projects</h3>
    <ul>
      <li><strong>Week 1:</strong> Reproduce a ProteinGym DMS zero-shot benchmark with Spearman ρ &amp; Top-K enrichment.</li>
      <li><strong>Week 2:</strong> Train an ECFP4 + 2D GNN baseline on a Murcko-scaffold MoleculeNet split.</li>
      <li><strong>Week 3:</strong> Inverse-fold a crystal structure and verify self-consistency (<code>scRMSD &lt; 2 Å</code>).</li>
    </ul>
  </div>
</div>
{_callout("tip", "Closing Thought", "Biology is no longer purely observational—it is becoming an engineering discipline. Ground your models in physical symmetries, validate rigorously against leakage, respect wet-lab realities, and let iterative experimental data guide every round.")}
""",
        )
    )

    assert len(pages) == 50, f"Expected exactly 50 pages, got {len(pages)}"
    full_joined = "\n".join(pages)
    for bad in ("{_ch_banner", "{_callout", "{_code", "{_svg_wrap"):
        assert bad not in full_joined, f"Unexpanded helper tag found in PDF HTML: {bad}"
    # Guardrail: ensure pages 2..48 stay 100% framework-agnostic (no keras-bio pitch!)
    body_2_to_48 = "\n".join(pages[1:48]).lower()
    assert "keras_bio" not in body_2_to_48, "Found keras_bio inside general BioML chapters (pages 2-48)!"
    assert "keras-bio" not in body_2_to_48, "Found keras-bio inside general BioML chapters (pages 2-48)!"
    return pages


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>BioML for Machine Learning Engineers — The 50-Page Field Guide</title>
<style>
  @page {
    size: Letter;
    margin: 0;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #0f172a;
    background: #ffffff;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
  }
  .page {
    width: 8.5in;
    height: 11in;
    padding: 0.56in 0.64in 0.50in 0.64in;
    position: relative;
    display: flex;
    flex-direction: column;
    page-break-after: always;
    break-after: page;
    overflow: hidden;
    background: #ffffff;
  }
  .page:last-child {
    page-break-after: auto;
    break-after: auto;
  }

  /* Cover Page */
  .cover-page {
    background: linear-gradient(145deg, #090e1a 0%, #111c33 55%, #1c1220 100%);
    color: #f8fafc;
    padding: 0.75in 0.75in 0.65in 0.75in;
    justify-content: space-between;
  }
  .cover-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid rgba(148,163,184,0.22);
    padding-bottom: 14px;
  }
  .cover-pill {
    display: inline-block;
    padding: 6px 14px;
    border-radius: 999px;
    background: linear-gradient(90deg, #dc2626, #f97316);
    color: #fff;
    font-family: "JetBrains Mono", monospace;
    font-size: 9pt;
    font-weight: 700;
    letter-spacing: 0.08em;
  }
  .cover-ver {
    font-family: "JetBrains Mono", monospace;
    font-size: 8.8pt;
    color: #94a3b8;
    letter-spacing: 0.08em;
  }
  .cover-main { margin: auto 0; }
  .cover-kicker {
    font-family: "JetBrains Mono", monospace;
    font-size: 10pt;
    font-weight: 700;
    color: #fb923c;
    letter-spacing: 0.13em;
    margin-bottom: 14px;
  }
  .cover-title {
    font-size: 38pt;
    font-weight: 800;
    line-height: 1.08;
    margin: 0 0 18px 0;
    letter-spacing: -0.025em;
    color: #ffffff;
  }
  .cover-sub {
    font-size: 12.6pt;
    line-height: 1.55;
    color: #cbd5e1;
    max-width: 6.5in;
    margin: 0 0 28px 0;
  }
  .cover-stats {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-bottom: 24px;
  }
  .cover-stats > div {
    background: rgba(30,41,59,0.72);
    border: 1px solid rgba(148,163,184,0.25);
    border-top: 3px solid #ef4444;
    border-radius: 10px;
    padding: 12px 10px;
    text-align: center;
  }
  .cover-stats strong {
    display: block;
    font-size: 20pt;
    font-weight: 800;
    color: #f8fafc;
  }
  .cover-stats span {
    font-size: 8.5pt;
    color: #94a3b8;
  }
  .cover-topics {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .cover-topics span {
    font-family: "JetBrains Mono", monospace;
    font-size: 8.5pt;
    padding: 5px 11px;
    border-radius: 6px;
    background: rgba(15,23,42,0.85);
    border: 1px solid rgba(148,163,184,0.28);
    color: #e2e8f0;
  }
  .cover-foot {
    display: flex;
    justify-content: space-between;
    font-size: 8.8pt;
    color: #94a3b8;
    border-top: 1px solid rgba(148,163,184,0.22);
    padding-top: 14px;
    line-height: 1.45;
  }
  .cover-foot strong { color: #f8fafc; }

  /* Running Header / Footer */
  .p-head {
    display: flex;
    justify-content: space-between;
    font-family: "JetBrains Mono", monospace;
    font-size: 7.6pt;
    font-weight: 600;
    color: #64748b;
    letter-spacing: 0.05em;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 7px;
    margin-bottom: 13px;
    flex-shrink: 0;
  }
  .p-body {
    flex: 1;
    overflow: hidden;
  }
  .p-foot {
    display: flex;
    justify-content: space-between;
    font-size: 8pt;
    color: #64748b;
    border-top: 1px solid #e2e8f0;
    padding-top: 7px;
    margin-top: 10px;
    flex-shrink: 0;
  }
  .p-num {
    font-family: "JetBrains Mono", monospace;
    font-weight: 700;
    color: #0f172a;
  }

  /* Chapter Banner */
  .ch-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #f8fafc;
    border-left: 5px solid #dc2626;
    border-radius: 10px;
    padding: 13px 17px;
    margin-bottom: 13px;
  }
  .ch-meta {
    font-family: "JetBrains Mono", monospace;
    font-size: 7.8pt;
    font-weight: 700;
    color: #fb923c;
    letter-spacing: 0.1em;
    margin-bottom: 4px;
  }
  .ch-banner h1 {
    font-size: 17pt;
    line-height: 1.2;
    margin: 0 0 5px 0;
    color: #ffffff;
  }
  .ch-lead {
    font-size: 9.3pt;
    line-height: 1.44;
    color: #cbd5e1;
    margin: 0;
  }

  /* Body Typography */
  h2 {
    font-size: 12.6pt;
    font-weight: 800;
    color: #0f172a;
    margin: 11px 0 6px 0;
    padding-bottom: 3px;
    border-bottom: 1.5px solid #f1f5f9;
  }
  h3 {
    font-size: 10pt;
    font-weight: 700;
    color: #1e293b;
    margin: 0 0 5px 0;
  }
  p {
    font-size: 9.4pt;
    line-height: 1.52;
    color: #1e293b;
    margin: 0 0 8px 0;
  }
  ul, ol {
    margin: 4px 0 9px 0;
    padding-left: 18px;
  }
  li {
    font-size: 9.2pt;
    line-height: 1.48;
    color: #1e293b;
    margin-bottom: 4px;
  }
  code {
    font-family: "JetBrains Mono", monospace;
    font-size: 8.2pt;
    background: #f1f5f9;
    color: #b91c1c;
    padding: 1px 4px;
    border-radius: 4px;
  }

  /* Formula Box */
  .formula-box {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 4px solid #0f172a;
    border-radius: 7px;
    padding: 9px 13px;
    margin: 8px 0 10px 0;
    font-family: "JetBrains Mono", monospace;
    font-size: 8.6pt;
    color: #0f172a;
    text-align: center;
    line-height: 1.45;
  }

  /* Code Blocks */
  .code-wrap {
    position: relative;
    background: #0d1117;
    border-radius: 8px;
    padding: 11px 13px 10px 13px;
    margin: 8px 0 10px 0;
    border: 1px solid #1e293b;
  }
  .code-lang {
    position: absolute;
    top: 6px;
    right: 10px;
    font-family: "JetBrains Mono", monospace;
    font-size: 6.8pt;
    color: #64748b;
    letter-spacing: 0.08em;
  }
  .code-wrap pre {
    margin: 0;
    overflow: hidden;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .code-wrap code {
    background: transparent;
    color: #e2e8f0;
    padding: 0;
    font-size: 7.9pt;
    line-height: 1.44;
  }

  /* Tables */
  .data-tbl {
    width: 100%;
    border-collapse: collapse;
    margin: 7px 0 10px 0;
    font-size: 8.6pt;
  }
  .data-tbl th {
    background: #0f172a;
    color: #f8fafc;
    text-align: left;
    padding: 6px 8px;
    font-weight: 700;
    font-size: 8.1pt;
  }
  .data-tbl td {
    padding: 5.5px 8px;
    border-bottom: 1px solid #e2e8f0;
    vertical-align: top;
    line-height: 1.38;
  }
  .data-tbl tr:nth-child(even) td {
    background: #f8fafc;
  }
  .compact-tbl td {
    padding: 4.5px 7px;
    font-size: 8.2pt;
  }

  /* Callouts */
  .callout {
    border-radius: 8px;
    padding: 9px 12px;
    margin: 8px 0 10px 0;
    border-left: 4px solid #3b82f6;
    background: #eff6ff;
  }
  .callout-tip { border-left-color: #10b981; background: #ecfdf5; }
  .callout-warn { border-left-color: #dc2626; background: #fef2f2; }
  .callout-title {
    font-size: 8.8pt;
    font-weight: 800;
    color: #0f172a;
    margin-bottom: 3px;
  }
  .callout-body {
    font-size: 8.6pt;
    line-height: 1.44;
    color: #1e293b;
  }

  /* Diagrams */
  .diagram-box {
    margin: 9px 0 10px 0;
    text-align: center;
  }
  .diagram-box svg {
    display: block;
    width: 100%;
    height: auto;
    border-radius: 10px;
  }
  .fig-cap {
    font-size: 8pt;
    color: #64748b;
    margin-top: 5px;
    font-style: italic;
  }

  /* TOC */
  .toc-grid { margin-top: 6px; }
  .toc-part {
    font-family: "JetBrains Mono", monospace;
    font-size: 8.2pt;
    font-weight: 800;
    color: #dc2626;
    letter-spacing: 0.08em;
    margin: 12px 0 5px 0;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 3px;
  }
  .toc-row {
    display: flex;
    justify-content: space-between;
    font-size: 9.2pt;
    padding: 4.5px 2px;
    border-bottom: 1px dotted #e2e8f0;
    color: #1e293b;
  }
  .toc-row span:last-child {
    font-family: "JetBrains Mono", monospace;
    font-weight: 700;
    color: #475569;
  }

  /* Two-column cards */
  .two-col {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 11px;
    margin: 8px 0;
  }
  .mini-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-top: 3px solid #dc2626;
    border-radius: 8px;
    padding: 9px 11px;
  }
  .mini-card p { font-size: 8.6pt; margin-bottom: 0; }
  .mini-card li { font-size: 8.5pt; margin-bottom: 3px; }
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
