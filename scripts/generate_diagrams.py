#!/usr/bin/env python3
"""Generates crisp, icon-rich custom SVG architecture & workflow diagrams for keras-bio docs.

Produces 21 publication-grade vector SVGs under `docs/assets/diagrams/` with
custom vector icons (DNA helix, protein fold, benzene ring, single cell, 3D
structure, LoRA, Hub cloud, DBTL cycle, silicon chip), crisp layered cards
compatible with every browser and SVG renderer, and zero Mermaid/JS overhead.
"""

from html import escape
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "assets" / "diagrams"

# Domain accent palette: (stroke/text hex, translucent badge fill hex, fill opacity)
PALETTE: Dict[str, Tuple[str, str]] = {
    "red": ("#ef4444", "#ef4444"),
    "orange": ("#f97316", "#f97316"),
    "blue": ("#38bdf8", "#38bdf8"),
    "indigo": ("#818cf8", "#818cf8"),
    "emerald": ("#34d399", "#34d399"),
    "violet": ("#a78bfa", "#a78bfa"),
    "amber": ("#fbbf24", "#fbbf24"),
    "pink": ("#f472b6", "#f472b6"),
    "teal": ("#2dd4bf", "#2dd4bf"),
    "slate": ("#94a3b8", "#94a3b8"),
}

# Crisp 24x24 Lucide-style vector icon paths
ICONS: Dict[str, str] = {
    "dna": (
        '<path d="M7 3c0 5 10 5 10 10s-10 5-10 8"/>'
        '<path d="M17 3c0 5-10 5-10 10s10 5 10 8"/>'
        '<line x1="8.5" y1="6.5" x2="15.5" y2="6.5"/>'
        '<line x1="9" y1="12" x2="15" y2="12"/>'
        '<line x1="8.5" y1="17.5" x2="15.5" y2="17.5"/>'
    ),
    "protein": (
        '<path d="M4 15c2-6 5-9 8-6s4 9 8 2"/>'
        '<circle cx="4" cy="15" r="2"/>'
        '<circle cx="12" cy="9" r="2"/>'
        '<circle cx="20" cy="11" r="2"/>'
    ),
    "molecule": (
        '<polygon points="12,3 19,7 19,15 12,19 5,15 5,7"/>'
        '<line x1="12" y1="7" x2="16" y2="9.3"/>'
        '<line x1="16" y1="13" x2="12" y2="15.3"/>'
        '<line x1="8" y1="13" x2="8" y2="9.3"/>'
        '<circle cx="19" cy="7" r="1.4" fill="currentColor"/>'
        '<circle cx="5" cy="15" r="1.4" fill="currentColor"/>'
    ),
    "structure": (
        '<path d="M12 2.5L20 7v10l-8 4.5L4 17V7l8-4.5z"/>'
        '<polyline points="4,7 12,11.5 20,7"/>'
        '<line x1="12" y1="11.5" x2="12" y2="21.5"/>'
    ),
    "cell": (
        '<circle cx="12" cy="12" r="9"/>'
        '<circle cx="11" cy="11.5" r="3.2"/>'
        '<circle cx="16.5" cy="8.5" r="1.1" fill="currentColor"/>'
        '<circle cx="15.5" cy="16" r="1.1" fill="currentColor"/>'
        '<circle cx="7.5" cy="15.5" r="1.1" fill="currentColor"/>'
    ),
    "layers": (
        '<polygon points="12,3 21,8 12,13 3,8"/>'
        '<polyline points="3,12.5 12,17.5 21,12.5"/>'
        '<polyline points="3,16.5 12,21.5 21,16.5"/>'
    ),
    "hub": (
        '<path d="M6.5 19h11a4.5 4.5 0 0 0 .9-8.9A6 6 0 0 0 6.7 8.5 4 4 0 0 0 6.5 19z"/>'
        '<polyline points="9.5,14 12,11.5 14.5,14"/>'
        '<line x1="12" y1="11.5" x2="12" y2="17"/>'
    ),
    "lora": '<polygon points="13,2 4,14 11,14 10,22 20,10 13,10"/>',
    "dbtl": (
        '<path d="M21 12a9 9 0 0 1-15.3 6.4"/>'
        '<polyline points="5,15 5.5,18.8 9.3,18.3"/>'
        '<path d="M3 12a9 9 0 0 1 15.3-6.4"/>'
        '<polyline points="19,9 18.5,5.2 14.7,5.7"/>'
    ),
    "chip": (
        '<rect x="6" y="6" width="12" height="12" rx="2"/>'
        '<rect x="9.5" y="9.5" width="5" height="5" rx="0.8"/>'
        '<line x1="9" y1="2.5" x2="9" y2="6"/><line x1="15" y1="2.5" x2="15" y2="6"/>'
        '<line x1="9" y1="18" x2="9" y2="21.5"/><line x1="15" y1="18" x2="15" y2="21.5"/>'
        '<line x1="2.5" y1="9" x2="6" y2="9"/><line x1="2.5" y1="15" x2="6" y2="15"/>'
        '<line x1="18" y1="9" x2="21.5" y2="9"/><line x1="18" y1="15" x2="21.5" y2="15"/>'
    ),
    "shield": (
        '<path d="M12 2.5l7.5 3.2v6c0 4.8-3.2 8.7-7.5 9.8-4.3-1.1-7.5-5-7.5-9.8v-6L12 2.5z"/>'
        '<polyline points="8.8,12.2 11,14.4 15.5,9.6"/>'
    ),
    "flask": (
        '<path d="M9.5 3h5"/>'
        '<path d="M10.5 3v5.5L5.2 17.8A2 2 0 0 0 7 20.8h10a2 2 0 0 0 1.8-3l-5.3-9.3V3"/>'
        '<line x1="7.5" y1="15" x2="16.5" y2="15"/>'
    ),
    "sparkles": (
        '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9L12 3z"/>'
        '<path d="M18.5 16l.8 2.2 2.2.8-2.2.8-.8 2.2-.8-2.2-2.2-.8 2.2-.8.8-2.2z"/>'
    ),
    "tokens": (
        '<rect x="3" y="5" width="7" height="5" rx="1.2"/>'
        '<rect x="14" y="5" width="7" height="5" rx="1.2"/>'
        '<rect x="3" y="14" width="7" height="5" rx="1.2"/>'
        '<rect x="14" y="14" width="7" height="5" rx="1.2"/>'
    ),
    "target": (
        '<circle cx="12" cy="12" r="8.5"/>'
        '<circle cx="12" cy="12" r="4.5"/>'
        '<circle cx="12" cy="12" r="1.4" fill="currentColor"/>'
    ),
    "alert": (
        '<path d="M10.3 3.9L2.5 17.5a2 2 0 0 0 1.7 3h15.6a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>'
        '<line x1="12" y1="9" x2="12" y2="13.5"/>'
        '<circle cx="12" cy="17" r="0.9" fill="currentColor"/>'
    ),
    "wave": '<path d="M2.5 12c2-6 4-6 6 0s4 6 6 0 4-6 6 0"/>',
}


def _svg_header(width: int, height: int, title: str, subtitle: str, badge: str = "KERAS-BIO") -> str:
    badge_w = max(92, int(len(badge) * 7.6 + 26))
    title_x = 24 + badge_w + 14
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(title)}">
  <defs>
    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0b1120"/>
      <stop offset="100%" stop-color="#111b2e"/>
    </linearGradient>
    <linearGradient id="brandGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#dc2626"/>
      <stop offset="100%" stop-color="#f97316"/>
    </linearGradient>
    <pattern id="dotGrid" width="24" height="24" patternUnits="userSpaceOnUse">
      <circle cx="2" cy="2" r="0.9" fill="#334155" opacity="0.45"/>
    </pattern>
    <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#64748b"/>
    </marker>
    <marker id="arrowAccent" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#f97316"/>
    </marker>
    <marker id="arrowGreen" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="#34d399"/>
    </marker>
  </defs>
  <style>
    .title {{ font: 700 19px "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #f8fafc; }}
    .subtitle {{ font: 400 12.5px "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #cbd5e1; }}
    .badge {{ font: 700 10.5px "JetBrains Mono", ui-monospace, monospace; fill: #ffffff; letter-spacing: 0.07em; }}
    .sec {{ font: 700 10.5px "JetBrains Mono", ui-monospace, monospace; fill: #cbd5e1; letter-spacing: 0.09em; }}
    .ctitle {{ font: 700 13.5px "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #f8fafc; }}
    .ctitle-sm {{ font: 700 12.5px "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #f8fafc; }}
    .csub {{ font: 400 11.4px "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #cbd5e1; }}
    .mono {{ font: 600 10.5px "JetBrains Mono", ui-monospace, monospace; }}
    .edge-lbl {{ font: 600 10.2px "JetBrains Mono", ui-monospace, monospace; fill: #f1f5f9; }}
  </style>

  <!-- Canvas -->
  <rect x="0" y="0" width="{width}" height="{height}" rx="16" fill="url(#bgGrad)"/>
  <rect x="0" y="0" width="{width}" height="{height}" rx="16" fill="url(#dotGrid)"/>
  <rect x="0.75" y="0.75" width="{width - 1.5}" height="{height - 1.5}" rx="15.5" fill="none" stroke="#1e293b" stroke-width="1.5"/>

  <!-- Top Header Bar -->
  <rect x="24" y="20" width="{badge_w}" height="23" rx="11.5" fill="url(#brandGrad)"/>
  <text x="{24 + badge_w / 2:.1f}" y="35" text-anchor="middle" class="badge">{escape(badge)}</text>
  <text x="{title_x}" y="36.5" class="title">{escape(title)}</text>
  <text x="24" y="58" class="subtitle">{escape(subtitle)}</text>
  <line x1="24" y1="69" x2="{width - 24}" y2="69" stroke="#1e293b" stroke-width="1.2"/>
'''


def _icon(name: str, cx: float, cy: float, color: str, size: float = 30, box: bool = True) -> str:
    r = size / 2.0
    scale = (size * 0.56) / 24.0
    tx = cx - 12.0 * scale
    ty = cy - 12.0 * scale
    path = ICONS.get(name, ICONS["layers"])
    out = ""
    if box:
        out += (
            f'  <rect x="{cx - r:.1f}" y="{cy - r:.1f}" width="{size:.1f}" height="{size:.1f}" '
            f'rx="8" fill="{color}" fill-opacity="0.14" stroke="{color}" stroke-opacity="0.4" stroke-width="1"/>\n'
        )
    out += (
        f'  <g transform="translate({tx:.1f},{ty:.1f}) scale({scale:.3f})" '
        f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" '
        f'stroke-linejoin="round" style="color:{color}">{path}</g>\n'
    )
    return out


def _card(
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: Sequence[str],
    icon: str,
    color_key: str,
    tag: Optional[str] = None,
    compact: bool = False,
) -> str:
    color, _ = PALETTE[color_key]
    parts = [
        # Crisp universal layered shadow (no SVG filter incompatibilities)
        f'  <rect x="{x + 2:.1f}" y="{y + 4:.1f}" width="{w:.1f}" height="{h:.1f}" rx="12" fill="#020617" fill-opacity="0.5"/>',
        f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="12" fill="#162033" stroke="#2c3d58" stroke-width="1.25"/>',
        # Colored top accent strip clipped cleanly via inner rounded bar
        f'  <rect x="{x + 12:.1f}" y="{y + 0.5:.1f}" width="{w - 24:.1f}" height="3" rx="1.5" fill="{color}"/>',
    ]

    icon_sz = 28 if compact else 32
    ix = x + 13 + icon_sz / 2
    iy = y + (h / 2 if (compact and not tag and len(lines) <= 1) else (15 + icon_sz / 2))
    parts.append(_icon(icon, ix, iy, color, size=icon_sz))

    tx = x + 13 + icon_sz + 10
    tcls = "ctitle-sm" if compact else "ctitle"

    if compact and not tag and len(lines) == 1:
        # Clean side-by-side layout: title + single subtitle right next to icon
        parts.append(f'  <text x="{tx:.1f}" y="{y + h/2 - 3:.1f}" class="{tcls}">{escape(title)}</text>')
        parts.append(f'  <text x="{tx:.1f}" y="{y + h/2 + 13:.1f}" class="csub">{escape(lines[0])}</text>')
    else:
        parts.append(f'  <text x="{tx:.1f}" y="{y + (27 if compact else 30):.1f}" class="{tcls}">{escape(title)}</text>')
        if tag:
            parts.append(
                f'  <text x="{tx:.1f}" y="{y + (41 if compact else 44):.1f}" class="mono" fill="{color}">{escape(tag)}</text>'
            )
            ly = y + (61 if compact else 66)
        else:
            ly = y + (57 if compact else 62)
        for line in lines:
            parts.append(f'  <text x="{x + 13:.1f}" y="{ly:.1f}" class="csub">{escape(line)}</text>')
            ly += 16 if compact else 17

    return "\n".join(parts) + "\n"


def _arrow(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    label: Optional[str] = None,
    accent: bool = False,
    curved: bool = False,
    dashed: bool = False,
    label_dy: float = -12,
) -> str:
    stroke = "#f97316" if accent else "#64748b"
    marker = "url(#arrowAccent)" if accent else "url(#arrow)"
    dash = ' stroke-dasharray="5,4"' if dashed else ""
    if curved:
        mx = (x1 + x2) / 2
        d = f"M {x1:.1f} {y1:.1f} C {mx:.1f} {y1:.1f}, {mx:.1f} {y2:.1f}, {x2:.1f} {y2:.1f}"
    else:
        d = f"M {x1:.1f} {y1:.1f} L {x2:.1f} {y2:.1f}"
    out = f'  <path d="{d}" fill="none" stroke="{stroke}" stroke-width="1.9"{dash} marker-end="{marker}"/>\n'
    if label:
        lx = (x1 + x2) / 2
        ly = (y1 + y2) / 2 + label_dy
        pw = max(62, len(label) * 6.2 + 16)
        out += (
            f'  <rect x="{lx - pw/2:.1f}" y="{ly - 10:.1f}" width="{pw:.1f}" height="18" rx="9" '
            f'fill="#0f172a" stroke="{stroke}" stroke-opacity="0.7" stroke-width="1"/>\n'
            f'  <text x="{lx:.1f}" y="{ly + 2.5:.1f}" text-anchor="middle" class="edge-lbl">{escape(label)}</text>\n'
        )
    return out


def _pill(x: float, y: float, w: float, h: float, text: str, color_key: str, icon: Optional[str] = None) -> str:
    color, _ = PALETTE[color_key]
    parts = [
        f'  <rect x="{x + 1.5:.1f}" y="{y + 3:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{h/2:.1f}" fill="#020617" fill-opacity="0.45"/>',
        f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{h/2:.1f}" fill="#162033" stroke="{color}" stroke-opacity="0.6" stroke-width="1.25"/>',
    ]
    if icon:
        parts.append(_icon(icon, x + 22, y + h / 2, color, size=22, box=True))
        parts.append(
            f'  <text x="{x + 42:.1f}" y="{y + h/2 + 4.5:.1f}" class="ctitle-sm" fill="{color}">{escape(text)}</text>'
        )
    else:
        parts.append(
            f'  <text x="{x + w/2:.1f}" y="{y + h/2 + 4.5:.1f}" text-anchor="middle" class="ctitle-sm" fill="{color}">{escape(text)}</text>'
        )
    return "\n".join(parts) + "\n"


def _save(filename: str, content: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / filename).write_text(content + "</svg>\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Generic Linear Pipeline Builder (model architectures & step flows)
# ---------------------------------------------------------------------------
def build_pipeline_svg(
    filename: str,
    title: str,
    subtitle: str,
    badge: str,
    steps: Sequence[Tuple[str, str, str, str, Sequence[str]]],
    branches: Optional[Sequence[Tuple[str, str, str, Sequence[str]]]] = None,
) -> None:
    n = len(steps)
    has_branches = bool(branches)
    card_w = 194 if n <= 3 else (182 if n == 4 else 166)
    gap = 30
    branch_w = 240 if has_branches else 0
    content_w = n * card_w + (n - 1) * gap + ((gap + 14 + branch_w) if has_branches else 0)
    total_w = max(920, int(content_w + 56))
    start_x = (total_w - content_w) / 2

    card_h = 112
    bh, bgap = 58, 12
    body_h = max(card_h, len(branches) * bh + (len(branches) - 1) * bgap) if has_branches else card_h
    total_h = int(96 + body_h + 28)
    svg = [_svg_header(total_w, total_h, title, subtitle, badge)]

    cy = 96 + body_h / 2
    y_card = cy - card_h / 2
    xs = []
    for i, (stitle, stag, sicon, scolor, slines) in enumerate(steps):
        x = start_x + i * (card_w + gap)
        xs.append(x)
        svg.append(_card(x, y_card, card_w, card_h, stitle, slines, sicon, scolor, tag=stag))
        if i > 0:
            svg.append(_arrow(xs[i - 1] + card_w + 3, cy, x - 4, cy, accent=(i == n - 1 and not has_branches)))

    if has_branches:
        bx = start_x + n * card_w + (n - 1) * gap + gap + 14
        nb = len(branches)
        by0 = cy - (nb * bh + (nb - 1) * bgap) / 2
        src_x = xs[-1] + card_w + 3
        for j, (btitle, bicon, bcolor, blines) in enumerate(branches):
            by = by0 + j * (bh + bgap)
            svg.append(_card(bx, by, branch_w, bh, btitle, blines, bicon, bcolor, compact=True))
            svg.append(_arrow(src_x, cy, bx - 4, by + bh / 2, accent=(j == 0), curved=True))

    _save(filename, "".join(svg))


# ---------------------------------------------------------------------------
# 1. Full Multi-Modal Stack Overview (docs/index.md)
# ---------------------------------------------------------------------------
def build_stack_overview() -> None:
    W, H = 1040, 560
    svg = [
        _svg_header(
            W,
            H,
            "Keras-Bio Full-Stack Architecture",
            "5 biological modalities · 14 foundation model families · 22 live HF checkpoints · 3 backends",
            badge="ARCHITECTURE",
        )
    ]

    cols = [
        ("Protein Models", "ESM-2 · ProtT5", ["ProGen2 · Contact Maps", "Zero-Shot Mutation PLL"], "protein", "blue"),
        ("3D & Design", "ESMFold · MPNN", ["LigandMPNN · SE(3) Diff", "mmCIF + HETATM Metals"], "structure", "pink"),
        ("DNA Genomics", "DNABERT · Hyena", ["k-mer & Single-Nucleotide", "1k → 1M bp FFT Context"], "dna", "emerald"),
        ("Small Molecules", "ChemBERTa · GNN", ["MolFormer · EGNN · SchNet", "SDF/XYZ · QED · PAINS"], "molecule", "violet"),
        ("Single-Cell", "Geneformer · scGPT", ["Rank & Binned Counts", "In Silico Gene Knockouts"], "cell", "amber"),
    ]
    cw, ch, gap = 188, 114, 12
    x0 = (W - (5 * cw + 4 * gap)) / 2
    y1 = 98
    svg.append(f'  <text x="{x0}" y="89" class="sec">1. BIOLOGICAL MODALITIES &amp; 14 FOUNDATION MODEL FAMILIES</text>\n')
    for i, (t, tag, lines, ic, col) in enumerate(cols):
        x = x0 + i * (cw + gap)
        svg.append(_card(x, y1, cw, ch, t, lines, ic, col, tag=tag, compact=True))
        svg.append(_arrow(x + cw / 2, y1 + ch + 4, x + cw / 2, y1 + ch + 32))

    # Row 2: Hub, LoRA & DBTL
    y2_lbl = y1 + ch + 48
    y2 = y2_lbl + 12
    svg.append(f'  <text x="{x0}" y="{y2_lbl}" class="sec">2. UNIFIED HUB, MULTI-BACKEND LORA &amp; CLOSED-LOOP DBTL</text>\n')
    mid = [
        ("Keras-Bio Hub (22 Live)", "anasrz/keras-bio-*", ["pretrained=True · pull() · push_to_hub()", "Zero PyTorch or conversion at runtime"], "hub", "orange"),
        ("Native Multi-Backend LoRA", "keras_bio.peft", ["enable_lora(rank=8) · merge_lora()", "Train <1% params · Push ~2 MB adapters"], "lora", "red"),
        ("Closed-Loop DBTL Engines", "Protein + Drug Discovery", ["Surrogate Ensembles · Pareto Diversity", "Cradle-Style & MedChem Lead Selection"], "dbtl", "teal"),
    ]
    mw, mh, mgap = 312, 108, 26
    mx0 = (W - (3 * mw + 2 * mgap)) / 2
    for i, (t, tag, lines, ic, col) in enumerate(mid):
        x = mx0 + i * (mw + mgap)
        svg.append(_card(x, y2, mw, mh, t, lines, ic, col, tag=tag))
        if i < 2:
            svg.append(_arrow(x + mw + 3, y2 + mh / 2, x + mw + mgap - 4, y2 + mh / 2, accent=True))

    # Row 3: Backends
    y3_lbl = y2 + mh + 46
    y3 = y3_lbl + 14
    for cx_m in (mx0 + mw / 2, mx0 + mw + mgap + mw / 2, mx0 + 2 * (mw + mgap) + mw / 2):
        svg.append(_arrow(cx_m, y2 + mh + 4, cx_m, y3_lbl - 14))
    svg.append(f'  <text x="{x0}" y="{y3_lbl}" class="sec">3. WRITE ONCE, RUN EVERYWHERE (KERAS 3 MULTI-BACKEND)</text>\n')

    backends = [
        ("JAX · XLA · TPU", "teal"),
        ("PyTorch · CUDA", "orange"),
        ("TensorFlow · Serving", "blue"),
    ]
    bw, bh, bgap = 312, 44, 26
    for i, (label, col) in enumerate(backends):
        svg.append(_pill(mx0 + i * (bw + bgap), y3, bw, bh, label, col, icon="chip"))

    _save("stack_overview.svg", "".join(svg))


# ---------------------------------------------------------------------------
# 2. Applications Hub Map (docs/applications.md)
# ---------------------------------------------------------------------------
def build_applications_map() -> None:
    W, H = 980, 420
    svg = [
        _svg_header(
            W,
            H,
            "Six Life-Science Verticals Powered by Keras-Bio",
            "End-to-end workflows from sequence, structure, and single-cell data to wet-lab candidates",
            badge="APPLICATIONS",
        )
    ]
    cx, cy, cw, ch = 370, 190, 240, 112
    svg.append(
        _card(
            cx,
            cy,
            cw,
            ch,
            "Keras-Bio Core",
            ["14 Model Families · 22 Hub Weights", "Native LoRA · PDB/mmCIF/SDF I/O"],
            "sparkles",
            "red",
            tag="ONE MULTI-BACKEND API",
        )
    )
    left = [
        ("Biologics & Antibodies", "Affinity · Liability Scan", ["CDR Maturation · Binder Design"], "target", "pink"),
        ("Industrial Enzymes", "LigandMPNN · Profile", ["Catalytic Pockets · Metal Binding"], "flask", "orange"),
        ("Small-Molecule Drugs", "ChemBERTa · EGNN", ["ADMET · 3D Conformers · PAINS"], "molecule", "violet"),
    ]
    right = [
        ("Genomics & Gene Therapy", "HyenaDNA · DNABERT", ["1M-bp Enhancers · Splice Sites"], "dna", "emerald"),
        ("Single-Cell & Target ID", "Geneformer · scGPT", ["Cell Atlases · In Silico Knockouts"], "cell", "amber"),
        ("Structural Biology", "ESMFold · mmCIF/PDB", ["MSA-Free 3D Folding · scRMSD"], "structure", "blue"),
    ]
    sw, sh, sgap = 286, 86, 16
    y0 = 96
    for i, (t, tag, lines, ic, col) in enumerate(left):
        y = y0 + i * (sh + sgap)
        svg.append(_card(26, y, sw, sh, t, lines, ic, col, tag=tag, compact=True))
        svg.append(_arrow(cx - 3, cy + ch / 2, 26 + sw + 4, y + sh / 2, curved=True))
    for i, (t, tag, lines, ic, col) in enumerate(right):
        y = y0 + i * (sh + sgap)
        rx = W - 26 - sw
        svg.append(_card(rx, y, sw, sh, t, lines, ic, col, tag=tag, compact=True))
        svg.append(_arrow(cx + cw + 3, cy + ch / 2, rx - 4, y + sh / 2, curved=True))

    _save("applications_map.svg", "".join(svg))


# ---------------------------------------------------------------------------
# 3. Industry Contrast (docs/comparison.md)
# ---------------------------------------------------------------------------
def build_industry_contrast() -> None:
    W, H = 980, 405
    svg = [
        _svg_header(
            W,
            H,
            "Fragmented BioML Stack vs. Unified Keras-Bio",
            "Eliminate 6 conflicting repositories, custom CUDA builds, and framework lock-in",
            badge="COMPARISON",
        )
    ]
    # Left panel
    svg.append('  <rect x="24" y="88" width="424" height="292" rx="14" fill="#ef4444" fill-opacity="0.04" stroke="#7f1d1d" stroke-dasharray="6,4" stroke-width="1.3"/>\n')
    svg.append('  <text x="42" y="110" class="sec" fill="#f87171">TRADITIONAL FRAGMENTED STACK (6+ REPOS)</text>\n')
    old_items = [
        ("fair-esm", "PyTorch only · legacy pins", "alert"),
        ("LigandMPNN / RFdiffusion", "Separate scripts · manual .pt", "alert"),
        ("DeepChem + RDKit", "Heavy C++ deps · mixed APIs", "alert"),
        ("HyenaDNA / scGPT Forks", "Custom FlashAttn · CUDA locks", "alert"),
    ]
    for i, (t, sub, ic) in enumerate(old_items):
        y = 122 + i * 60
        svg.append(_card(38, y, 224, 50, t, [sub], ic, "slate", compact=True))
        svg.append(_arrow(264, y + 25, 304, 236, curved=True, dashed=True))
    svg.append(_card(308, 178, 126, 114, "Glue Hell", ["Conflicting envs", "Manual porting", "Vendor lock-in"], "alert", "red", compact=True))

    # VS badge
    svg.append('  <circle cx="478" cy="234" r="20" fill="#162033" stroke="#f97316" stroke-width="1.6"/>\n')
    svg.append('  <text x="478" y="238" text-anchor="middle" class="badge" fill="#f97316">VS</text>\n')

    # Right panel
    svg.append('  <rect x="508" y="88" width="448" height="292" rx="14" fill="#34d399" fill-opacity="0.04" stroke="#065f46" stroke-width="1.4"/>\n')
    svg.append('  <text x="526" y="110" class="sec" fill="#34d399">KERAS-BIO (ONE UNIFIED PLATFORM)</text>\n')
    svg.append(
        _card(
            524,
            124,
            416,
            144,
            "One Consistent Keras 3 API (Apache-2.0)",
            [
                "• 14 Model Families & 22 Native HF Checkpoints (pretrained=True)",
                "• Zero-Dep PDB, mmCIF, HETATM, SDF & XYZ Parsers",
                "• Built-In Multi-Backend LoRA + 1-Line push_to_hub()",
                "• Closed-Loop Protein & Small-Molecule DBTL Campaigns",
            ],
            "shield",
            "emerald",
            tag="VERIFIED < 1e-4 FLOAT32 PARITY",
        )
    )
    svg.append(_arrow(732, 271, 732, 306, accent=True))
    svg.append(_pill(524, 312, 130, 42, "JAX / TPU", "teal", icon="chip"))
    svg.append(_pill(667, 312, 130, 42, "PyTorch", "orange", icon="chip"))
    svg.append(_pill(810, 312, 130, 42, "TensorFlow", "blue", icon="chip"))

    _save("industry_contrast.svg", "".join(svg))


# ---------------------------------------------------------------------------
# 4. Hub & LoRA Workflow (docs/guides/hub_and_lora.md)
# ---------------------------------------------------------------------------
def build_hub_lora_workflow() -> None:
    W, H = 1080, 320
    svg = [
        _svg_header(
            W,
            H,
            "Pull → Multi-Backend LoRA Fine-Tune → Push to Your Hub",
            "Train <1% of weights on TensorFlow, PyTorch, or JAX and share 2 MB adapters on Hugging Face",
            badge="HUB & PEFT",
        )
    ]
    y_mid = 132
    svg.append(_card(24, y_mid, 182, 112, "Keras-Bio Hub", ["anasrz/keras-bio-*", "Native .weights.h5"], "hub", "orange", tag="22 LIVE PRESETS"))
    svg.append(_arrow(209, y_mid + 56, 326, y_mid + 56, label="pretrained=True", accent=True, label_dy=-17))

    svg.append(_card(330, y_mid, 186, 112, "Enable LoRA", ["Frozen base + bias", "Trainable A/B + head"], "lora", "red", tag="enable_lora(r=8)"))

    # Curved branches with generous breathing room for label
    svg.append(_arrow(519, y_mid + 56, 610, 134, label="model.fit()", curved=True, accent=True, label_dy=-22))
    svg.append(_arrow(519, y_mid + 56, 610, 240, curved=True))

    svg.append(_card(614, 90, 208, 88, "Adapter Push (~2 MB)", ["adapter_config.json", "+ adapter.weights.h5"], "hub", "emerald", tag="adapter_only=True", compact=True))
    svg.append(_card(614, 196, 208, 88, "Merged Standalone", ["merge_lora() → W + AB", "Zero inference overhead"], "layers", "blue", tag="push_to_hub()", compact=True))

    svg.append(_card(874, y_mid, 182, 112, "Community Pull", ["Auto base + LoRA", "TF · PyTorch · JAX"], "sparkles", "violet", tag="keras_bio.pull()"))
    svg.append(_arrow(825, 134, 870, y_mid + 46, curved=True, accent=True))
    svg.append(_arrow(825, 240, 870, y_mid + 66, curved=True))

    _save("hub_lora_workflow.svg", "".join(svg))


# ---------------------------------------------------------------------------
# 5. Beginner Track Mental Model (docs/tracks/beginner.md)
# ---------------------------------------------------------------------------
def build_beginner_mental_model() -> None:
    W, H = 980, 385
    svg = [
        _svg_header(
            W,
            H,
            "Mental Model: How Biology Becomes Tensors",
            "Every modality follows the exact same 3-stage Keras-Bio pattern",
            badge="BEGINNER",
        )
    ]
    rows = [
        ("Protein Sequence", "'MKTVRQERL...'", "ESMTokenizer (int32)", "ESM-2 (pretrained=True)", "320-D Emb / Mutation Δ", "protein", "blue"),
        ("DNA Sequence", "'TATAAAAGG...'", "Single-nt / k-mer IDs", "HyenaDNA / DNABERT", "Promoter / Enhancer", "dna", "emerald"),
        ("Drug Molecule", "SMILES 'CC(=O)O...'", "ChemBERTaTokenizer", "ChemBERTa-77M-MTR", "200 Drug Properties", "molecule", "violet"),
        ("3D Enzyme Complex", "3HTB.cif + Zn²⁺/JZ4", "Zero-Dep mmCIF Parser", "LigandMPNN (pretrained)", "Pocket AA Sequences", "structure", "pink"),
    ]
    y0, rh, rgap = 92, 58, 14
    for i, (mtitle, msub, tok, mod, out, ic, col) in enumerate(rows):
        y = y0 + i * (rh + rgap)
        svg.append(_card(24, y, 212, rh, mtitle, [msub], ic, col, compact=True))
        svg.append(_arrow(239, y + rh / 2, 267, y + rh / 2))
        svg.append(_card(271, y, 204, rh, "Tokenize / Parse", [tok], "tokens", "slate", compact=True))
        svg.append(_arrow(478, y + rh / 2, 506, y + rh / 2))
        svg.append(_card(510, y, 212, rh, "Keras 3 Model", [mod], "layers", col, compact=True))
        svg.append(_arrow(725, y + rh / 2, 753, y + rh / 2, accent=True))
        svg.append(_card(757, y, 199, rh, "Bio Output", [out], "sparkles", "orange", compact=True))

    _save("beginner_mental_model.svg", "".join(svg))


# ---------------------------------------------------------------------------
# 6. Intermediate Track Workflows (docs/tracks/intermediate.md)
# ---------------------------------------------------------------------------
def build_intermediate_workflows() -> None:
    W, H = 980, 360
    svg = [
        _svg_header(
            W,
            H,
            "Three High-Leverage Applied BioML Workflows",
            "Start from native Hub weights and specialize for your assay, crystal structure, or single-cell data",
            badge="INTERMEDIATE",
        )
    ]
    svg.append(_card(24, 152, 178, 118, "Hub Backbone", ["anasrz/keras-bio-*", "pretrained=True", "TF · Torch · JAX"], "hub", "orange", tag="ZERO CONVERSION"))

    lanes = [
        ("Assay LoRA", "enable_lora(rank=8)", "Train <1% Params", "push_to_hub (2 MB)", "lora", "red"),
        ("Enzyme Design", "parse_structure_with_ligands", "LigandMPNN (.cif)", "Developability + PLL", "flask", "pink"),
        ("Single-Cell KO", "Geneformer / scGPT", "Rank / Bin Counts", "In Silico Gene KO", "cell", "amber"),
    ]
    y0, lh, lgap = 94, 72, 16
    for i, (lt, s1, s2, s3, ic, col) in enumerate(lanes):
        y = y0 + i * (lh + lgap)
        svg.append(_arrow(205, 211, 244, y + lh / 2, curved=True))
        svg.append(_card(248, y, 224, lh, lt, [s1], ic, col, compact=True))
        svg.append(_arrow(475, y + lh / 2, 505, y + lh / 2))
        svg.append(_card(509, y, 206, lh, "Run / Fine-Tune", [s2], "layers", col, compact=True))
        svg.append(_arrow(718, y + lh / 2, 748, y + lh / 2, accent=True))
        svg.append(_card(752, y, 204, lh, "Deliver Output", [s3], "shield", "emerald", compact=True))

    _save("intermediate_workflows.svg", "".join(svg))


# ---------------------------------------------------------------------------
# 7. Expert Closed-Loop Protein DBTL Cycle (docs/tracks/expert.md)
# ---------------------------------------------------------------------------
def build_expert_dbtl_loop() -> None:
    W, H = 960, 315
    svg = [
        _svg_header(
            W,
            H,
            "Cradle-Style Closed-Loop Protein Engineering (DBTL)",
            "Multi-round active learning combining structural constraints, ensemble surrogates, and Pareto diversity",
            badge="EXPERT · DBTL",
        )
    ]
    steps = [
        ("1. Target Profile", "Enzyme / Antibody", "shield", "pink", ["Catalytic locks", "3D active-site shells"]),
        ("2. Propose Variants", "Multi-Model Gen", "sparkles", "blue", ["LigandMPNN + ESM-2", "Evolutionary crossover"]),
        ("3. Surrogates", "Uncertainty AI", "layers", "violet", ["ESM-2 + ProtT5 feats", "Mean & epistemic σ"]),
        ("4. Pareto + DNA", "Wet-Lab Ready", "flask", "emerald", ["EI / UCB + diversity", "Codon-optimized DNA"]),
    ]
    cw, ch, gap = 204, 114, 30
    x0 = (W - (4 * cw + 3 * gap)) / 2
    y = 96
    xs = []
    for i, (t, tag, ic, col, lines) in enumerate(steps):
        x = x0 + i * (cw + gap)
        xs.append(x)
        svg.append(_card(x, y, cw, ch, t, lines, ic, col, tag=tag))
        if i > 0:
            svg.append(_arrow(xs[i - 1] + cw + 3, y + ch / 2, x - 4, y + ch / 2, accent=(i == 3)))

    x_from = xs[3] + cw / 2
    x_to = xs[2] + cw / 2
    y_bot = y + ch + 6
    svg.append(
        f'  <path d="M {x_from:.1f} {y_bot:.1f} C {x_from:.1f} {y_bot + 54:.1f}, {x_to:.1f} {y_bot + 54:.1f}, {x_to:.1f} {y_bot + 4:.1f}" '
        f'fill="none" stroke="#34d399" stroke-width="2" stroke-dasharray="6,4" marker-end="url(#arrowGreen)"/>\n'
    )
    mx = (x_from + x_to) / 2
    svg.append(
        f'  <rect x="{mx - 122:.1f}" y="{y_bot + 30:.1f}" width="244" height="22" rx="11" fill="#0f172a" stroke="#34d399" stroke-opacity="0.65"/>\n'
        f'  <text x="{mx:.1f}" y="{y_bot + 44.5:.1f}" text-anchor="middle" class="edge-lbl" fill="#34d399">Wet-Lab Assay Data (Next Round)</text>\n'
    )
    _save("expert_dbtl_loop.svg", "".join(svg))


# ---------------------------------------------------------------------------
# 8. End-to-End Protein & Ligand Design (docs/models/design/protein_design.md)
# ---------------------------------------------------------------------------
def build_protein_design_workflow() -> None:
    W, H = 980, 330
    svg = [
        _svg_header(
            W,
            H,
            "End-to-End Protein & Ligand-Aware Design Pipeline",
            "De novo SE(3) backbones or mmCIF enzyme complexes → Inverse Folding → Folding Validation → DBTL",
            badge="PROTEIN DESIGN",
        )
    ]
    svg.append(_card(24, 92, 200, 88, "De Novo Backbones", ["SE(3) Frame Diffusion", "Motif scaffolding"], "structure", "pink", tag="de_novo", compact=True))
    svg.append(_card(24, 200, 200, 88, "Enzyme / Complex", ["Zero-dep mmCIF / PDB", "+ HETATM metals/ligands"], "flask", "orange", tag="fixed_backbone", compact=True))

    y_mid = 140
    svg.append(_arrow(227, 136, 266, y_mid + 38, curved=True))
    svg.append(_arrow(227, 244, 266, y_mid + 58, curved=True))

    svg.append(_card(270, y_mid, 198, 112, "Inverse Folding", ["ProteinMPNN / LigandMPNN", "Periodic + 3D Frame Feats"], "protein", "blue", tag="1.36e-5 PARITY"))
    svg.append(_arrow(471, y_mid + 56, 502, y_mid + 56))

    svg.append(_card(506, y_mid, 198, 112, "Score & Fold", ["ESM-2 PLL · Liabilities", "ESMFold scRMSD · iPAE"], "shield", "violet", tag="VALIDATION"))
    svg.append(_arrow(707, y_mid + 56, 738, y_mid + 56, accent=True))

    svg.append(_card(742, y_mid, 214, 112, "DBTL & DNA Export", ["Pareto diverse library", "Codon-optimized DNA"], "dbtl", "emerald", tag="WET-LAB READY"))

    _save("model_protein_design.svg", "".join(svg))


def main() -> None:
    build_stack_overview()
    build_applications_map()
    build_industry_contrast()
    build_hub_lora_workflow()
    build_beginner_mental_model()
    build_intermediate_workflows()
    build_expert_dbtl_loop()
    build_protein_design_workflow()

    build_pipeline_svg(
        "beginner_roadmap.svg",
        "Your 10-Minute Beginner Learning Path",
        "From zero installation to four live biological foundation models",
        "ROADMAP",
        [
            ("1. Install", "60 Seconds", "chip", "teal", ["pip install keras-bio", "Pick JAX / Torch / TF"]),
            ("2. Proteins", "ESM-2", "protein", "blue", ["Mean embeddings", "Zero-shot mutation Δ"]),
            ("3. Molecules", "ChemBERTa", "molecule", "violet", ["SMILES tokenization", "200 ADMET properties"]),
            ("4. DNA & 3D", "Hyena + ESMFold", "dna", "emerald", ["Genomic embeddings", "Save .pdb & .cif"]),
        ],
    )

    build_pipeline_svg(
        "biologics_workflow.svg",
        "Antibody & Therapeutic Binder Design Workflow",
        "From target antigen crystal structure to codon-optimized wet-lab DNA candidates",
        "BIOLOGICS",
        [
            ("Target Antigen", ".cif / .pdb", "target", "pink", ["Zero-dep structure I/O", "Epitope residue locks"]),
            ("Generate CDRs", "SE(3) / Gibbs", "sparkles", "blue", ["SE3FrameDiffusion", "ESM-2 Gibbs sampling"]),
            ("Inverse Fold", "ProteinMPNN", "protein", "indigo", ["Multi-chain conditioning", "Soluble s_48_020"]),
            ("Liability Scan", "Developability", "shield", "amber", ["Deamidation · Oxidation", "Glycosylation · Cys"]),
            ("Fold & DNA", "ESMFold + iPAE", "dna", "emerald", ["scRMSD & interface QA", "Codon-optimized DNA"]),
        ],
    )

    build_pipeline_svg(
        "model_gnn_dbtl.svg",
        "3D E(3)-Equivariant Molecular GNNs & Drug Discovery DBTL",
        "Zero-RDKit SMILES/SDF/XYZ featurization → exact E(3) symmetry → Pareto hit-to-lead",
        "MOLECULES · GNN",
        [
            ("Molecular Input", "SMILES/SDF/XYZ", "molecule", "violet", ["Zero-dep 2D & 3D I/O", "Atom Z · bonds · coords"]),
            ("3D / 2D GNNs", "EGNN · SchNet", "structure", "pink", ["Exact E(3) equivariance", "2D MPNN · MolFormer"]),
            ("MedChem Gate", "QED · Ro5", "shield", "amber", ["Lipinski Rule of 5", "PAINS structural alerts"]),
            ("Drug DBTL", "Active Learning", "dbtl", "emerald", ["Ensemble surrogates", "Pareto + Tanimoto div."]),
        ],
    )

    build_pipeline_svg(
        "model_prot_t5.svg",
        "ProtT5 Architecture (Rostlab T5 Protein LM)",
        "Relative position bias buckets · RMSNorm · Ungated & Gated-GELU FFN · Verified < 1e-4 parity",
        "PROTEIN · T5",
        [
            ("AA Sequence", "U/Z/O/B → X", "protein", "blue", ["Spaced residues", "ProtT5Tokenizer"]),
            ("Shared Embed", "1024-D Vectors", "tokens", "indigo", ["128-token protein vocab", "Bidirectional mask"]),
            ("24× T5 Blocks", "Pre-RMSNorm", "layers", "violet", ["Relative position bias", "Multi-head attn + FFN"]),
        ],
        branches=[
            ("Encoder Embeddings", "sparkles", "emerald", ["Per-protein & per-residue"]),
            ("T5 Decoder & Heads", "target", "orange", ["Seq / Token Clf · Gen"]),
        ],
    )

    build_pipeline_svg(
        "model_esm2.svg",
        "ESM-2 Architecture (Evolutionary Scale Modeling)",
        "Pre-LN Transformer with Rotary Position Embeddings (RoPE) · 8M to 15B · Native Hub weights",
        "PROTEIN · ESM-2",
        [
            ("Protein Seq", "ESMTokenizer", "protein", "blue", ["<cls> ... <eos> tokens", "Zero external deps"]),
            ("N× ESM Layers", "RoPE Attention", "layers", "indigo", ["Pre-LN self-attention", "GELU feed-forward"]),
            ("Final Norm", "LayerNorm", "shield", "teal", ["Contextual residue states", "Optional LoRA adapters"]),
        ],
        branches=[
            ("Masked LM & PLL", "sparkles", "orange", ["Zero-shot mutation score"]),
            ("Contact Prediction", "structure", "pink", ["Attention maps + APC"]),
            ("Classifier Heads", "target", "emerald", ["Seq & residue fine-tuning"]),
        ],
    )

    build_pipeline_svg(
        "model_progen2.svg",
        "ProGen2 Architecture (Autoregressive Protein LM)",
        "GPT-J parallel attention + MLP blocks with partial RoPE · 151M to 6.4B",
        "PROTEIN · CAUSAL",
        [
            ("N/C Prompt", "ProGen2Tokenizer", "protein", "blue", ["32-token AA vocab", "1 (N→C) & 2 (C→N)"]),
            ("Parallel Blocks", "Partial RoPE", "layers", "violet", ["Causal attention + MLP", "in parallel (gelu_new)"]),
            ("Causal LM Head", "Next-AA Logits", "sparkles", "orange", ["Top-p / Temp sampling", "Evolutionary perplexity"]),
        ],
    )

    build_pipeline_svg(
        "model_dnabert.svg",
        "DNABERT Architecture (k-mer Genomic Transformer)",
        "Overlapping k-mer tokenization (k = 3..6) · Bidirectional BERT encoder · Native Hub weights",
        "DNA · K-MER",
        [
            ("DNA String", "ATCGATCG...", "dna", "emerald", ["Sliding k-mer window", "k = 3, 4, 5, or 6"]),
            ("Embeddings", "Word + Pos", "tokens", "teal", ["4^k + 5 special tokens", "Token type embeddings"]),
            ("12× BERT Blocks", "Bidirectional", "layers", "blue", ["Multi-head attention", "GELU FFN + LayerNorm"]),
        ],
        branches=[
            ("Genomic Classifiers", "target", "orange", ["Promoters · TFBS · Splice"]),
            ("Masked k-mer LM", "sparkles", "violet", ["Variant effect scoring"]),
        ],
    )

    build_pipeline_svg(
        "model_hyenadna.svg",
        "HyenaDNA Architecture (Long-Context 1M-bp Genomics)",
        "Single-nucleotide resolution · Sub-quadratic O(L log L) FFT implicit long convolutions",
        "DNA · 1M BP",
        [
            ("Ultra-Long DNA", "1k → 1M bp", "dna", "emerald", ["Single-nucleotide vocab", "A · C · G · T · N"]),
            ("Short Conv1D", "v, x1, x2", "tokens", "teal", ["Depthwise projections", "Local motif context"]),
            ("Implicit Filter", "O(L log L) FFT", "wave", "blue", ["Sine MLP + exp window", "ops.rfft / ops.irfft"]),
            ("Data Gating", "Hyena Block", "layers", "violet", ["Multiplicative gating", "Causal LM / Classifier"]),
        ],
    )

    build_pipeline_svg(
        "model_esmfold.svg",
        "ESMFold Architecture (MSA-Free 3D Protein Folding)",
        "Single sequence → ESM-2 3B → 48-block Evoformer Trunk → SE(3) IPA Structure Module → PDB / mmCIF",
        "3D STRUCTURE",
        [
            ("AA Sequence", "No MSA Needed", "protein", "blue", ["Single primary string", "ESM-2 3B backbone"]),
            ("Folding Trunk", "48× Evoformer", "layers", "violet", ["Triangular mult. & attn", "Recycling (s, z pairs)"]),
            ("Structure Mod.", "8× SE(3) IPA", "structure", "pink", ["Invariant Point Attn", "7-angle torsion ResNet"]),
        ],
        branches=[
            ("3D Atomic Coords", "flask", "emerald", ["Atom37 → PDB & mmCIF"]),
            ("Confidence Heads", "shield", "amber", ["pLDDT · pTM · PAE"]),
        ],
    )

    build_pipeline_svg(
        "model_chemberta.svg",
        "ChemBERTa Architecture (RoBERTa Chemical LM)",
        "Pretrained on 77M PubChem SMILES · Zero-dep SMILES/BPE tokenizer · Parity < 4.2e-5",
        "MOLECULES · SMILES",
        [
            ("SMILES String", "Zero-Dep Tok.", "molecule", "violet", ["Regex / HF / Byte-BPE", "591-token ChemBERTa-2"]),
            ("RoBERTa Blocks", "Self-Attention", "layers", "indigo", ["Multi-head attention", "GELU FFN + LayerNorm"]),
        ],
        branches=[
            ("Masked SMILES LM", "sparkles", "blue", ["Fragment infilling"]),
            ("199-Task MTR", "target", "emerald", ["MolWt Spearman > 0.99"]),
            ("ADMET Classifier", "lora", "orange", ["LoRA + push_to_hub"]),
        ],
    )

    build_pipeline_svg(
        "model_molformer.svg",
        "MoLFormer-XL Architecture (IBM Linear-Attention Chemical LM)",
        "1.1B SMILES · RoPE + O(N) Orthogonal Random Feature Linear Attention · Parity 4.77e-6",
        "MOLECULES · ROPE",
        [
            ("SMILES String", "2,362 Tokens", "molecule", "violet", ["Schwaller regex vocab", "Zero external deps"]),
            ("12× Linear Attn", "RoPE + O(N)", "wave", "pink", ["32 ReLU random feats", "Post-LN transformer"]),
            ("Masked Pooling", "768-D Vector", "layers", "blue", ["masked_avg_pool1d", "MLM / Classifier + LoRA"]),
        ],
    )

    build_pipeline_svg(
        "model_geneformer.svg",
        "Geneformer Architecture (Rank-Value Single-Cell Foundation Model)",
        "Pretrained on 30M–104M human cells · 25,426 genes · Parity 1.72e-5 · 0.975 PBMC clustering",
        "SINGLE-CELL · RANK",
        [
            ("scRNA-seq", "Cells × Genes", "cell", "amber", ["Library norm (10k)", "÷ corpus gene medians"]),
            ("Rank Encoding", "2048–4096 ctx", "tokens", "orange", ["Descending gene rank", "V1 & V2 (<cls>/<eos>)"]),
            ("BERT Encoder", "6–20 Layers", "layers", "violet", ["25,426 gene vocab", "Contextual cell state"]),
        ],
        branches=[
            ("Cell-Type Atlas", "target", "emerald", ["Embeddings & classifiers"]),
            ("In Silico KO", "sparkles", "red", ["Delete / shift gene rank"]),
        ],
    )

    build_pipeline_svg(
        "model_scgpt.svg",
        "scGPT Architecture (Generative Single-Cell Multi-Omics)",
        "51M params · 33M human cells · 60,697 genes · Parity 7.63e-6 · 0.9976 PBMC clustering",
        "SINGLE-CELL · GEN",
        [
            ("scRNA-seq", "Count Matrix", "cell", "amber", ["log1p + 51 quantile bins", "<cls> · mask=-1 · pad=-2"]),
            ("Joint Embed", "Gene + Value", "tokens", "orange", ["Gene ID + Continuous", "+ optional Batch emb"]),
            ("12× Encoder", "512-D Hidden", "layers", "violet", ["Pre-LN Transformer", "60,697-gene vocabulary"]),
        ],
        branches=[
            ("Expr & MVC Dec.", "sparkles", "blue", ["Masked gene imputation"]),
            ("ClsDecoder", "target", "emerald", ["Cell-type classification"]),
        ],
    )

    print(f"Generated {len(list(OUT_DIR.glob('*.svg')))} polished SVG diagrams in {OUT_DIR}")


if __name__ == "__main__":
    main()
