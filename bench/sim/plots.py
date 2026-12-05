"""Phase 5.6: dependency-free SVG line and scatter charts, byte-identical from the same input.

matplotlib is not a dependency of this project and is not installed on the machine that runs the
study; the four plots RESULTS.md links are small enough that a hand-written SVG is the honest
tool: no font rasterisation, no library version in the bytes, so a rerun from the committed JSON
reproduces the files exactly. Colours are the validated eight-slot categorical palette of the
project's visualisation guide, assigned to the methods in fixed order (B0 → slot 1, …).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

PALETTE: tuple[str, ...] = (
    "#257de0",  # 1 blue
    "#f47230",  # 2 orange
    "#00b894",  # 3 aqua
    "#f2a600",  # 4 yellow
    "#ee7fac",  # 5 magenta
    "#008a17",  # 6 green
    "#6a4ce2",  # 7 violet
    "#ec4647",  # 8 red
)
INK = "#191919"
INK_SOFT = "#666666"
GRID_LINE = "#e5e5e5"
SURFACE = "#ffffff"
FONT = "font-family='-apple-system, Segoe UI, Helvetica, Arial, sans-serif'"


@dataclass(frozen=True, slots=True)
class Series:
    name: str
    points: tuple[tuple[float, float], ...]
    color: str
    dashed: bool = False
    markers_only: bool = False


@dataclass(frozen=True, slots=True)
class Reference:
    """A dashed horizontal guide, such as δ on a violation-rate axis."""

    y: float
    label: str


@dataclass(frozen=True, slots=True)
class Chart:
    title: str
    subtitle: str
    series: tuple[Series, ...]
    x_label: str
    y_label: str
    x_log: bool = False
    y_log: bool = False
    y_range: tuple[float, float] | None = None
    x_ticks: tuple[float, ...] | None = None
    references: tuple[Reference, ...] = field(default_factory=tuple)
    width: int = 760
    height: int = 440


def _fmt(value: float) -> str:
    return f"{value:.2f}"


def _tick_label(value: float) -> str:
    return f"{value:g}"


def _nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / count
    magnitude = 10 ** math.floor(math.log10(raw))
    for step in (1, 2, 2.5, 5, 10):
        if raw <= step * magnitude:
            break
    size = step * magnitude
    start = math.floor(lo / size) * size
    ticks = []
    value = start
    while value <= hi + 1e-9:
        if value >= lo - 1e-9:
            ticks.append(round(value, 10))
        value += size
    return ticks


def _log_ticks(lo: float, hi: float) -> list[float]:
    ticks = []
    exponent = math.floor(math.log10(lo))
    while 10**exponent <= hi * (1 + 1e-9):
        for m in (1, 2, 5):
            value = m * 10**exponent
            if lo * (1 - 1e-9) <= value <= hi * (1 + 1e-9):
                ticks.append(value)
        exponent += 1
    return ticks


def render(chart: Chart) -> str:
    """One self-contained SVG document."""
    left, right, top, bottom = 64, 20, 56, 52
    legend_width = 230 if len(chart.series) > 1 else 0
    plot_w = chart.width - left - right - legend_width
    plot_h = chart.height - top - bottom

    xs = [x for s in chart.series for x, _ in s.points]
    ys = [y for s in chart.series for _, y in s.points]
    ys.extend(r.y for r in chart.references)
    if not xs:
        raise ValueError("a chart needs at least one point")
    x_lo, x_hi = min(xs), max(xs)
    if chart.y_range is not None:
        y_lo, y_hi = chart.y_range
    else:
        y_lo, y_hi = min(ys), max(ys)
        if not chart.y_log:
            y_lo = min(0.0, y_lo)
            y_hi = y_hi + 0.05 * (y_hi - y_lo or 1.0)
    if chart.x_log:
        x_lo, x_hi = x_lo / 1.3, x_hi * 1.3
    else:
        pad = 0.04 * (x_hi - x_lo or 1.0)
        x_lo, x_hi = x_lo - pad, x_hi + pad
    if chart.y_log:
        y_lo, y_hi = y_lo / 1.3, y_hi * 1.3

    def sx(x: float) -> float:
        if chart.x_log:
            t = (math.log10(x) - math.log10(x_lo)) / (math.log10(x_hi) - math.log10(x_lo))
        else:
            t = (x - x_lo) / (x_hi - x_lo)
        return left + t * plot_w

    def sy(y: float) -> float:
        if chart.y_log:
            t = (math.log10(y) - math.log10(y_lo)) / (math.log10(y_hi) - math.log10(y_lo))
        else:
            t = (y - y_lo) / (y_hi - y_lo)
        return top + plot_h - t * plot_h

    out: list[str] = []
    out.append(
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{chart.width}' height='{chart.height}' "
        f"viewBox='0 0 {chart.width} {chart.height}' role='img' aria-label='{_esc(chart.title)}'>"
    )
    out.append(f"<rect width='100%' height='100%' fill='{SURFACE}'/>")
    out.append(
        f"<text x='{left}' y='24' {FONT} font-size='15' font-weight='600' fill='{INK}'>"
        f"{_esc(chart.title)}</text>"
    )
    out.append(
        f"<text x='{left}' y='42' {FONT} font-size='12' fill='{INK_SOFT}'>"
        f"{_esc(chart.subtitle)}</text>"
    )

    x_ticks = (
        list(chart.x_ticks)
        if chart.x_ticks is not None
        else (_log_ticks(x_lo, x_hi) if chart.x_log else _nice_ticks(x_lo, x_hi))
    )
    y_ticks = _log_ticks(y_lo, y_hi) if chart.y_log else _nice_ticks(y_lo, y_hi)
    for y in y_ticks:
        py = sy(y)
        out.append(
            f"<line x1='{left}' y1='{_fmt(py)}' x2='{left + plot_w}' y2='{_fmt(py)}' "
            f"stroke='{GRID_LINE}' stroke-width='1'/>"
        )
        out.append(
            f"<text x='{left - 8}' y='{_fmt(py + 4)}' {FONT} font-size='11' fill='{INK_SOFT}' "
            f"text-anchor='end'>{_tick_label(y)}</text>"
        )
    for x in x_ticks:
        px = sx(x)
        out.append(
            f"<text x='{_fmt(px)}' y='{top + plot_h + 18}' {FONT} font-size='11' "
            f"fill='{INK_SOFT}' text-anchor='middle'>{_tick_label(x)}</text>"
        )
    out.append(
        f"<line x1='{left}' y1='{top + plot_h}' x2='{left + plot_w}' y2='{top + plot_h}' "
        f"stroke='{INK_SOFT}' stroke-width='1'/>"
    )
    out.append(
        f"<text x='{_fmt(left + plot_w / 2)}' y='{chart.height - 12}' {FONT} font-size='12' "
        f"fill='{INK}' text-anchor='middle'>{_esc(chart.x_label)}</text>"
    )
    out.append(
        f"<text transform='translate(16 {_fmt(top + plot_h / 2)}) rotate(-90)' {FONT} "
        f"font-size='12' fill='{INK}' text-anchor='middle'>{_esc(chart.y_label)}</text>"
    )

    for ref in chart.references:
        py = sy(ref.y)
        out.append(
            f"<line x1='{left}' y1='{_fmt(py)}' x2='{left + plot_w}' y2='{_fmt(py)}' "
            f"stroke='{INK_SOFT}' stroke-width='1' stroke-dasharray='4 4'/>"
        )
        out.append(
            f"<text x='{left + plot_w - 4}' y='{_fmt(py - 5)}' {FONT} font-size='11' "
            f"fill='{INK_SOFT}' text-anchor='end'>{_esc(ref.label)}</text>"
        )

    for s in chart.series:
        pts = [(sx(x), sy(y)) for x, y in s.points]
        if len(pts) > 1 and not s.markers_only:
            path = " ".join(f"{_fmt(px)},{_fmt(py)}" for px, py in pts)
            dash = " stroke-dasharray='6 4'" if s.dashed else ""
            out.append(
                f"<polyline points='{path}' fill='none' stroke='{s.color}' stroke-width='2' "
                f"stroke-linejoin='round' stroke-linecap='round'{dash}/>"
            )
        for px, py in pts:
            out.append(
                f"<circle cx='{_fmt(px)}' cy='{_fmt(py)}' r='4' fill='{s.color}' "
                f"stroke='{SURFACE}' stroke-width='2'/>"
            )

    if len(chart.series) > 1:
        lx = left + plot_w + 24
        for i, s in enumerate(chart.series):
            ly = top + 10 + i * 20
            if s.markers_only:
                out.append(f"<circle cx='{lx + 8}' cy='{ly}' r='4' fill='{s.color}'/>")
            else:
                dash = " stroke-dasharray='6 4'" if s.dashed else ""
                out.append(
                    f"<line x1='{lx}' y1='{ly}' x2='{lx + 16}' y2='{ly}' stroke='{s.color}' "
                    f"stroke-width='2'{dash}/>"
                )
            out.append(
                f"<text x='{lx + 22}' y='{ly + 4}' {FONT} font-size='11' fill='{INK}'>"
                f"{_esc(s.name)}</text>"
            )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("'", "&#39;")
    )
