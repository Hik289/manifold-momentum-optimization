"""Draw the detailed BuresMomentum method figure (Figure 1 of the paper).

The layout, colors, and labels live in `method_layout.json`. Run from the
repository root:

    python assets/draw_method_update.py                      # PNG (default)
    python assets/draw_method_update.py --output method.pdf  # vector PDF
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as DrawPath


HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 1942, 809
DPI = 144


def draw_box(ax, spec, u):
    x, y, w, h = spec["xywh"]
    radius = spec.get("radius", 0)
    style = {
        "facecolor": spec.get("fill") or "none",
        "edgecolor": spec.get("stroke") or "none",
        "linewidth": spec.get("lw", 0) * u,
    }
    if radius:
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", **style
        )
    else:
        patch = Rectangle((x, y), w, h, **style)
    ax.add_patch(patch)


def draw_grid(ax, spec, u):
    x, y, w, h = spec["xywh"]
    rows, cols = spec["rows"], spec["cols"]
    palette = spec["palette"]
    pattern = spec["pattern"]
    assert len(pattern) == rows and all(len(row) == cols for row in pattern), spec
    dx, dy = w / cols, h / rows
    for j, row in enumerate(pattern):
        for i, shade in enumerate(row):
            ax.add_patch(Rectangle((x + i * dx, y + j * dy), dx, dy,
                                   facecolor=palette[int(shade)], edgecolor="none"))
    lines = [[(x + i * dx, y), (x + i * dx, y + h)] for i in range(1, cols)]
    lines += [[(x, y + j * dy), (x + w, y + j * dy)] for j in range(1, rows)]
    for p, q in lines:
        ax.plot(*zip(p, q), color=spec["stroke"], lw=spec["lw"] * u,
                solid_capstyle="butt", zorder=2)
    ax.add_patch(Rectangle((x, y), w, h, fill=False,
                           edgecolor=spec["stroke"], lw=spec["lw"] * u, zorder=2))


def draw_arrow(ax, spec, u):
    points = np.asarray(spec["points"], dtype=float)
    color, width = spec["color"], spec["lw"] * u
    curve = spec["type"] == "curve"
    assert not curve or len(points) == 4
    head = spec.get("head")
    if head:
        tip = points[-1].copy()
        direction = tip - points[-2]
        direction /= np.linalg.norm(direction)
        normal = np.array([-direction[1], direction[0]])
        length, breadth = head
        base = tip - length * direction
        # End the shaft under the arrowhead so no line protrudes at its tip.
        points[-1] = tip - 0.65 * length * direction
        ax.add_patch(Polygon([tip, base + breadth * normal / 2, base - breadth * normal / 2],
                             closed=True, facecolor=color, edgecolor="none", zorder=4))
    codes = ([DrawPath.MOVETO, *[DrawPath.CURVE4] * 3] if curve
             else [DrawPath.MOVETO, *[DrawPath.LINETO] * (len(points) - 1)])
    shape = PathPatch(DrawPath(points, codes), fill=False, color=color, lw=width,
                      capstyle="butt" if spec.get("dash") else "round",
                      joinstyle="round", zorder=3)
    if spec.get("dash"):
        shape.set_linestyle((0, tuple(step * u / width for step in spec["dash"])))
    ax.add_patch(shape)


def draw_labels(ax, labels, renderer):
    for label in labels:
        x0, y0, x1, y1 = label["box"]
        text = ax.text(
            (x0 + x1) / 2, (y0 + y1) / 2, label["text"], ha="center", va="center",
            fontsize=12, fontweight="bold" if label.get("bold") else "normal",
            color=label.get("color", "#14171A"), zorder=5,
        )
        extent = text.get_window_extent(renderer)
        fit = min(0.99 * (x1 - x0) / extent.width, 0.99 * (y1 - y0) / extent.height)
        text.set_fontsize(min(12 * fit, label.get("size", 16)))


def build(output, dpi=DPI):
    spec = json.loads((HERE / "method_layout.json").read_text(encoding="utf-8"))
    plt.rcParams.update({
        "font.family": ["Arial Narrow", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()
    pixels_to_points = 72 / DPI
    for element in spec["geometry"]:
        kind = element["type"]
        if kind == "box":
            draw_box(ax, element, pixels_to_points)
        elif kind == "grid":
            draw_grid(ax, element, pixels_to_points)
        elif kind in {"arrow", "curve"}:
            draw_arrow(ax, element, pixels_to_points)
        elif kind == "circle":
            ax.add_patch(Circle(element["center"], element["radius"],
                                color=element["fill"], lw=0, zorder=4))
        else:
            raise ValueError(f"Unknown diagram element: {kind}")
    fig.canvas.draw()
    draw_labels(ax, spec["labels"], fig.canvas.get_renderer())
    fig.savefig(output, dpi=dpi, metadata={"Title": "BuresMomentum method"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=HERE / "fig_buresmomentum_update_detailed.png")
    parser.add_argument("--dpi", type=float, default=1.5 * DPI,
                        help="raster resolution; ignored for vector formats")
    args = parser.parse_args()
    build(args.output, args.dpi)
