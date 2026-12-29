"""Shared chart plumbing: the (figure, table) result type and collision-free direct labels."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import plotly.graph_objects as go

from . import theme as T


@dataclass
class Chart:
    """Every chart function returns the figure AND the tidy table behind it (table view)."""
    fig: go.Figure
    table: pd.DataFrame

    # Animated updates come from dcc.Graph(animate=True, animation_options=...) in app/components.py, not from
    # layout.transition: a transition on the figure makes Plotly.react fail on multi-axis figures (e.g. A4).


def direct_labels(fig: go.Figure, points: list[dict], y_range: tuple[float, float],
                  plot_px: float = 340, min_gap_px: float = 17, x_offset_px: int = 14,
                  row=None, col=None) -> None:
    """
    End-of-line labels that never overlap: labels are spread apart vertically (1-D repel)
    and, when moved, joined to their line-end by a thin leader line (dataviz rule:
    don't stack colliding labels, connect them).

    points: [{"x": .., "y": .., "text": "..", "color": "#hex"}]
    """
    if not points:
        return
    lo, hi = y_range
    px_per_unit = plot_px / (hi - lo) if hi > lo else 1.0
    pts = sorted(points, key=lambda p: p["y"])
    pos = [p["y"] * px_per_unit for p in pts]
    for _ in range(50):  # relax until every neighbour pair is at least min_gap apart
        moved = False
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < min_gap_px:
                push = (min_gap_px - (pos[i] - pos[i - 1])) / 2
                pos[i - 1] -= push
                pos[i] += push
                moved = True
        if not moved:
            break
    kw = {} if row is None else dict(row=row, col=col)
    for p, py in zip(pts, pos, strict=True):
        dy = py - p["y"] * px_per_unit
        fig.add_annotation(
            x=p["x"], y=p["y"], ax=x_offset_px, ay=-dy, axref="pixel", ayref="pixel",
            text=f"<span style='color:{p['color']}'>■</span> {p['text']}",
            showarrow=True, arrowhead=0, arrowwidth=1, arrowcolor=T.AXIS,
            xanchor="left", font=dict(size=12, color=T.INK), standoff=3, **kw,
        )
