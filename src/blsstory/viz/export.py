"""
Build every story chart in its default view, and export static versions (PNG + vector PDF)
for the LaTeX report.

    python -m blsstory.viz.export        (or: make figures)
"""
from __future__ import annotations

from pathlib import Path

from .. import config as C
from .. import data
from .. import story as S
from . import place as P
from . import position as O
from . import theme as T
from . import time as V
from .common import Chart


def build_default_charts() -> dict[str, Chart]:
    w, q, tot = data.ts(), data.table("qcew_county"), data.table("qcew_county_total")
    gap, nat, msa = data.table("task3_gap"), data.table("oews_nat_detailed"), data.table("oews_msa_detailed")
    return {
        "A1": V.wages_vs_prices(w), "A2": V.real_wage_change(w), "A3": V.calendar_heatmap(w),
        "A4": V.jolts_small_multiples(w), "A5": V.jolts_annual_bars(w), "A6": V.real_pay_race(w),
        "P1": P.county_map(q, data.counties_geojson()), "P2": P.violin_weighted(q, gap),
        "P3": P.dumbbell_gap(gap), "P4": P.concentration_curve(q, tot), "P5": P.state_histogram(q),
        "P6": P.state_scatter(q), "O1": O.pay_ladder(nat), "O2": O.cluster_premium(msa),
        **_model_charts(),
    }


def _model_charts() -> dict[str, Chart]:
    """Act 4 charts read the saved model artifacts (run `make model` first)."""
    import pandas as pd

    from ..modeling import load_card
    from . import model as MV

    if not (C.MODELS_DIR / "model_card.json").exists():
        return {}
    card = load_card()
    cv = pd.read_csv(C.MODELS_DIR / "cv_results.csv")
    test = pd.read_csv(C.MODELS_DIR / "test_metrics.csv")
    imp = pd.read_csv(C.MODELS_DIR / "importance.csv")
    te = pd.read_parquet(C.MODELS_DIR / "test_predictions.parquet")
    return {"M1": MV.model_comparison(cv, test, card["best_key"]), "M2": MV.predicted_vs_actual(te, card["best_key"]),
            "M3": MV.importance(imp), "M4": MV.error_by_sector(te, card["best_key"])}


def export_all(out_dir: Path = C.FIGURES_DIR, width: int = 820, formats=("png", "pdf"),
               charts: dict[str, Chart] | None = None) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    charts = charts or build_default_charts()
    written = []
    for cid, ch in charts.items():
        fig = ch.fig
        fig.update_layout(width=width)
        T.add_source(fig, S.CHARTS[cid]["source"].split(".")[0])
        for fmt in formats:
            path = out_dir / f"{cid}.{fmt}"
            fig.write_image(path, scale=2 if fmt == "png" else 1)
            written.append(path)
    return written


if __name__ == "__main__":
    for p in export_all():
        print("wrote", p.relative_to(C.PROJECT_ROOT))
