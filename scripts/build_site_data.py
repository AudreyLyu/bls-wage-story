"""Write docs/data.js for the project page from the processed tables, so the page shows the same numbers as the paper."""
import json
import re
import shutil

import pandas as pd

from blsstory import config as C
from blsstory import data

g = data.table("task3_gap")
g = g[g["industry_label"] != "Total_All_Industries"]
rows = [dict(name=C.SECTOR_NAMES[r.industry_label], county=round(r.unweighted_median), worker=round(r.weighted_avg),
             gap=round(r.gap_pct)) for r in g.itertuples()]
pd.DataFrame(rows).sort_values("worker", ascending=False).to_csv(C.PROJECT_ROOT / "docs" / "sector_averages.csv", index=False)
(C.PROJECT_ROOT / "docs" / "data.js").write_text("const SECTORS = " + json.dumps(rows, indent=1) + ";\n")
shutil.copy(C.PROJECT_ROOT / "reports" / "report" / "report.pdf", C.PROJECT_ROOT / "docs" / "paper.pdf")
print(f"docs/data.js: {len(rows)} sectors")

# Single panels of the paper's figures, redrawn at page size (the page supplies the headings).
import matplotlib.pyplot as plt  # noqa: E402

from blsstory import paperfig as P  # noqa: E402

P._panel = lambda *_: None
P.SCALE = 1.45
plt.rcParams.update(P.RC)
plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
                     "legend.fontsize": 10.5, "axes.linewidth": 0.9, "svg.fonttype": "path"})
# The paper keeps its own colours; the page uses the greyed hues of the site.
PAGE = {"#191919": "#2f2926", "#000000": "#2f2926", "#666666": "#6b615a", "#a3a3a3": "#a39a90", "#cfcece": "#ddd0c8", "#ececec": "#ece6dd", "#f1f1f1": "#f3ebe6",
        "#257de0": "#a3604f", "#0f4d92": "#a3604f", "#3775ba": "#bd8a7c", "#42949e": "#d6b5aa", "#b64342": "#6f7f88", "#e9a6a1": "#aab5bb"}
for name, draw, size in [("april2020", P.teaser_a, (5.8, 3.5)), ("clusters", P.position_c, (5.8, 3.3)),
                         ("models", P.model_a, (5.8, 3.1))]:
    fig, ax = plt.subplots(figsize=size)
    draw(ax)
    fig.tight_layout(pad=0.4)
    out = C.PROJECT_ROOT / "docs" / "img" / f"{name}.svg"
    fig.savefig(out)
    colours = PAGE | ({"#b64342": "#a3604f"} if name == "april2020" else {})
    out.write_text(re.sub(r"#[0-9a-fA-F]{6}", lambda m: colours.get(m[0].lower(), m[0]), out.read_text()))
    plt.close(fig)
