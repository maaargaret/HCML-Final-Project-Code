# Trade-off plots: performance vs interpretability.
# Reads combined_results.csv from the main pipeline, so no SHAP/Quantus rerun needed.
# Makes fig5 (scatter of F1 vs a combined interpretability score) and
# fig6 (F1 vs each individual metric).

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# config
RESULTS_DIR = "./hcml_results"   # folder with combined_results.csv
PERF_AXIS = "F1↑"                 # y-axis, can also be "Accuracy↑" or "Precision↑"

CSV = os.path.join(RESULTS_DIR, "combined_results.csv")
df = pd.read_csv(CSV, index_col="model")

# the metric columns end in an up/down arrow; everything else is performance
PERF_COLS = ["Accuracy↑", "F1↑", "Precision↑"]
INTERP_COLS = [c for c in df.columns if c not in PERF_COLS and (c.endswith("↑") or c.endswith("↓"))]

def normalise(col):
    # scale to 0-1 across models, flipped so higher always means more interpretable
    v = df[col].astype(float).values
    lo, hi = np.nanmin(v), np.nanmax(v)
    z = np.full_like(v, 0.5) if hi == lo else (v - lo) / (hi - lo)
    return (1 - z) if col.endswith("↓") else z

# composite interpretability index = mean of normalised metrics
interp_index = np.nanmean(np.column_stack([normalise(c) for c in INTERP_COLS]), axis=1)
df["Interpretability"] = interp_index

# styling: colour by family, marker by complexity tier
SHADES = {"LR": "#2980b9", "DT": "#e67e22", "RF": "#27ae60", "SVC": "#8e44ad", "XGB": "#e74c3c"}
TIER_MARKER = {"simple": "o", "medium": "s", "complex": "^"}
fam  = lambda n: n.split("_")[0]
tier = lambda n: n.split("_")[1]

# Fig 5 - headline trade-off scatter
fig, ax = plt.subplots(figsize=(10, 7))
for name in df.index:
    ax.scatter(df.loc[name, "Interpretability"], df.loc[name, PERF_AXIS],
               c=SHADES[fam(name)], marker=TIER_MARKER[tier(name)],
               s=160, edgecolor="white", linewidth=1.2, zorder=3)
    ax.annotate(name, (df.loc[name, "Interpretability"], df.loc[name, PERF_AXIS]),
                xytext=(6, 4), textcoords="offset points", fontsize=7)

ax.set_xlabel("Interpretability  (composite Quantus index, higher = more interpretable)", fontsize=10)
ax.set_ylabel(f"Performance  ({PERF_AXIS.rstrip('↑↓')})", fontsize=10)
ax.set_title("Complexity / Interpretability Trade-off", fontsize=13, fontweight="bold")
ax.grid(alpha=0.25, zorder=0)
ax.margins(x=0.12)   # headroom so point labels near the edges don't clip

from matplotlib.lines import Line2D
fam_leg  = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=10, label=f)
            for f, c in SHADES.items()]
tier_leg = [Line2D([0], [0], marker=m, color="gray", linestyle="", markersize=9, label=t)
            for t, m in TIER_MARKER.items()]
leg1 = ax.legend(handles=fam_leg, title="Model", loc="lower left", fontsize=8, title_fontsize=8)
ax.add_artist(leg1)
ax.legend(handles=tier_leg, title="Complexity", loc="lower right", fontsize=8, title_fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "fig5_tradeoff.png"), dpi=150, bbox_inches="tight")
plt.close()

# Fig 6 - performance vs each individual metric
n = len(INTERP_COLS)
fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.5), sharey=True)
fig.suptitle(f"{PERF_AXIS.rstrip('↑↓')} vs each interpretability metric", fontsize=13, fontweight="bold")
for ax, col in zip(np.atleast_1d(axes), INTERP_COLS):
    for name in df.index:
        ax.scatter(df.loc[name, col], df.loc[name, PERF_AXIS],
                   c=SHADES[fam(name)], marker=TIER_MARKER[tier(name)],
                   s=110, edgecolor="white", linewidth=1, zorder=3)
    ax.set_xlabel(col, fontsize=9)
    ax.grid(alpha=0.25, zorder=0)
np.atleast_1d(axes)[0].set_ylabel(PERF_AXIS.rstrip("↑↓"), fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "fig6_tradeoff_panels.png"), dpi=150, bbox_inches="tight")
plt.close()

print("Saved fig5_tradeoff.png and fig6_tradeoff_panels.png to", os.path.abspath(RESULTS_DIR))
print("\nComposite interpretability index (higher = more interpretable):")
print(df["Interpretability"].round(3).sort_values(ascending=False).to_string())