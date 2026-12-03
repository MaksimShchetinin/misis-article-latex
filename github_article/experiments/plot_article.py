"""Draw the article's vector figures from the saved data."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

raw = pd.read_csv(ROOT / "results/baseline/metrics.csv").set_index("run")
html = pd.read_csv(ROOT / "results/html/metrics.csv").set_index("run")
labels = ["Удал. 101", "Удал. 102", "Удал. 103", "Иниц. 201", "Иниц. 202", "Иниц. 203"]
runs = raw.index[1:]
y = np.arange(len(runs))
fig, ax = plt.subplots(figsize=(3.42, 2.37), layout="constrained")
ax.hlines(y, raw.loc[runs, "ari"], html.loc[runs, "ari"], color="#9dabb4", linewidth=1.5)
ax.scatter(raw.loc[runs, "ari"], y, color="#264873", marker="o", s=22, label="Исходный текст", zorder=3)
ax.scatter(html.loc[runs, "ari"], y, color="#ab591f", marker="D", s=20, label="Очистка HTML", zorder=3)
ax.axhline(2.5, color="#c5c8ca", linewidth=0.8, linestyle="--")
ax.set(yticks=y, yticklabels=labels, xlim=(0, 0.6), xlabel="ARI относительно базы в своём условии")
ax.invert_yaxis()
ax.grid(axis="x", alpha=0.27)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
fig.savefig(ROOT / "figures/article_ari.pdf")
plt.close(fig)

paths = (ROOT / "results/baseline/cluster_sizes.csv", ROOT / "results/html/cluster_sizes.csv")
counts = []
for path in paths:
    frame = pd.read_csv(path)
    counts.append(frame.loc[frame.run == "base"].sort_values("aligned_cluster").n_holdout.to_numpy())
fig, ax = plt.subplots(figsize=(3.42, 2.12), layout="constrained")
x = np.arange(4)
for offset, count, label, color in zip((-0.19, 0.19), counts,
        ("Исходный текст", "Очистка HTML"), ("#264873", "#ab591f")):
    bars = ax.bar(x + offset, sorted(count, reverse=True), width=0.36, label=label, color=color)
    ax.bar_label(bars, padding=1, fontsize=7)
ax.set(xticks=x, xticklabels=["1", "2", "3", "4"], xlabel="Ранг кластера по размеру",
       ylabel="Документы", ylim=(0, 580))
ax.grid(axis="y", alpha=0.22)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
fig.savefig(ROOT / "figures/article_cluster_sizes.pdf")
plt.close(fig)
