"""Rebuild the three figures in this folder. Usage: python figures/make_figures.py (needs matplotlib).

Values are the authoritative numbers from the evaluation run (results/call_model_comparison.csv)
and the gold-set construction in notebooks/01_synthetic_data_and_gold_set.ipynb.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

OUT = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
TEAL, AMBER, RED, GREY, PURPLE = "#0d9488", "#d97706", "#dc2626", "#9ca3af", "#7c3aed"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def data_pipeline():
    steps = ["1,500 scenario\nrecipes", "Haiku writes\ntranscripts", "Split: 100 gold\n/ 1,400 train",
             "Haiku labels\ngold", "Sonnet judges\ndisagreements"]
    fig, ax = plt.subplots(figsize=(9.6, 1.5)); ax.set_xlim(0, len(steps)); ax.set_ylim(0, 1); ax.axis("off")
    for i, s in enumerate(steps):
        for fc, ec, a in ((TEAL, "none", 0.12), ("none", TEAL, 1)):
            ax.add_patch(FancyBboxPatch((i + 0.06, 0.22), 0.80, 0.56, boxstyle="round,pad=0.02,rounding_size=0.08",
                                        fc=fc, ec=ec, alpha=a, lw=1.4))
        ax.text(i + 0.46, 0.5, s, ha="center", va="center", fontsize=8.6, color=INK)
        if i < len(steps) - 1:
            ax.annotate("", xy=(i + 1.05, 0.5), xytext=(i + 0.88, 0.5), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))
    save(fig, "data_pipeline")


def gold_label_provenance():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.6), gridspec_kw={"width_ratios": [1.1, 1]})
    src = ["Haiku & recipe\nagreed", "Haiku only\n(recipe silent)", "Sonnet\nruling", "Recipe\nfallback"]
    v = [410, 211, 101, 78]
    b = axes[0].barh(src[::-1], v[::-1], color=[GREY, AMBER, PURPLE, TEAL][::-1], zorder=2)
    for r, val in zip(b, v[::-1]):
        axes[0].text(val + 8, r.get_y() + r.get_height() / 2, str(val), va="center", fontsize=8, fontweight="bold")
    axes[0].set_xlim(0, 480); axes[0].xaxis.grid(True, color=GRID)
    axes[0].set_title("Provenance of the 800 gold field labels", fontsize=9.5)
    s, sv = ["Sided with\nHaiku", "Sided with\nrecipe", "Neither"], [68, 23, 43]
    bars = axes[1].bar(s, sv, color=[AMBER, TEAL, RED], width=0.62, zorder=2)
    for r, val in zip(bars, sv):
        axes[1].text(r.get_x() + r.get_width() / 2, val + 1, str(val), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[1].set_ylim(0, 80); axes[1].yaxis.grid(True, color=GRID, zorder=0); axes[1].set_axisbelow(True)
    axes[1].set_title("Sonnet rulings on 134 disagreements", fontsize=9.5)
    save(fig, "gold_label_provenance")


def per_field_accuracy():
    f = ["Intent", "Sent.\nstart", "Sent.\nend", "Resolved", "Greeting", "Verif.", "Empathy", "Compl."]
    runs = {"Untrained 1.7B": ([0.61, 0.62, 0.46, 0.48, 0.0, 0.47, 0.44, 0.12], GREY),
            "A: labels (1.7B)": ([0.89, 0.86, 0.91, 0.94, 0.98, 0.82, 0.92, 0.89], TEAL),
            "B: rationale + labels (1.7B)": ([0.84, 0.82, 0.92, 0.93, 0.98, 0.77, 0.90, 0.87], AMBER),
            "C: labels (4B)": ([0.90, 0.84, 0.91, 0.93, 0.99, 0.79, 0.87, 0.90], PURPLE)}
    fig, ax = plt.subplots(figsize=(9, 2.9)); x = np.arange(len(f)); w = 0.2
    for k, (n, (v, c)) in enumerate(runs.items()):
        ax.bar(x + (k - 1.5) * w, v, w, color=c, label=n, zorder=2)
    ax.set_xticks(x, f); ax.set_ylim(0, 1.05); ax.yaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
    ax.set_ylabel("Accuracy on 100 gold calls")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.17), fontsize=8)
    save(fig, "per_field_accuracy")


if __name__ == "__main__":
    data_pipeline(); gold_label_provenance(); per_field_accuracy()
    print("wrote", sorted(p for p in os.listdir(OUT) if p.endswith(".png")))
