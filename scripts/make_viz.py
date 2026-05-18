"""Generate result.png: P@10 bar plot + per-query heatmap + top-3 examples table."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    runs = ROOT / "runs"
    out = ROOT / "assets"
    out.mkdir(exist_ok=True)
    with open(runs / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)

    per_query = metrics["per_query"]
    queries = [pq["query"] for pq in per_query]
    bm25_p = np.array([pq["bm25_p10"] for pq in per_query]) * 100
    dense_p = np.array([pq["dense_p10"] for pq in per_query]) * 100
    rrf_p = np.array([pq["rrf_p10"] for pq in per_query]) * 100

    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.2], width_ratios=[1, 1.5])

    ax_bar = fig.add_subplot(gs[0, 0])
    names = ["BM25", "Dense", "RRF"]
    means = [metrics["mean_p10"]["bm25"] * 100, metrics["mean_p10"]["dense"] * 100,
             metrics["mean_p10"]["rrf"] * 100]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    bars = ax_bar.bar(names, means, color=colors)
    ax_bar.set_ylabel("Mean Precision@10 (%)")
    ax_bar.set_ylim(0, max(means) * 1.25)
    ax_bar.set_title(f"Mean P@10 over {metrics['n_queries']} queries\n(vs cross-encoder pseudo-relevance)")
    for b, v in zip(bars, means, strict=False):
        ax_bar.text(b.get_x() + b.get_width()/2, v + 1, f"{v:.1f}%", ha="center", fontsize=11)
    ax_bar.grid(axis="y", alpha=0.3)

    ax_lat = fig.add_subplot(gs[1, 0])
    lat = metrics["latency_ms"]
    lat_vals = [lat["bm25"], lat["dense"], lat["rrf"]]
    ax_lat.bar(names, lat_vals, color=colors)
    ax_lat.set_ylabel("Latency per query (ms)")
    ax_lat.set_title(f"Search latency on {metrics['n_docs']} docs")
    for i, v in enumerate(lat_vals):
        ax_lat.text(i, v + max(lat_vals) * 0.02, f"{v:.1f} ms", ha="center", fontsize=10)
    ax_lat.grid(axis="y", alpha=0.3)

    ax_hm = fig.add_subplot(gs[0:, 1])
    data = np.stack([bm25_p, dense_p, rrf_p], axis=0)
    im = ax_hm.imshow(data, cmap="RdYlGn", aspect="auto", vmin=0, vmax=100)
    ax_hm.set_yticks(range(3)); ax_hm.set_yticklabels(names)
    ax_hm.set_xticks(range(len(queries)))
    ax_hm.set_xticklabels([q if len(q) < 35 else q[:32] + "..." for q in queries],
                          rotation=70, ha="right", fontsize=8)
    ax_hm.set_title("Per-query Precision@10 (%)")
    for i in range(3):
        for j in range(len(queries)):
            ax_hm.text(j, i, f"{data[i,j]:.0f}", ha="center", va="center", fontsize=7,
                       color="black" if 20 < data[i, j] < 80 else "white")
    fig.colorbar(im, ax=ax_hm, fraction=0.025, label="P@10 (%)")

    fig.suptitle("hybrid-rrf-search: BM25 + Dense + RRF on arXiv abstracts", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "result.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out / 'result.png'}")

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.axis("off")

    def box(x, y, w, h, label, color):
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.07",
                                            edgecolor=color, facecolor="white", linewidth=2))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=10, color=color)

    box(0.02, 0.50, 0.12, 0.25, "query", "#444")
    box(0.18, 0.70, 0.18, 0.20, "BM25\n(rank-bm25)", "#1f77b4")
    box(0.18, 0.30, 0.18, 0.20, "Dense\n(MiniLM-L6)", "#ff7f0e")
    box(0.42, 0.50, 0.14, 0.25, "top-30\nlists", "#888")
    box(0.60, 0.50, 0.16, 0.25, "RRF\nk=60", "#2ca02c")
    box(0.80, 0.50, 0.17, 0.25, "fused ranking", "#444")
    for s, e in [((0.14, 0.78), (0.18, 0.80)), ((0.14, 0.42), (0.18, 0.40)),
                 ((0.36, 0.80), (0.42, 0.65)), ((0.36, 0.40), (0.42, 0.58)),
                 ((0.56, 0.62), (0.60, 0.62)), ((0.76, 0.62), (0.80, 0.62))]:
        ax.annotate("", xy=e, xytext=s, arrowprops=dict(arrowstyle="->", color="#555"))

    ax.text(0.5, 0.95, "Architecture: hybrid retrieval with Reciprocal Rank Fusion",
            ha="center", fontsize=12, weight="bold")
    ax.text(0.5, 0.10, "Score(d) = sum over rankers of 1 / (60 + rank(d))",
            ha="center", fontsize=10, color="#555", family="monospace")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out / "architecture.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out / 'architecture.png'}")


if __name__ == "__main__":
    main()
