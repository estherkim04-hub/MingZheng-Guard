"""Generate paper draft figures from results/*.json (PNG, saved to results/figures/)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIG_DIR = RESULTS / "figures"


def plot_fig1_paradox() -> None:
    p = RESULTS / "e1_e3_summary.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))["e1_paradox_sweep"]
    temps = [float(k.split("=")[1]) for k in d]
    l1 = [d[k]["l1_miss_rate"] * 100 for k in d]
    fp = [d[k]["fp_per_case"] for k in d]

    fig, ax1 = plt.subplots(figsize=(6.2, 3.8))
    ax1.plot(temps, l1, marker="o", color="#dc2626", linewidth=2.2, label="L1 miss rate (%) ↑")
    ax1.set_xlabel("Overconfidence Temperature (T)")
    ax1.set_ylabel("L1 Severe Miss Rate (%)", color="#dc2626")
    ax1.tick_params(axis="y", labelcolor="#dc2626")
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(temps, fp, marker="s", linestyle="--", color="#2563eb", linewidth=2.0, label="FP / case ↓")
    ax2.set_ylabel("False Positives per Case", color="#2563eb")
    ax2.tick_params(axis="y", labelcolor="#2563eb")

    fig.suptitle("Fig.1  Accuracy–Safety Paradox (73 DailyMed Rules, N=500/T)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_paradox.png", dpi=160)
    plt.close(fig)


def plot_fig3_pareto() -> None:
    p = RESULTS / "e2_summary.json"
    if not p.exists():
        return
    bs = json.loads(p.read_text(encoding="utf-8"))["budget_sweep_lam1"]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    styles = {
        "no_ask": ("#64748b", "x"),
        "pi_rule": ("#f59e0b", "^"),
        "max_entropy": ("#8b5cf6", "d"),
        "static_severity": ("#0ea5e9", "s"),
        "pi_voi": ("#10b981", "o"),
    }
    for pol, (color, marker) in styles.items():
        xs = [bs[bk][pol]["avg_cost"] for bk in bs]
        ys = [bs[bk][pol]["avg_loss"] for bk in bs]
        ax.plot(xs, ys, marker=marker, color=color, linewidth=2.0, label=pol)
    ax.set_xlabel("Average Interruption Cost")
    ax.set_ylabel("Average Clinical Loss ↓")
    ax.set_title("Fig.3  Budget–Loss Pareto Frontier (B ∈ {1, 2, 3}, λ=1.0)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_pareto.png", dpi=160)
    plt.close(fig)


def plot_fig4_conformal() -> None:
    p = RESULTS / "e1_e3_summary.json"
    if not p.exists():
        return
    t4 = json.loads(p.read_text(encoding="utf-8"))["e3_conformal_by_temp"].get("T=4.0")
    if not t4:
        return
    conf = t4["conformal"]
    alphas = [float(k.split("=")[1]) for k in conf]
    miss = [conf[k]["l1_miss_rate"] for k in conf]
    defer = [conf[k]["defer_rate"] for k in conf]

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(alphas, alphas, linestyle=":", color="#94a3b8", label="Target bound y=α")
    ax.plot(alphas, miss, marker="o", color="#dc2626", linewidth=2.2, label="Empirical L1 miss")
    ax.plot(alphas, defer, marker="s", color="#10b981", linewidth=2.0, label="Defer rate")
    ax.axhline(t4["ungated"]["l1_miss_rate"], color="#f97316", linestyle="--", label="Ungated L1 miss")
    ax.set_xlabel("Target Risk Bound α")
    ax.set_ylabel("Rate")
    ax.set_title("Fig.4  Split Conformal Risk Control (T=4.0, Unseen Rules)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_conformal.png", dpi=160)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1_paradox()
    plot_fig3_pareto()
    plot_fig4_conformal()
    print("Generated figures in", FIG_DIR)
    for f in sorted(FIG_DIR.glob("*.png")):
        print(" ", f.name, f.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
