"""Publication-quality SVG figures for mm-stochastic-control-lab."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mmlab.hawkes import HawkesFitResult, HawkesParams
from mmlab.quoting import MMSummary
from mmlab.toxicity import ToxicityMetrics


def save_all_figures(
    hawkes_events: np.ndarray,
    hawkes_true: HawkesParams,
    hawkes_fit: HawkesFitResult,
    tox: ToxicityMetrics,
    summaries: list[MMSummary],
    out_dir: str | Path,
) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Hawkes Self-Exciting Intensity & MLE Fit
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    t_grid = np.linspace(0.0, min(60.0, float(hawkes_events[-1])), 400)
    lam_grid = np.full_like(t_grid, hawkes_fit.params.mu)
    for ti in hawkes_events:
        if ti > t_grid[-1]:
            break
        mask = t_grid >= ti
        lam_grid[mask] += hawkes_fit.params.alpha * np.exp(-hawkes_fit.params.beta * (t_grid[mask] - ti))

    ax1.plot(t_grid, lam_grid, color="#1f77b4", lw=1.6, label="Fitted Intensity λ(t)")
    ax1.axhline(hawkes_fit.params.mu, color="#666666", lw=1.0, ls="--", label=f"Baseline μ={hawkes_fit.params.mu:.2f}")
    ax1.set_title(
        f"Hawkes Order-Flow Intensity (Branching n={hawkes_fit.params.branching_ratio:.2f}, KS p={hawkes_fit.ks_pvalue:.2f})"
    )
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Arrival Intensity λ(t)")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.5)

    # Interarrival histogram vs Exponential baseline (showing clustering!)
    ia = np.diff(hawkes_events)
    ax2.hist(ia, bins=40, density=True, alpha=0.75, color="#ff7f0e", range=(0.0, np.percentile(ia, 97)), label="Hawkes Interarrivals")
    x_ia = np.linspace(0.0, np.percentile(ia, 97), 200)
    mean_rate = 1.0 / np.mean(ia)
    ax2.plot(x_ia, mean_rate * np.exp(-mean_rate * x_ia), color="#111111", lw=1.8, ls="--", label="Poisson (Memoryless)")
    ax2.set_title("Order-Flow Clustering vs Memoryless Poisson")
    ax2.set_xlabel("Interarrival Time Δt")
    ax2.set_ylabel("Density")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.5)

    p1 = out / "hawkes_order_flow.svg"
    fig.tight_layout()
    fig.savefig(p1, format="svg")
    plt.close(fig)
    saved.append(p1)

    # 2. MM Terminal P&L Distribution & Terminal Inventory Distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    colors = ["#7f7f7f", "#1f77b4", "#2ca02c", "#d62728"]
    for s, c in zip(summaries, colors, strict=False):
        ax1.hist(s.terminal_pnl, bins=30, density=True, alpha=0.32, color=c, edgecolor=c, lw=1.1, label=f"{s.strategy} (SR={s.sharpe:.2f})")
    ax1.axvline(0.0, color="#111111", lw=1.0, ls="--")
    ax1.set_title("Terminal P&L Distribution Across MM Control Policies")
    ax1.set_xlabel("Session P&L ($)")
    ax1.set_ylabel("Density")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)

    for s, c in zip(summaries, colors, strict=False):
        ax2.hist(s.terminal_inv, bins=25, density=True, alpha=0.32, color=c, edgecolor=c, lw=1.1, label=f"{s.strategy} (σ_q={s.std_terminal_inv:.1f})")
    ax2.axvline(0.0, color="#111111", lw=1.0, ls="--")
    ax2.set_title("Terminal Inventory Control (HJB Skew vs Symmetric)")
    ax2.set_xlabel("Terminal Inventory q_T (shares)")
    ax2.set_ylabel("Density")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)

    p2 = out / "mm_pnl_inventory.svg"
    fig.tight_layout()
    fig.savefig(p2, format="svg")
    plt.close(fig)
    saved.append(p2)

    # 3. Sample Episode Inventory Trajectory & VPIN Toxicity Series
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    steps = np.arange(len(summaries[0].sample_inv))
    for s, c in zip(summaries, colors, strict=False):
        ax1.plot(steps, s.sample_inv, lw=1.7, color=c, label=s.strategy)
    ax1.axhline(0.0, color="#333333", lw=0.8)
    ax1.set_title("Sample Session Inventory Path q_t")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Inventory (shares)")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)

    ax2.plot(np.arange(len(tox.vpin_series)), tox.vpin_series, color="#d62728", lw=1.8, label=f"VPIN (mean={tox.mean_vpin:.2f}, max={tox.max_vpin:.2f})")
    ax2.axhline(tox.mean_vpin, color="#333333", lw=1.0, ls="--")
    ax2.set_title(f"Order-Flow Toxicity VPIN (Kyle's λ={tox.kyle_lambda:.4f}, R²={tox.kyle_r2:.2f})")
    ax2.set_xlabel("Volume Bucket")
    ax2.set_ylabel("VPIN")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8.5)

    p3 = out / "toxicity_vpin_trajectory.svg"
    fig.tight_layout()
    fig.savefig(p3, format="svg")
    plt.close(fig)
    saved.append(p3)

    return saved
