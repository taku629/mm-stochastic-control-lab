"""Command-line interface for mm-stochastic-control-lab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mmlab.hawkes import HawkesParams, fit_hawkes_mle, simulate_hawkes_ogata
from mmlab.plots import save_all_figures
from mmlab.quoting import MMConfig, run_mm_comparison
from mmlab.toxicity import ToxicityMetrics, compute_kyle_lambda, compute_roll_spread, compute_vpin


def _simulate_toxic_order_flow(seed: int = 42) -> ToxicityMetrics:
    rng = np.random.default_rng(seed)
    n_trades = 4000
    # Alternating calm noise flow & informed directional burst
    signs = rng.choice([-1.0, 1.0], size=n_trades)
    signs[1200:1800] = np.where(rng.uniform(size=600) < 0.82, 1.0, -1.0)
    signs[2600:3100] = np.where(rng.uniform(size=500) < 0.80, -1.0, 1.0)
    vols = rng.uniform(5.0, 25.0, size=n_trades)
    signed_vols = signs * vols

    # Aggregate into 20-trade bars for Kyle's lambda & Roll spread
    n_bars = n_trades // 20
    ofi_bars = signed_vols[: n_bars * 20].reshape(n_bars, 20).sum(axis=1)
    dp_bars = 0.0012 * ofi_bars + rng.normal(0.0, 0.08, size=n_bars)
    # Add bid-ask bounce for Roll spread
    bounce = 0.03 * rng.choice([-1.0, 1.0], size=n_bars + 1)
    dp_obs = dp_bars + np.diff(bounce)

    vpin = compute_vpin(signed_vols, bucket_size=150.0, window=15)
    kyle_lam, kyle_r2 = compute_kyle_lambda(dp_bars, ofi_bars)
    roll_sp = compute_roll_spread(dp_obs)
    return ToxicityMetrics(
        vpin_series=vpin,
        mean_vpin=float(np.mean(vpin)),
        max_vpin=float(np.max(vpin)),
        kyle_lambda=kyle_lam,
        kyle_r2=kyle_r2,
        roll_spread=roll_sp,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mmlab",
        description="Optimal Market Making (Avellaneda-Stoikov/GLFT), Hawkes MLE, and VPIN/Kyle toxicity.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    run_p = sub.add_parser("run", help="Run full stochastic control MM, Hawkes, and toxicity pipeline")
    run_p.add_argument("--episodes", type=int, default=500)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--figures-dir", type=str, default="docs/figures")
    run_p.add_argument("--out", type=str, default="results")

    args = parser.parse_args(argv)
    if args.cmd != "run":
        return 1

    # 1. Hawkes process Ogata simulation + exact O(N) MLE recovery
    true_hawkes = HawkesParams(mu=1.2, alpha=0.85, beta=1.50)
    horizon = 400.0
    events = simulate_hawkes_ogata(true_hawkes, horizon=horizon, seed=args.seed)
    h_fit = fit_hawkes_mle(events, horizon=horizon)

    # 2. Order-flow toxicity diagnostics (VPIN, Kyle's lambda, Roll spread)
    tox = _simulate_toxic_order_flow(seed=args.seed)

    # 3. Stochastic control market-making comparison
    cfg = MMConfig(n_episodes=args.episodes, seed=args.seed)
    summaries = run_mm_comparison(cfg)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = save_all_figures(events, true_hawkes, h_fit, tox, summaries, args.figures_dir)

    payload = {
        "hawkes": {
            "true": {"mu": true_hawkes.mu, "alpha": true_hawkes.alpha, "beta": true_hawkes.beta},
            "fitted": {
                "mu": h_fit.params.mu,
                "alpha": h_fit.params.alpha,
                "beta": h_fit.params.beta,
                "branching_ratio": h_fit.params.branching_ratio,
                "ks_pvalue": h_fit.ks_pvalue,
                "n_events": h_fit.n_events,
            },
        },
        "toxicity": {
            "mean_vpin": tox.mean_vpin,
            "max_vpin": tox.max_vpin,
            "kyle_lambda": tox.kyle_lambda,
            "kyle_r2": tox.kyle_r2,
            "roll_spread": tox.roll_spread,
        },
        "mm_strategies": [
            {
                "strategy": s.strategy,
                "mean_pnl": s.mean_pnl,
                "std_pnl": s.std_pnl,
                "sharpe": s.sharpe,
                "std_terminal_inv": s.std_terminal_inv,
                "mean_fills": s.mean_fills,
            }
            for s in summaries
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== mm-stochastic-control-lab Summary ===")
    print(
        f"Hawkes MLE ({h_fit.n_events} events): mu={h_fit.params.mu:.3f} (true {true_hawkes.mu}), "
        f"alpha={h_fit.params.alpha:.3f} (true {true_hawkes.alpha}), "
        f"beta={h_fit.params.beta:.3f} (true {true_hawkes.beta}) | "
        f"Branching={h_fit.params.branching_ratio:.3f} | KS p-val={h_fit.ks_pvalue:.3f}"
    )
    print(
        f"Toxicity Diagnostics : Mean VPIN={tox.mean_vpin:.3f} | Peak VPIN={tox.max_vpin:.3f} | "
        f"Kyle's lambda={tox.kyle_lambda:.5f} (R^2={tox.kyle_r2:.3f}) | Roll Spread={tox.roll_spread:.4f}"
    )
    print("Market Making Comparison (with Informed Toxic Flow):")
    for s in summaries:
        print(
            f"  - {s.strategy:<20s}: Mean=${s.mean_pnl:+6.2f} | Std=${s.std_pnl:5.2f} | "
            f"Sharpe={s.sharpe:5.2f} | Std(q_T)={s.std_terminal_inv:4.2f} | Fills={s.mean_fills:5.1f}"
        )
    print(f"Saved {len(figs)} SVG figures to {args.figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
