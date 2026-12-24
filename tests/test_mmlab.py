"""Tests for Hawkes MLE, VPIN/Kyle toxicity, and Avellaneda-Stoikov / GLFT market making."""

from __future__ import annotations

import numpy as np

from mmlab.hawkes import HawkesParams, fit_hawkes_mle, simulate_hawkes_ogata
from mmlab.quoting import (
    MMConfig,
    avellaneda_stoikov_quotes,
    glft_asymptotic_quotes,
    run_mm_comparison,
)
from mmlab.toxicity import compute_kyle_lambda, compute_roll_spread, compute_vpin


def test_hawkes_simulation_and_mle_recovery() -> None:
    true_p = HawkesParams(mu=1.2, alpha=0.80, beta=1.50)
    events = simulate_hawkes_ogata(true_p, horizon=500.0, seed=7)
    assert len(events) > 800
    assert np.all(np.diff(events) > 0.0)

    fit = fit_hawkes_mle(events, horizon=500.0)
    assert abs(fit.params.branching_ratio - true_p.branching_ratio) < 0.12
    # Time-rescaling goodness-of-fit should not reject Exp(1)
    assert fit.ks_pvalue > 0.05


def test_vpin_kyle_lambda_and_roll_spread() -> None:
    rng = np.random.default_rng(11)
    calm = rng.choice([-10.0, 10.0], size=1000)
    toxic = np.where(rng.uniform(size=1000) < 0.90, 10.0, -10.0)
    vpin_calm = compute_vpin(calm, bucket_size=100.0, window=10)
    vpin_toxic = compute_vpin(toxic, bucket_size=100.0, window=10)
    assert float(np.mean(vpin_toxic)) > float(np.mean(vpin_calm)) + 0.30

    ofi = rng.normal(0.0, 100.0, size=500)
    dp = 0.002 * ofi + rng.normal(0.0, 0.05, size=500)
    lam, r2 = compute_kyle_lambda(dp, ofi)
    assert abs(lam - 0.002) < 3e-4
    assert r2 > 0.85

    bounce = 0.05 * rng.choice([-1.0, 1.0], size=1000)
    assert compute_roll_spread(np.diff(bounce)) > 0.05


def test_hjb_quoting_skew_and_inventory_control() -> None:
    # Positive inventory must skew reservation price & quotes downward
    r_long, b_long, a_long = avellaneda_stoikov_quotes(100.0, +5.0, 0.5, sigma=2.0, gamma=0.15, k=1.5)
    r_flat, b_flat, a_flat = avellaneda_stoikov_quotes(100.0, 0.0, 0.5, sigma=2.0, gamma=0.15, k=1.5)
    assert r_long < r_flat
    assert b_long < b_flat and a_long < a_flat

    # GLFT hard inventory limit pushes bid far away when at +q_max
    b_cap, a_cap = glft_asymptotic_quotes(100.0, 12.0, sigma=2.0, gamma=0.15, k=1.5, q_max=12)
    assert 100.0 - b_cap >= 9.0
    assert a_cap > 100.0

    # Comparative MM backtest: AS and GLFT drastically cut terminal inventory variance & boost Sharpe
    summaries = {s.strategy: s for s in run_mm_comparison(MMConfig(n_episodes=300, seed=42))}
    assert summaries["avellaneda_stoikov"].std_terminal_inv < 0.65 * summaries["symmetric"].std_terminal_inv
    assert summaries["glft"].std_terminal_inv < 0.65 * summaries["symmetric"].std_terminal_inv
    assert summaries["avellaneda_stoikov"].sharpe > summaries["symmetric"].sharpe
    assert summaries["toxicity_aware_as"].sharpe > summaries["symmetric"].sharpe
