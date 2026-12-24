"""Order-flow toxicity & adverse selection metrics: VPIN, Kyle's lambda, and Roll effective spread."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ToxicityMetrics:
    """Summary of order-flow toxicity and market-impact diagnostics."""

    vpin_series: np.ndarray
    mean_vpin: float
    max_vpin: float
    kyle_lambda: float
    kyle_r2: float
    roll_spread: float


def compute_vpin(
    signed_volumes: np.ndarray,
    bucket_size: float = 50.0,
    window: int = 20,
) -> np.ndarray:
    """Compute Volume-Synchronized Probability of Informed Trading (Easley et al. 2012).

    Partitions signed trade volumes into equal-volume buckets V and evaluates
    VPIN = (1 / (n * V)) * sum |V_buy - V_sell| over a rolling window of `window` buckets.
    """
    sv = np.asarray(signed_volumes, dtype=float)
    buy_vols: list[float] = []
    sell_vols: list[float] = []
    cur_buy = 0.0
    cur_sell = 0.0
    cur_tot = 0.0

    for v in sv:
        rem = abs(float(v))
        is_buy = v >= 0.0
        while rem > 1e-12:
            space = bucket_size - cur_tot
            take = min(rem, space)
            if is_buy:
                cur_buy += take
            else:
                cur_sell += take
            cur_tot += take
            rem -= take
            if cur_tot >= bucket_size - 1e-12:
                buy_vols.append(cur_buy)
                sell_vols.append(cur_sell)
                cur_buy = 0.0
                cur_sell = 0.0
                cur_tot = 0.0

    if len(buy_vols) == 0:
        return np.array([0.0], dtype=float)

    imb = np.abs(np.array(buy_vols) - np.array(sell_vols)) / bucket_size
    w = min(window, len(imb))
    kernel = np.ones(w, dtype=float) / w
    return np.convolve(imb, kernel, mode="valid")


def compute_kyle_lambda(
    price_changes: np.ndarray,
    order_flow_imbalance: np.ndarray,
) -> tuple[float, float]:
    """Estimate Kyle's (1985) price-impact lambda via OLS: dP_t = alpha + lambda * OFI_t + eps_t."""
    dp = np.asarray(price_changes, dtype=float)
    ofi = np.asarray(order_flow_imbalance, dtype=float)
    ofi_c = ofi - np.mean(ofi)
    dp_c = dp - np.mean(dp)
    denom = float(np.dot(ofi_c, ofi_c))
    if denom < 1e-12:
        return 0.0, 0.0
    lam = float(np.dot(ofi_c, dp_c) / denom)
    pred = lam * ofi_c
    ss_res = float(np.sum((dp_c - pred) ** 2))
    ss_tot = float(np.sum(dp_c**2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return lam, float(max(r2, 0.0))


def compute_roll_spread(price_changes: np.ndarray) -> float:
    """Roll (1984) implied effective bid-ask spread: 2 * sqrt(max(-Cov(dP_t, dP_{t-1}), 0))."""
    dp = np.asarray(price_changes, dtype=float)
    if len(dp) < 3:
        return 0.0
    cov = float(np.cov(dp[1:], dp[:-1], ddof=1)[0, 1])
    return float(2.0 * np.sqrt(max(-cov, 0.0)))
