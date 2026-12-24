"""Stochastic control optimal market making: Avellaneda-Stoikov (2008), GLFT (2013) & Toxicity-Aware MM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

MMStrategy = Literal["symmetric", "avellaneda_stoikov", "glft", "toxicity_aware_as"]


@dataclass(frozen=True)
class MMConfig:
    """Simulation parameters for optimal market-making stochastic control."""

    s0: float = 100.0
    sigma: float = 2.0  # mid-price volatility ($/sqrt(T))
    horizon: float = 1.0  # 1 trading session
    n_steps: int = 200
    gamma: float = 0.15  # CARA inventory risk aversion
    k: float = 1.5  # order-book liquidity decay intensity lambda(delta) = A * exp(-k * delta)
    A: float = 140.0  # baseline order arrival rate
    q_max: int = 12  # hard inventory limit for GLFT
    toxic_prob: float = 0.25  # fraction of steps with informed toxic order-flow drift
    toxic_drift: float = 3.5  # drift magnitude during informed bursts
    n_episodes: int = 500
    seed: int = 42


@dataclass(frozen=True)
class MMSummary:
    """Monte Carlo performance statistics for a market-making strategy."""

    strategy: MMStrategy
    mean_pnl: float
    std_pnl: float
    sharpe: float
    mean_abs_inv: float
    std_terminal_inv: float
    mean_fills: float
    terminal_pnl: np.ndarray
    terminal_inv: np.ndarray
    sample_mid: np.ndarray
    sample_inv: np.ndarray
    sample_pnl: np.ndarray


def avellaneda_stoikov_quotes(
    mid: float,
    inventory: float,
    time_remaining: float,
    sigma: float,
    gamma: float,
    k: float,
) -> tuple[float, float, float]:
    """Avellaneda-Stoikov (2008) reservation price and optimal bid/ask quotes.

    Returns (reservation_price, bid, ask).
    """
    tau = max(time_remaining, 0.0)
    r_price = mid - inventory * gamma * (sigma**2) * tau
    opt_spread = gamma * (sigma**2) * tau + (2.0 / gamma) * np.log(1.0 + gamma / k)
    bid = r_price - 0.5 * opt_spread
    ask = r_price + 0.5 * opt_spread
    return float(r_price), float(bid), float(ask)


def glft_asymptotic_quotes(
    mid: float,
    inventory: float,
    sigma: float,
    gamma: float,
    k: float,
    q_max: int = 12,
) -> tuple[float, float]:
    """Guéant-Lehalle-Fernandez-Tapia (2013) stationary asymptotic HJB bid/ask quotes."""
    c1 = (1.0 / gamma) * np.log(1.0 + gamma / k)
    c2 = np.sqrt((gamma / (2.0 * k)) * (1.0 + gamma / k) ** (1.0 + k / gamma)) * sigma
    delta_bid = c1 + (2.0 * inventory + 1.0) * 0.5 * c2
    delta_ask = c1 - (2.0 * inventory - 1.0) * 0.5 * c2

    # Enforce hard inventory limits by pushing offending side far away
    if inventory >= q_max:
        delta_bid = 10.0
    if inventory <= -q_max:
        delta_ask = 10.0
    return float(mid - max(delta_bid, 0.01)), float(mid + max(delta_ask, 0.01))


def run_mm_comparison(cfg: MMConfig) -> list[MMSummary]:
    """Compare Naive Symmetric, Avellaneda-Stoikov, GLFT, and Toxicity-Aware AS on shared paths."""
    rng = np.random.default_rng(cfg.seed)
    dt = cfg.horizon / cfg.n_steps
    sqrt_dt = np.sqrt(dt)

    # Pre-generate shared market mid-price & toxic regime paths across all strategies
    z_mid = rng.standard_normal((cfg.n_episodes, cfg.n_steps))
    u_bid = rng.uniform(size=(cfg.n_episodes, cfg.n_steps))
    u_ask = rng.uniform(size=(cfg.n_episodes, cfg.n_steps))

    # Markov-like informed toxic order-flow bursts (+1 buy burst, -1 sell burst, 0 noise)
    toxic_sign = np.zeros((cfg.n_episodes, cfg.n_steps), dtype=float)
    for ep in range(cfg.n_episodes):
        state = 0.0
        for t in range(cfg.n_steps):
            if state == 0.0:
                if rng.uniform() < cfg.toxic_prob * 0.15:
                    state = 1.0 if rng.uniform() < 0.5 else -1.0
            else:
                if rng.uniform() < 0.25:
                    state = 0.0
            toxic_sign[ep, t] = state

    # Mid-price paths including informed drift during toxic bursts
    mid_paths = np.zeros((cfg.n_episodes, cfg.n_steps + 1), dtype=float)
    mid_paths[:, 0] = cfg.s0
    for t in range(cfg.n_steps):
        drift = toxic_sign[:, t] * cfg.toxic_drift * dt
        mid_paths[:, t + 1] = mid_paths[:, t] + drift + cfg.sigma * sqrt_dt * z_mid[:, t]

    # Symmetric benchmark spread matches time-averaged AS spread at q=0
    sym_half_spread = 0.5 * (
        0.5 * cfg.gamma * (cfg.sigma**2) * cfg.horizon
        + (2.0 / cfg.gamma) * np.log(1.0 + cfg.gamma / cfg.k)
    )

    strategies: list[MMStrategy] = [
        "symmetric",
        "avellaneda_stoikov",
        "glft",
        "toxicity_aware_as",
    ]
    summaries: list[MMSummary] = []

    for strat in strategies:
        cash = np.zeros(cfg.n_episodes, dtype=float)
        inv = np.zeros(cfg.n_episodes, dtype=float)
        fills = np.zeros(cfg.n_episodes, dtype=float)
        # EMA of net order-flow imbalance (filled buy - filled sell) for toxicity detection
        ofi_ema = np.zeros(cfg.n_episodes, dtype=float)

        sample_inv = np.zeros(cfg.n_steps + 1, dtype=float)
        sample_pnl = np.zeros(cfg.n_steps + 1, dtype=float)

        for t in range(cfg.n_steps):
            tau = cfg.horizon - t * dt
            s_t = mid_paths[:, t]

            if strat == "symmetric":
                bid = s_t - sym_half_spread
                ask = s_t + sym_half_spread
            elif strat == "avellaneda_stoikov":
                r_p = s_t - inv * cfg.gamma * (cfg.sigma**2) * tau
                sp = cfg.gamma * (cfg.sigma**2) * tau + (2.0 / cfg.gamma) * np.log(
                    1.0 + cfg.gamma / cfg.k
                )
                bid = r_p - 0.5 * sp
                ask = r_p + 0.5 * sp
            elif strat == "glft":
                c1 = (1.0 / cfg.gamma) * np.log(1.0 + cfg.gamma / cfg.k)
                c2 = (
                    np.sqrt(
                        (cfg.gamma / (2.0 * cfg.k))
                        * (1.0 + cfg.gamma / cfg.k) ** (1.0 + cfg.k / cfg.gamma)
                    )
                    * cfg.sigma
                )
                d_bid = np.maximum(c1 + (2.0 * inv + 1.0) * 0.5 * c2, 0.01)
                d_ask = np.maximum(c1 - (2.0 * inv - 1.0) * 0.5 * c2, 0.01)
                d_bid = np.where(inv >= cfg.q_max, 10.0, d_bid)
                d_ask = np.where(inv <= -cfg.q_max, 10.0, d_ask)
                bid = s_t - d_bid
                ask = s_t + d_ask
            else:
                # Toxicity-aware AS: skew reservation price in direction of informed flow & widen spread
                r_p = s_t - inv * cfg.gamma * (cfg.sigma**2) * tau + 0.35 * ofi_ema
                tox_widen = 0.25 * np.abs(ofi_ema)
                sp = (
                    cfg.gamma * (cfg.sigma**2) * tau
                    + (2.0 / cfg.gamma) * np.log(1.0 + cfg.gamma / cfg.k)
                    + tox_widen
                )
                bid = r_p - 0.5 * sp
                ask = r_p + 0.5 * sp

            # Order arrival intensities skewed by informed toxic flow:
            # When toxic_sign > 0 (informed buyers), ask fills jump and bid fills drop
            d_b = np.maximum(s_t - bid, 0.0)
            d_a = np.maximum(ask - s_t, 0.0)
            tox = toxic_sign[:, t]
            lam_bid = cfg.A * np.exp(-cfg.k * d_b) * np.exp(-0.55 * tox)
            lam_ask = cfg.A * np.exp(-cfg.k * d_a) * np.exp(+0.55 * tox)

            p_bid = 1.0 - np.exp(-lam_bid * dt)
            p_ask = 1.0 - np.exp(-lam_ask * dt)

            hit_bid = (u_bid[:, t] < p_bid).astype(float)
            hit_ask = (u_ask[:, t] < p_ask).astype(float)

            # Update cash, inventory, and observed order-flow imbalance (buyer-initiated minus seller-initiated)
            cash += hit_ask * ask - hit_bid * bid
            inv += hit_bid - hit_ask
            fills += hit_bid + hit_ask
            ofi_ema = 0.85 * ofi_ema + 0.15 * (hit_ask - hit_bid)

            sample_inv[t + 1] = inv[0]
            sample_pnl[t + 1] = cash[0] + inv[0] * mid_paths[0, t + 1]

        term_pnl = cash + inv * mid_paths[:, -1]
        mean_p = float(np.mean(term_pnl))
        std_p = float(np.std(term_pnl, ddof=1))
        summaries.append(
            MMSummary(
                strategy=strat,
                mean_pnl=mean_p,
                std_pnl=std_p,
                sharpe=float(mean_p / max(std_p, 1e-8)),
                mean_abs_inv=float(np.mean(np.abs(inv))),
                std_terminal_inv=float(np.std(inv, ddof=1)),
                mean_fills=float(np.mean(fills)),
                terminal_pnl=term_pnl,
                terminal_inv=inv,
                sample_mid=mid_paths[0],
                sample_inv=sample_inv,
                sample_pnl=sample_pnl,
            )
        )

    return summaries
