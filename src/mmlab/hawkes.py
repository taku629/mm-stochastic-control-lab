"""Hawkes self-exciting order-flow process: Ogata thinning simulation, O(N) recursive MLE & KS test."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.stats import kstest


@dataclass(frozen=True)
class HawkesParams:
    """Univariate exponential Hawkes process parameters: lambda(t) = mu + sum alpha * exp(-beta*(t-t_i))."""

    mu: float  # baseline intensity (> 0)
    alpha: float  # jump size (>= 0)
    beta: float  # exponential decay rate (> alpha for stationarity)

    @property
    def branching_ratio(self) -> float:
        return self.alpha / self.beta

    @property
    def stationary_mean(self) -> float:
        return self.mu / max(1.0 - self.branching_ratio, 1e-8)


@dataclass(frozen=True)
class HawkesFitResult:
    """MLE estimation results and time-rescaling goodness-of-fit diagnostics."""

    params: HawkesParams
    log_likelihood: float
    ks_stat: float
    ks_pvalue: float
    n_events: int


def simulate_hawkes_ogata(
    params: HawkesParams,
    horizon: float = 200.0,
    seed: int = 42,
) -> np.ndarray:
    """Exact event-time simulation of an exponential Hawkes process via Ogata's thinning algorithm."""
    if params.branching_ratio >= 1.0:
        raise ValueError("Hawkes process requires branching ratio alpha/beta < 1 for stationarity")
    rng = np.random.default_rng(seed)
    events: list[float] = []
    t = 0.0
    lam = params.mu

    while t < horizon:
        lam_bar = lam
        u = rng.uniform()
        w = -np.log(max(u, 1e-15)) / lam_bar
        t += w
        if t >= horizon:
            break
        # Decay intensity over interval w
        lam = params.mu + (lam - params.mu) * np.exp(-params.beta * w)
        if rng.uniform() * lam_bar <= lam:
            events.append(t)
            lam += params.alpha

    return np.array(events, dtype=float)


def hawkes_neg_log_likelihood(
    x: np.ndarray,
    events: np.ndarray,
    horizon: float,
) -> float:
    """Exact O(N) negative log-likelihood via Ozaki (1979) recursion."""
    mu, alpha, beta = float(x[0]), float(x[1]), float(x[2])
    if mu <= 1e-8 or alpha < 0.0 or beta <= 1e-8 or alpha >= 0.995 * beta:
        return 1e12

    n = len(events)
    if n == 0:
        return mu * horizon

    # Recursive sum R[i] = sum_{j < i} exp(-beta * (t_i - t_j))
    r_prev = 0.0
    sum_log_lam = np.log(mu)
    for i in range(1, n):
        dt = events[i] - events[i - 1]
        r_curr = np.exp(-beta * dt) * (1.0 + r_prev)
        lam_i = mu + alpha * r_curr
        if lam_i <= 1e-15:
            return 1e12
        sum_log_lam += np.log(lam_i)
        r_prev = r_curr

    # Exact compensator integral Lambda(T) = mu*T + (alpha/beta) * sum (1 - exp(-beta*(T - t_i)))
    comp = mu * horizon + (alpha / beta) * float(np.sum(1.0 - np.exp(-beta * (horizon - events))))
    return float(comp - sum_log_lam)


def _rescaled_interarrivals(events: np.ndarray, params: HawkesParams) -> np.ndarray:
    """Compute time-rescaled interarrival times dLambda_i ~ Exp(1) under true Hawkes model."""
    n = len(events)
    if n < 2:
        return np.array([], dtype=float)
    mu, alpha, beta = params.mu, params.alpha, params.beta
    rescaled = np.empty(n - 1, dtype=float)
    r_plus = 1.0  # sum_{j <= i-1} exp(-beta * (t_{i-1} - t_j))
    for i in range(1, n):
        dt = events[i] - events[i - 1]
        e_bdt = np.exp(-beta * dt)
        # Integral of mu + alpha * r_plus * exp(-beta * u) from 0 to dt
        rescaled[i - 1] = mu * dt + (alpha / beta) * r_plus * (1.0 - e_bdt)
        r_plus = 1.0 + r_plus * e_bdt
    return rescaled


def fit_hawkes_mle(events: np.ndarray, horizon: float) -> HawkesFitResult:
    """Fit exponential Hawkes (mu, alpha, beta) via L-BFGS-B MLE and run time-rescaling KS test."""
    events = np.asarray(events, dtype=float)
    mean_rate = max(len(events) / max(horizon, 1e-6), 0.1)
    x0 = np.array([0.5 * mean_rate, 0.5, 1.5], dtype=float)
    bounds = [(1e-4, 50.0), (1e-4, 50.0), (1e-3, 100.0)]

    res = minimize(
        hawkes_neg_log_likelihood,
        x0=x0,
        args=(events, horizon),
        method="L-BFGS-B",
        bounds=bounds,
    )
    p = HawkesParams(mu=float(res.x[0]), alpha=float(res.x[1]), beta=float(res.x[2]))
    tau_rescaled = _rescaled_interarrivals(events, p)
    ks = kstest(tau_rescaled, "expon")
    return HawkesFitResult(
        params=p,
        log_likelihood=float(-res.fun),
        ks_stat=float(ks.statistic),
        ks_pvalue=float(ks.pvalue),
        n_events=len(events),
    )
