# mm-stochastic-control-lab

**Optimal market making & stochastic control: Avellaneda-Stoikov (2008) & GLFT (2013) HJB optimal quoting, Hawkes self-exciting order-flow MLE & Ogata thinning simulation, and VPIN / Kyle's $\lambda$ adverse selection.**

## Modules

| Module | What it implements |
|---|---|
| `mmlab.hawkes` | Exponential **Hawkes self-exciting process** ($\lambda(t) = \mu + \sum \alpha e^{-\beta(t - t_i)}$), exact **Ogata thinning simulator**, $O(N)$ Ozaki recursive log-likelihood **MLE**, and **time-rescaling KS goodness-of-fit test**. |
| `mmlab.toxicity` | Order-flow toxicity & adverse selection: **VPIN** (Easley-López de Prado-O'Hara 2012 volume buckets), **Kyle's $\lambda$** price-impact OLS, and **Roll (1984)** effective spread. |
| `mmlab.quoting` | **Avellaneda-Stoikov (2008)** reservation-price HJB quoting, **GLFT (2013)** stationary asymptotic quotes with hard inventory caps, **Toxicity-Aware AS**, and shared-path Monte Carlo comparison under informed toxic order-flow bursts. |

## Verified Results (`seed=42`, 500 sessions)

Reproduce all tables and figures:

```bash
mmlab run --episodes 500 --seed 42 --figures-dir docs/figures --out results
```

### 1. Hawkes Order-Flow MLE & Time-Rescaling Goodness-of-Fit

- Simulated 1,118 events ($\mu=1.20, \alpha=0.85, \beta=1.50$, true branching ratio `0.567`)
- **MLE Recovery**: $\hat{\mu}=1.290, \hat{\alpha}=0.752, \hat{\beta}=1.387$ (branching `0.542`), **Time-Rescaling KS $p = 0.554$**

![Hawkes Order Flow](docs/figures/hawkes_order_flow.svg)

### 2. Stochastic Control Market-Making Comparison (with Toxic Flow)

| Strategy | Mean P&L ($) | P&L Std ($) | Session Sharpe | Terminal Inventory Std $\sigma(q_T)$ | Mean Fills |
|---|---:|---:|---:|---:|---:|
| `symmetric` (naive fixed spread) | +61.70 | 13.41 | 4.60 | 8.22 | 78.8 |
| `avellaneda_stoikov` (HJB) | +55.60 | **6.11 (-54%)** | **9.10** | 2.82 (-66%) | 83.9 |
| `glft` (stationary HJB + cap) | +48.14 | **5.53 (-59%)** | 8.70 | **0.73 (-91%)** | 69.0 |
| `toxicity_aware_as` | +55.20 | 6.18 | 8.93 | 2.52 (-69%) | 83.2 |

![MM PnL and Inventory](docs/figures/mm_pnl_inventory.svg)

### 3. VPIN Toxicity & Kyle's $\lambda$

- **VPIN**: Mean `0.353`, **Peak `0.718`** during directional informed bursts
- **Kyle's $\lambda$**: `0.00106` ($R^2 = 0.712$)

![Toxicity VPIN Trajectory](docs/figures/toxicity_vpin_trajectory.svg)

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check src tests && pytest -v
mmlab run --episodes 500 --seed 42 --figures-dir docs/figures --out results
```
