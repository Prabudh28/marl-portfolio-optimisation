# Multi-agent reinforcement learning with MCP for portfolio allocation

**MSc dissertation**, MSc FinTech with Business Analytics, University of Westminster (2025)
*"Developing a Multi-Agent Reinforcement Learning (MARL) framework employing the Model Context Protocol (MCP) for Dynamic Asset Allocation within Algorithmic Trading Environments"*

Can a team of AI agents, one per asset and sharing risk alerts with each other, allocate an intraday portfolio better than simple rules once trading costs are counted? This project builds that system and tests it honestly against a single-agent RL model and three classic portfolio heuristics.

![Normalised prices of the five assets, Jan 2024 – Jun 2025](figures/eda_normalized.png)

## At a glance

| | |
|---|---|
| **Assets** | AAPL, MSFT, AMZN, TSLA, SPY |
| **Data** | 5-minute OHLCV bars, Jan 2024 – Jun 2025 (≈29k bars per asset, Bloomberg Education) |
| **Split** | Train: 2024 · Out-of-sample test: H1 2025 |
| **Costs** | 5 bps per unit of turnover (3 bps sensitivity run) |
| **Models** | MARL with centralised training, decentralised execution (CTDE) + MCP risk alerts; single-agent PPO; Equal-Weight, Inverse-Volatility, Minimum-Variance |
| **Statistics** | Sharpe, Sortino, max drawdown, Probabilistic and Deflated Sharpe Ratio (PSR/DSR), block-bootstrap p-values |

## How it works

- **One agent per asset** proposes that asset's weight; a **central critic** sees the whole portfolio during training (CTDE), which helps assign credit between agents.
- **Model Context Protocol (MCP)** acts as a shared "blackboard": agents broadcast short-lived alerts (about 30 minutes) when the previous hour's **turnover exceeds 50%** or the **running drawdown exceeds 5%**, and other agents condition on them.
- **Realistic trading frictions:** max 30% per asset, cash allowed, minimum holding of 15 minutes, action smoothing (α = 0.2) and a turnover penalty (λ = 0.5).
- **Learning:** PPO with GAE; actor (256, 128), critic (256, 256, 128), clip 0.2, entropy 0.01, 10 epochs per update.
- **Baselines:** Equal-Weight and Minimum-Variance (static, from training covariance) and Inverse-Volatility (rebalanced monthly), all with the same caps and costs.

## Results (out of sample, H1 2025, after 5 bps costs)

| Strategy | Return | Sharpe | Max drawdown | Behaviour |
|---|---:|---:|---:|---|
| **Inverse-Volatility** | **+8%** | ≈0.93 | 12% | Best risk-adjusted result |
| Minimum-Variance | +7–8% | ≈0.9 | 10–11% | Smooth growth |
| Equal-Weight | +7% | ≈1.0 | 13% | Balanced |
| Single-agent PPO | −5% | −0.3 | 5.6% | Retreated to cash |
| MARL + MCP | −5% | −0.1 | 14.5% | Stayed invested, near-identical allocations |

*Figures as reported in the submitted dissertation (`report/dissertation.pdf`).*

### Findings

1. **Simple, risk-based rules won.** The heuristics earned +7–8%; both RL approaches ended around −5% after costs.
2. **No evidence of RL skill.** PSR/DSR below 0.9 and bootstrap p > 0.1 (Bailey & López de Prado, 2014).
3. **MCP made training more stable and prevented runaway turnover**, but did not create alpha.
4. **Policy degeneracy:** agents' exposures were almost perfectly correlated (≈1.0), so they converged on near-equal weighting rather than genuinely coordinating.

### Why it matters

A negative result, clearly measured, is still a result. With five highly correlated large-cap assets and 5-minute noise, there was little for agents to coordinate on, and transaction costs erased small edges. Chapter 6 of the dissertation sets out the limitations and recommended next steps.

## Tech stack

Python · PyTorch · pandas · NumPy · SciPy · Matplotlib · Jupyter

## Repository structure

```
notebook/marl_mcp_portfolio.ipynb   full pipeline: data audit → EDA → baselines → PPO → MARL ± MCP → evaluation
report/dissertation.pdf             submitted dissertation (103 pages)
data/audit_summary.csv              data-quality audit (bars per day, missing bars)
figures/                            EDA, baseline equity and weight charts
results/
  table_4_1_full_metrics.csv        metrics table for all strategies
  baselines/                        baseline returns, equity, turnover, metrics
  marl_mcpON_5bps/ marl_mcpOFF_5bps/  MARL runs with and without MCP
  single_main_5bps/ single_sens_3bps/ single-agent PPO runs
```

The raw Bloomberg price data is not included because Bloomberg's licence doesn't allow redistribution. To re-run, export 5-minute OHLCV bars for the five tickers into the notebook's expected format.
