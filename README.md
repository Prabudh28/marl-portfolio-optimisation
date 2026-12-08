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

| Strategy | Return | Ann. vol | Sharpe | Max drawdown | Bootstrap p | Behaviour |
|---|---:|---:|---:|---:|---:|---|
| **Inverse-Volatility** | **+8.5%** | 21.0% | **0.93** | 9.9% | 0.27 | Best return and risk-adjusted result |
| Equal-Weight | +5.5% | 25.1% | 0.58 | 13.5% | 0.36 | Fully invested |
| Minimum-Variance | +5.5% | 25.1% | 0.58 | 13.5% | 0.36 | Optimiser fell back to equal weights (identical to EW) |
| Single-agent PPO | +4.2% | 9.3% | 0.99 | 4.9% | 0.28 | Low exposure, mostly cash |
| MARL without MCP | +4.2% | 9.0% | 1.00 | 4.7% | 0.28 | Low exposure, almost no trading |
| **MARL + MCP** | **−4.0%** | 16.7% | −0.44 | 14.9% | 0.63 | Stayed invested, lagged in Q2 |

Source: `results/table_4_1_full_metrics.csv` and `results/*/metrics.json` (also Figures 16–17 of the dissertation). Bootstrap p is the one-sided block-bootstrap test that Sharpe > 0.

![Out-of-sample equity curves for all strategies, H1 2025](figures/fig_4_1_equity_all.png)

### Findings

1. **A simple rule won.** Inverse-Volatility had the highest return (+8.5%) and Sharpe (0.93) with the smallest heuristic drawdown.
2. **No strategy is statistically significant.** Every bootstrap p-value is above 0.25 and every DSR is below 0.6 (Bailey & López de Prado, 2014), so none of the differences can be called skill over six months of data.
3. **The RL agents mostly learned to step aside.** Single-agent PPO and MARL without MCP held low exposure (about 9% volatility against 25% for Equal-Weight). That gave a smoother ride but a lower return than the best heuristic.
4. **Adding MCP risk alerts made MARL worse in this test.** With MCP the agents stayed invested and finished at −4.0%, against +4.2% without it.
5. **Policy degeneracy:** with MCP, the AAPL, MSFT and AMZN agents' exposures were almost perfectly correlated (≈0.998) and TSLA was never held. The agents moved together rather than genuinely coordinating.

> **Note on the dissertation text:** some numbers quoted in the dissertation's written summary (for example PPO at −5% and Equal-Weight at +7–8%) differ from its own results table (Figure 17) and the CSVs. This README uses the computed results.

### Why it matters

A negative result, clearly measured, is still a result. With five highly correlated large-cap assets and 5-minute noise, there was little for agents to coordinate on, and transaction costs erased small edges. Next steps: fix the minimum-variance optimiser, test on less correlated assets, and run several random seeds so RL results can be compared with confidence intervals. Chapter 6 of the dissertation sets out the wider limitations.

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
