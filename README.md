# Bitcoin Analysis Project

A Python toolkit for analyzing Bitcoin market data and backtesting trading strategies derived from the YouTube video ["Why the Bitcoin Crash is GREAT for YOU"](https://youtube.com/watch?v=eyyDNAj6K_c).

## Overview

This project fetches historical Bitcoin price data and evaluates whether the investment strategies proposed in the video actually work when backtested against real market data. It includes:

- Basic price analysis with moving averages and volatility metrics
- A full strategy backtesting engine that tests 4 different approaches
- Crash event detection and recovery analysis
- Visual reporting with multi-panel charts

## Setup

### Prerequisites

- Python 3.10+
- Internet connection (for fetching BTC data from Yahoo Finance)

### Installation

```bash
cd bitcoin_analysis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Dependencies

| Package | Purpose |
|---------|---------|
| pandas | Data manipulation and analysis |
| numpy | Numerical computations |
| matplotlib | Chart generation |
| yfinance | Bitcoin price data from Yahoo Finance |
| youtube-transcript-api | Video transcript extraction (used during development) |

## Usage

### Basic Price Analysis

```bash
.venv/bin/python analyze.py
```

Fetches BTC-USD data, calculates 50-day and 200-day moving averages, computes annualized volatility, and generates a price chart.

**Outputs:**
- `data/bitcoin_data.csv` — Full historical dataset with moving averages
- `data/bitcoin_analysis.png` — Price chart with MA overlays

### Strategy Evaluation

```bash
.venv/bin/python strategy_evaluator.py
```

Runs the full backtesting suite against 4 strategies from the video transcript, compares them to buy-and-hold, and generates a comprehensive report.

**Outputs:**
- `data/strategy_evaluation.png` — 6-panel chart (equity curves, signals, crash recovery, MVRV Z-Score, drawdowns)
- `data/crash_analysis.csv` — Detected crash events with recovery stats
- `data/signal_history.csv` — All generated buy signals with timestamps and strength scores
- Console report with full performance metrics

## Project Structure

```
bitcoin_analysis/
├── analyze.py                 # Basic BTC price analysis and visualization
├── strategy_evaluator.py      # Full strategy backtesting engine
├── utils.py                   # Utility functions (MA, volatility, RSI)
├── requirements.txt           # Python dependencies
├── README.md                  # This file
└── data/
    ├── bitcoin_data.csv           # Historical BTC data with indicators
    ├── bitcoin_analysis.png       # Price chart
    ├── strategy_evaluation.png    # Strategy comparison charts
    ├── crash_analysis.csv         # Crash event analysis
    ├── signal_history.csv         # All trading signals
    └── video_transcript.md        # Transcript of source video
```

## Strategy evaluator.py — Detailed Documentation

### Architecture

The evaluator is built around the `StrategyEvaluator` class which:

1. **Ingests** raw OHLCV data from yfinance
2. **Computes** 20+ technical indicators (moving averages, volatility, drawdowns, MVRV proxy, Wyckoff accumulation scores, leverage flush detection)
3. **Generates** buy signals based on each strategy's rules
4. **Backtests** each strategy with a position-sizing model (25% of capital per trade)
5. **Reports** performance metrics and generates visualizations

### Data Classes

#### `TradeSignal`
Represents a single buy signal:
- `date` — When the signal fired
- `signal_type` — One of: `mvrv_buy`, `wyckoff_buy`, `leverage_flush_buy`, `combined_buy`
- `price` — BTC price at signal
- `strength` — Confidence score (0.0 to 1.0)
- `details` — Human-readable description

#### `BacktestResult`
Contains full backtest output for a strategy:
- `strategy_name` — Display name
- `trades` — List of `TradeSignal` objects that were executed
- `total_return_pct` — Total return over the full period
- `annualized_return_pct` — CAGR
- `max_drawdown_pct` — Worst peak-to-trough decline
- `sharpe_ratio` — Risk-adjusted return (annualized)
- `win_rate` — Percentage of trades that were profitable after 1 year
- `avg_hold_days` — Average holding period per trade
- `num_trades` — Total trades executed
- `final_value` — Ending portfolio value (from $10,000 initial)
- `equity_curve` — Time series of portfolio value

### Strategies Implemented

#### 1. MVRV Z-Score

**Video claim:** When the MVRV Z-Score drops below zero, Bitcoin is undervalued and has historically risen 300%+.

**Implementation:**
- Approximates "realized price" as the expanding mean of all historical close prices
- Calculates MVRV proxy = `(market price - realized price) / realized price`
- Computes Z-Score = `(MVRV proxy - 365-day mean) / 365-day std`
- **Buy signal:** Z-Score crosses below zero

**Limitation:** Real MVRV requires on-chain data (CoinMetrics, Glassnode). This is a price-based approximation.

#### 2. Wyckoff Accumulation

**Video claim:** Whales accumulate during crashes while retail panics. High volume on down days indicates institutional buying.

**Implementation:**
- Tracks volume ratio (current volume / 50-day average)
- Flags "accumulation signals" when volume > 1.2x average on a down day
- Computes 90-day rolling accumulation score
- **Buy signal:** Accumulation score > 15%, price >20% below 200-day MA, and 50-day MA below 200-day MA

#### 3. Leverage Flush

**Video claim:** Rapid, high-volume crashes (>8% daily drop with 2x+ volume) flush out leveraged positions and create optimal entry points.

**Implementation:**
- Detects days with >8% price drop AND volume >2x the 50-day average
- **Buy signal:** Each detected leverage flush day

#### 4. Combined Signals

**Video claim:** When multiple indicators align, conviction is highest.

**Implementation:**
- Takes all signals from the other 3 strategies
- Flags a combined buy when any signal has at least 1 other signal from a different strategy within a 60-day window
- Deduplicates to one signal per month
- **Buy signal:** Multi-strategy confluence

### Backtesting Rules

- **Initial capital:** $10,000
- **Position size:** 25% of current capital per trade
- **Entry:** Buy at signal price
- **Exit conditions** (whichever comes first):
  - Held for 180+ days
  - Gain exceeds +150%
  - Loss exceeds -30%
- **Metric calculation:**
  - Sharpe ratio: annualized (daily returns, 365-day year)
  - Win rate: % of trades profitable after 1 year
  - Max drawdown: worst peak-to-trough of equity curve

### Indicator Calculations

| Indicator | Formula | Window |
|-----------|---------|--------|
| Moving Averages | Simple rolling mean | 20, 50, 100, 200 days |
| Volatility | `std(returns) * sqrt(365)` | 30, 90 days |
| Drawdown | `price / peak - 1` | All-time, 30d, 90d |
| MVRV Proxy | `(close - expanding_mean) / expanding_mean` | Full history |
| MVRV Z-Score | `(mvrv_proxy - 365d_mean) / 365d_std` | 365 days |
| Volume Ratio | `volume / 50d_volume_ma` | 50 days |
| Accumulation Score | Count of accumulation signals / window | 30, 90 days |
| RSI | Standard RSI formula | 14 days (in utils.py) |

### Crash Detection

The evaluator identifies major crash events using this algorithm:

1. Track the running peak price
2. When drawdown from peak exceeds -15%, mark the start of a crash
3. Find the trough (lowest price) before a 10% recovery
4. Record the crash event with peak date, trough price, and drawdown %
5. Skip ahead to after the recovery before detecting the next crash
6. Deduplicate by keeping only the worst crash per calendar year

### Console Report Sections

1. **Data summary** — Date range, price range, total days
2. **Crash events** — Each detected crash with recovery returns at 30/60/90/180/365 days
3. **Signal summary** — Count and recent examples for each strategy type
4. **Strategy comparison table** — Side-by-side metrics for all strategies including buy-and-hold
5. **Key insights** — Best strategy, comparison to buy-and-hold
6. **Strategy assessment** — Context on what the video claims vs what the data shows

## Utils Reference

### `calculate_moving_average(data, window)`
Returns a pandas Series of simple moving averages.

### `calculate_volatility(data)`
Returns annualized volatility (daily returns std * sqrt(365)).

### `calculate_rsi(data, window=14)`
Returns Relative Strength Index (0-100 scale).

## Data Sources

- **Price data:** Yahoo Finance via `yfinance` (BTC-USD pair)
- **Video transcript:** Extracted via `youtube-transcript-api`
- **On-chain metrics:** Not available via free APIs — MVRV is approximated from price data

## Known Limitations

1. **MVRV Z-Score is approximate** — Real MVRV uses realized cap from on-chain data. The proxy uses expanding mean of close prices, which is a rough approximation.
2. **Illiquid supply data unavailable** — The video emphasizes that 78% of BTC is illiquid. This metric requires Glassnode or similar paid on-chain analytics.
3. **No short-selling** — The backtester only tests long positions.
4. **Slippage not modeled** — Real execution would have price impact, especially for large orders.
5. **No transaction costs** — Fees and spreads are ignored.
6. **Look-ahead bias risk** — Some indicators use future-shifted data for recovery calculations (only in analysis, not in backtesting).

## Backtest Results (Sep 2014 - Jul 2026)

| Strategy | Total Return | Annualized | Max Drawdown | Sharpe | Trades | Win Rate |
|----------|-------------|------------|--------------|--------|--------|----------|
| Buy & Hold | +13,995% | 51.9% | -83.4% | 0.96 | 1 | 100% |
| Leverage Flush | +135% | 7.5% | -24.4% | 0.77 | 9 | 78% |
| MVRV Z-Score | +59% | 4.0% | -23.2% | 0.45 | 8 | 50% |
| Wyckoff | -9% | -0.8% | -14.3% | -0.21 | 2 | 50% |
| Combined | -16% | -1.5% | -36.4% | -0.15 | 7 | 43% |

**Conclusion:** Buy-and-hold significantly outperforms all active strategies over this period. The transcript's claimed signals do not generate enough trades or sufficient timing accuracy to beat passive holding.

## License

Personal project — no license specified.
