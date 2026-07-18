# Bitcoin Analysis Project — Session Summary

**Date:** July 18, 2026  
**Repository:** https://github.com/chicanery86/bitcoin_analysis

---

## What Was Built

A Bitcoin trading strategy backtesting tool that evaluates claims from the YouTube video "Why the Bitcoin Crash is GREAT for YOU" (June 2026).

### Core Files

| File | Purpose |
|------|---------|
| `analyze.py` | Basic BTC price analysis with moving averages and volatility |
| `strategy_evaluator.py` | Full backtesting engine with 4 strategies |
| `utils.py` | Helper functions: moving average, volatility, RSI |
| `requirements.txt` | Dependencies: pandas, numpy, matplotlib, yfinance |
| `README.md` | Comprehensive project documentation |
| `.gitignore` | Excludes venv, cache, generated data files |

### Documentation

| File | Purpose |
|------|---------|
| `data/strategy_evaluator_documentation.md` | Full code walkthrough of strategy_evaluator.py |
| `data/video_transcript.md` | Video transcript with chapter summaries |

### Generated Outputs (not committed)

| File | Purpose |
|------|---------|
| `data/strategy_evaluation.png` | 6-panel comparison chart |
| `data/crash_analysis.csv` | Detected crash events with recovery stats |
| `data/signal_history.csv` | All 116 generated buy signals |
| `data/bitcoin_data.csv` | Historical BTC data with MAs |

---

## Strategies Implemented

### 1. MVRV Z-Score (38 signals)
- Buy when Z-Score crosses below zero (market undervalued)
- Uses expanding mean as proxy for on-chain realized price
- **Result: +59% total return, 50% win rate**

### 2. Wyckoff Accumulation (48 signals)
- Buy when accumulation score >15%, price >20% below 200MA, death cross in effect
- Measures "smart money" buying into weakness
- **Result: -9% total return, 2 trades only**

### 3. Leverage Flush (18 signals)
- Buy on days with >8% drop AND >2x volume
- Catches capitulation events
- **Result: +135% total return, 78% win rate**

### 4. Combined Signals (11 signals)
- Multi-strategy confluence within 60-day window
- Highest conviction but fewest opportunities
- **Result: -16% total return, 43% win rate**

### Baseline: Buy & Hold
- Buy once on day 1, never sell
- **Result: +13,996% total return**

---

## Backtest Parameters

| Parameter | Value |
|-----------|-------|
| Initial capital | $10,000 |
| Position size | 25% per trade |
| Max hold | 180 days |
| Profit target | +150% |
| Stop loss | -30% |
| Data range | 2014-09-17 to 2026-07-18 (4,322 days) |
| BTC price range | $178 – $124,753 |

---

## Crash Events Detected

| Date | BTC Peak | Trough | Drawdown |
|------|----------|--------|----------|
| 2014-11-12 | $424 | $264 | -37.6% |
| 2015-11-04 | $412 | $311 | -24.4% |
| 2016-06-16 | $766 | $596 | -22.2% |
| 2017-09-01 | $4,892 | $3,155 | -35.5% |
| 2018-01-06 | $17,527 | $11,189 | -36.2% |
| 2021-11-08 | $67,567 | $35,030 | -48.2% |
| 2024-05-20 | $71,448 | $55,849 | -21.8% |
| 2025-10-06 | $124,753 | $84,648 | -32.1% |

---

## Key Findings

1. **Buy-and-hold crushes all active strategies** — +13,996% vs best active of +135%
2. **Leverage Flush is best active strategy** — 78% win rate, decent Sharpe (0.77)
3. **MVRV Z-Score works but over-trades** — 38 signals, only 50% win rate
4. **Wyckoff too selective** — only 2 trades in 11 years
5. **Combined signals hurt performance** — filtering too aggressively missed the big moves

---

## Session Timeline

1. Created `bitcoin_analysis/` project with git init
2. Built `analyze.py` for basic BTC price analysis
3. Added `utils.py` with helper functions
4. Fetched video transcript from YouTube
5. Built `strategy_evaluator.py` with 4 strategies
6. Fixed crash detection overlap bug
7. Ran backtests, documented results
8. Wrote comprehensive README and code documentation
9. Created `data/strategy_evaluator_documentation.md`
10. Backed up to GitHub via SSH

---

## Commands to Run

```bash
# Activate environment
source .venv/bin/activate

# Run basic analysis
python analyze.py

# Run full strategy evaluation
python strategy_evaluator.py
```

---

## Environment

- Python 3.13.7
- Virtual environment: `.venv/`
- Key libraries: pandas, numpy, matplotlib, yfinance
- Platform: Linux (Debian)
