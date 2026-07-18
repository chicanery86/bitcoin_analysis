import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


@dataclass
class TradeSignal:
    date: pd.Timestamp
    signal_type: str  # 'mvrv_buy', 'wyckoff_buy', 'leverage_flush_buy', 'combined_buy'
    price: float
    strength: float  # 0-1
    details: str


@dataclass
class BacktestResult:
    strategy_name: str
    trades: List[TradeSignal]
    total_return_pct: float
    annualized_return_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    win_rate: float
    avg_hold_days: float
    num_trades: int
    final_value: float
    equity_curve: pd.Series


class StrategyEvaluator:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.df['Date'] = pd.to_datetime(self.df['Date'], utc=True).dt.tz_localize(None)
        self.df = self.df.set_index('Date').sort_index()
        self._compute_indicators()

    def _compute_indicators(self):
        df = self.df

        df['returns'] = df['Close'].pct_change()
        df['log_returns'] = np.log(df['Close'] / df['Close'].shift(1))

        for w in [20, 50, 100, 200]:
            df[f'MA_{w}'] = df['Close'].rolling(w).mean()

        df['volatility_30d'] = df['returns'].rolling(30).std() * np.sqrt(365)
        df['volatility_90d'] = df['returns'].rolling(90).std() * np.sqrt(365)

        df['drawdown'] = df['Close'] / df['Close'].cummax() - 1
        df['drawdown_30d'] = df['Close'] / df['Close'].rolling(30).max() - 1
        df['drawdown_90d'] = df['Close'] / df['Close'].rolling(90).max() - 1

        # MVRV-like Z-Score approximation using price deviation from cost basis proxy
        # Real approximation needs on-chain data; we use realized-price proxy via rolling avg
        df['realized_price_proxy'] = df['Close'].expanding().mean()
        df['mvrv_proxy'] = (df['Close'] - df['realized_price_proxy']) / df['realized_price_proxy']
        df['mvrv_zscore'] = (df['mvrv_proxy'] - df['mvrv_proxy'].rolling(365).mean()) / df['mvrv_proxy'].rolling(365).std()

        # Wyckoff: price vs moving averages and volume behavior
        df['price_vs_ma200'] = df['Close'] / df['MA_200'] - 1
        df['ma50_vs_ma200'] = df['MA_50'] / df['MA_200'] - 1

        # Volume profile: detect accumulation (high volume on down days = accumulation)
        df['vol_ma50'] = df['Volume'].rolling(50).mean()
        df['volume_ratio'] = df['Volume'] / df['vol_ma50']
        df['down_day'] = (df['Close'] < df['Close'].shift(1)).astype(int)
        df['accumulation_signal'] = (df['volume_ratio'] > 1.2) & (df['down_day'] == 1)

        # Rolling accumulation score: count accumulation signals in rolling window
        df['accumulation_score_30d'] = df['accumulation_signal'].rolling(30).sum() / 30
        df['accumulation_score_90d'] = df['accumulation_signal'].rolling(90).sum() / 90

        # Leverage flush: detect rapid, high-volume crashes
        df['daily_change'] = df['Close'].pct_change()
        df['leverage_flush'] = (
            (df['daily_change'] < -0.08) &
            (df['volume_ratio'] > 2.0)
        )

        # Rolling recovery after crashes
        for days in [30, 60, 90, 180, 365]:
            df[f'return_{days}d'] = df['Close'].pct_change(days).shift(-days)

        self.df = df

    def detect_crash_events(self, threshold: float = -0.15) -> List[Tuple[pd.Timestamp, float, float]]:
        df = self.df
        crashes = []
        last_crash_end_idx = -1

        peak_idx = df['Close'].iloc[0]
        peak_i = 0

        for i in range(1, len(df)):
            if df['Close'].iloc[i] > df['Close'].iloc[peak_i]:
                peak_i = i

            dd = (df['Close'].iloc[i] / df['Close'].iloc[peak_i]) - 1

            if dd < threshold and peak_i > last_crash_end_idx:
                crash_peak_date = df.index[peak_i]
                trough_i = i
                for j in range(i, len(df)):
                    if df['Close'].iloc[j] < df['Close'].iloc[trough_i]:
                        trough_i = j
                    if df['Close'].iloc[j] > df['Close'].iloc[trough_i] * 1.10:
                        break

                trough_price = df['Close'].iloc[trough_i]
                actual_dd = (trough_price / df['Close'].iloc[peak_i]) - 1

                if actual_dd < threshold:
                    crashes.append((crash_peak_date, trough_price, actual_dd))
                    last_crash_end_idx = trough_i
                    peak_i = trough_i

        # deduplicate by keeping only the worst crash per peak year
        seen_peaks = {}
        unique_crashes = []
        for crash in crashes:
            peak_year = crash[0].year
            if peak_year not in seen_peaks or crash[2] < seen_peaks[peak_year][2]:
                seen_peaks[peak_year] = crash
        for crash in sorted(seen_peaks.values(), key=lambda x: x[0]):
            unique_crashes.append(crash)

        return unique_crashes

    def generate_mvrv_signals(self) -> List[TradeSignal]:
        signals = []
        df = self.df.dropna(subset=['mvrv_zscore'])

        for i in range(1, len(df)):
            if df['mvrv_zscore'].iloc[i-1] > 0 and df['mvrv_zscore'].iloc[i] <= 0:
                strength = min(1.0, abs(df['mvrv_zscore'].iloc[i]) / 2.0)
                signals.append(TradeSignal(
                    date=df.index[i],
                    signal_type='mvrv_buy',
                    price=df['Close'].iloc[i],
                    strength=strength,
                    details=f"MVRV Z-Score crossed below zero ({df['mvrv_zscore'].iloc[i]:.2f})"
                ))
        return signals

    def generate_wyckoff_signals(self) -> List[TradeSignal]:
        signals = []
        df = self.df.dropna(subset=['accumulation_score_90d', 'price_vs_ma200'])

        for i in range(1, len(df)):
            acc_high = df['accumulation_score_90d'].iloc[i] > 0.15
            price_depressed = df['price_vs_ma200'].iloc[i] < -0.20
            ma_bearish = df['ma50_vs_ma200'].iloc[i] < -0.05
            was_accumulating = df['accumulation_score_90d'].iloc[i-1] > 0.10

            if acc_high and price_depressed and ma_bearish and was_accumulating:
                strength = min(1.0, df['accumulation_score_90d'].iloc[i] * 3)
                signals.append(TradeSignal(
                    date=df.index[i],
                    signal_type='wyckoff_buy',
                    price=df['Close'].iloc[i],
                    strength=strength,
                    details=f"Wyckoff accumulation: score={df['accumulation_score_90d'].iloc[i]:.3f}, "
                            f"price_vs_ma200={df['price_vs_ma200'].iloc[i]:.2%}"
                ))
        return signals

    def generate_leverage_flush_signals(self) -> List[TradeSignal]:
        signals = []
        df = self.df

        flush_dates = df[df['leverage_flush']].index
        for flush_date in flush_dates:
            idx = df.index.get_loc(flush_date)
            if idx + 5 < len(df):
                recovery = (df['Close'].iloc[idx + 5] / df['Close'].iloc[idx]) - 1
                strength = min(1.0, abs(recovery) * 5) if recovery > 0 else 0.3
                signals.append(TradeSignal(
                    date=flush_date,
                    signal_type='leverage_flush_buy',
                    price=df.loc[flush_date, 'Close'],
                    strength=strength,
                    details=f"Leverage flush: {df.loc[flush_date, 'daily_change']:.2%} drop, "
                            f"vol_ratio={df.loc[flush_date, 'volume_ratio']:.1f}x"
                ))
        return signals

    def generate_combined_signals(self) -> List[TradeSignal]:
        mvrv = self.generate_mvrv_signals()
        wyckoff = self.generate_wyckoff_signals()
        leverage = self.generate_leverage_flush_signals()

        all_signals = sorted(mvrv + wyckoff + leverage, key=lambda s: s.date)

        combined = []
        signal_window = pd.Timedelta(days=60)

        for sig in all_signals:
            nearby = [s for s in all_signals
                      if abs((s.date - sig.date).days) <= signal_window.days
                      and s.signal_type != sig.signal_type]

            if len(nearby) >= 1:
                avg_strength = np.mean([s.strength for s in nearby] + [sig.strength])
                combined.append(TradeSignal(
                    date=sig.date,
                    signal_type='combined_buy',
                    price=sig.price,
                    strength=min(1.0, avg_strength),
                    details=f"Combined signal ({sig.signal_type} + {len(nearby)} nearby): {sig.details}"
                ))

        seen = set()
        unique = []
        for s in combined:
            key = s.date.strftime('%Y-%m')
            if key not in seen:
                seen.add(key)
                unique.append(s)

        return unique

    def backtest_strategy(self, signals: List[TradeSignal], strategy_name: str,
                          initial_capital: float = 10000,
                          position_pct: float = 0.25) -> BacktestResult:
        df = self.df.copy()
        capital = initial_capital
        btc_held = 0.0
        equity = []
        trades_executed = []
        entry_price = 0
        entry_date = None

        signal_dates = {s.date: s for s in signals}

        for date in df.index:
            price = df.loc[date, 'Close']

            if date in signal_dates and btc_held == 0:
                sig = signal_dates[date]
                invest_amount = capital * position_pct
                btc_bought = invest_amount / price
                btc_held = btc_bought
                capital -= invest_amount
                entry_price = price
                entry_date = date
                trades_executed.append(sig)

            elif btc_held > 0 and entry_date is not None:
                days_held = (date - entry_date).days
                gain_pct = (price / entry_price) - 1

                if days_held >= 180 or gain_pct > 1.5 or gain_pct < -0.30:
                    capital += btc_held * price
                    btc_held = 0
                    entry_price = 0
                    entry_date = None

            total_value = capital + btc_held * price
            equity.append(total_value)

        if btc_held > 0:
            capital += btc_held * df['Close'].iloc[-1]
            btc_held = 0

        equity_series = pd.Series(equity, index=df.index[:len(equity)])
        final_value = equity_series.iloc[-1] if len(equity_series) > 0 else initial_capital
        total_return = (final_value / initial_capital - 1) * 100

        years = (df.index[-1] - df.index[0]).days / 365.25
        ann_return = ((final_value / initial_capital) ** (1 / years) - 1) * 100 if years > 0 else 0

        peak = equity_series.cummax()
        drawdown = (equity_series / peak - 1)
        max_dd = drawdown.min() * 100

        daily_returns = equity_series.pct_change().dropna()
        sharpe = (daily_returns.mean() / daily_returns.std() * np.sqrt(365)) if daily_returns.std() > 0 else 0

        wins = 0
        total_hold_days = 0
        for i, sig in enumerate(trades_executed):
            buy_idx = df.index.get_loc(sig.date)
            sell_idx = min(buy_idx + 365, len(df) - 1)
            if sell_idx > buy_idx:
                ret = (df['Close'].iloc[sell_idx] / df['Close'].iloc[buy_idx]) - 1
                if ret > 0:
                    wins += 1
                total_hold_days += (df.index[sell_idx] - df.index[buy_idx]).days

        win_rate = (wins / len(trades_executed) * 100) if trades_executed else 0
        avg_hold = (total_hold_days / len(trades_executed)) if trades_executed else 0

        return BacktestResult(
            strategy_name=strategy_name,
            trades=trades_executed,
            total_return_pct=total_return,
            annualized_return_pct=ann_return,
            max_drawdown_pct=max_dd,
            sharpe_ratio=sharpe,
            win_rate=win_rate,
            avg_hold_days=avg_hold,
            num_trades=len(trades_executed),
            final_value=final_value,
            equity_curve=equity_series
        )

    def backtest_buy_and_hold(self, initial_capital: float = 10000) -> BacktestResult:
        df = self.df
        btc_bought = initial_capital / df['Close'].iloc[0]
        final_value = btc_bought * df['Close'].iloc[-1]
        total_return = (final_value / initial_capital - 1) * 100
        years = (df.index[-1] - df.index[0]).days / 365.25
        ann_return = ((final_value / initial_capital) ** (1 / years) - 1) * 100 if years > 0 else 0

        equity = df['Close'] / df['Close'].iloc[0] * initial_capital
        peak = equity.cummax()
        max_dd = ((equity / peak - 1).min()) * 100

        daily_returns = equity.pct_change().dropna()
        sharpe = (daily_returns.mean() / daily_returns.std() * np.sqrt(365)) if daily_returns.std() > 0 else 0

        return BacktestResult(
            strategy_name='Buy & Hold',
            trades=[],
            total_return_pct=total_return,
            annualized_return_pct=ann_return,
            max_drawdown_pct=max_dd,
            sharpe_ratio=sharpe,
            win_rate=100.0,
            avg_hold_days=(df.index[-1] - df.index[0]).days,
            num_trades=1,
            final_value=final_value,
            equity_curve=equity
        )

    def analyze_crash_recovery(self) -> pd.DataFrame:
        crashes = self.detect_crash_events()
        results = []

        for crash_date, low_price, drawdown in crashes:
            idx = self.df.index.get_loc(crash_date)
            crash_price = self.df['Close'].iloc[idx]

            recovery = {}
            for days in [30, 60, 90, 180, 365]:
                target_idx = idx + days
                if target_idx < len(self.df):
                    future_price = self.df['Close'].iloc[target_idx]
                    ret = (future_price / crash_price - 1) * 100
                    recovery[f'return_{days}d'] = ret
                else:
                    recovery[f'return_{days}d'] = np.nan

            # Check MVRV at crash
            mvrv_at_crash = self.df['mvrv_zscore'].iloc[idx] if not pd.isna(self.df['mvrv_zscore'].iloc[idx]) else None

            results.append({
                'crash_date': crash_date,
                'crash_price': crash_price,
                'low_price': low_price,
                'drawdown_pct': drawdown * 100,
                'mvrv_zscore': mvrv_at_crash,
                **recovery
            })

        return pd.DataFrame(results)

    def generate_signals_report(self) -> dict:
        mvrv_signals = self.generate_mvrv_signals()
        wyckoff_signals = self.generate_wyckoff_signals()
        leverage_signals = self.generate_leverage_flush_signals()
        combined_signals = self.generate_combined_signals()

        return {
            'mvrv': mvrv_signals,
            'wyckoff': wyckoff_signals,
            'leverage_flush': leverage_signals,
            'combined': combined_signals
        }

    def run_full_evaluation(self, initial_capital: float = 10000) -> dict:
        signals = self.generate_signals_report()
        results = {}

        results['buy_and_hold'] = self.backtest_buy_and_hold(initial_capital)
        results['mvrv_strategy'] = self.backtest_strategy(signals['mvrv'], 'MVRV Z-Score', initial_capital)
        results['wyckoff_strategy'] = self.backtest_strategy(signals['wyckoff'], 'Wyckoff Accumulation', initial_capital)
        results['leverage_flush_strategy'] = self.backtest_strategy(signals['leverage_flush'], 'Leverage Flush', initial_capital)
        results['combined_strategy'] = self.backtest_strategy(signals['combined'], 'Combined Signals', initial_capital)

        results['crash_analysis'] = self.analyze_crash_recovery()
        results['all_signals'] = signals

        return results

    def plot_results(self, results: dict, save_path: str = 'data/strategy_evaluation.png'):
        fig, axes = plt.subplots(3, 2, figsize=(16, 18))
        fig.suptitle('Bitcoin Strategy Evaluation\nBased on "Why the Bitcoin Crash is GREAT for YOU"', fontsize=14, fontweight='bold')

        # 1. Equity curves
        ax = axes[0, 0]
        for name, result in results.items():
            if hasattr(result, 'equity_curve') and len(result.equity_curve) > 0:
                ax.plot(result.equity_curve.index, result.equity_curve.values, label=result.strategy_name, alpha=0.8)
        ax.set_title('Equity Curves ($10,000 initial)')
        ax.set_ylabel('Portfolio Value ($)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

        # 2. Price with buy signals
        ax = axes[0, 1]
        ax.plot(self.df.index, self.df['Close'], color='gray', alpha=0.6, linewidth=0.8, label='BTC Price')
        colors = {'mvrv': 'green', 'wyckoff': 'blue', 'leverage_flush': 'red', 'combined': 'purple'}
        labels = {'mvrv': 'MVRV Signal', 'wyckoff': 'Wyckoff Signal', 'leverage_flush': 'Leverage Flush', 'combined': 'Combined'}
        for sig_type, sigs in results['all_signals'].items():
            if sigs:
                dates = [s.date for s in sigs]
                prices = [s.price for s in sigs]
                ax.scatter(dates, prices, color=colors[sig_type], label=labels[sig_type], s=30, zorder=5, alpha=0.7)
        ax.set_title('Buy Signals on Price Chart')
        ax.set_ylabel('BTC Price ($)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

        # 3. Crash recovery analysis
        ax = axes[1, 0]
        crash_df = results['crash_analysis']
        if len(crash_df) > 0:
            x = range(len(crash_df))
            width = 0.15
            periods = ['return_30d', 'return_60d', 'return_90d', 'return_180d', 'return_365d']
            period_labels = ['30d', '60d', '90d', '180d', '365d']
            for i, (period, label) in enumerate(zip(periods, period_labels)):
                vals = crash_df[period].fillna(0).values
                ax.bar([xi + i * width for xi in x], vals, width, label=label, alpha=0.8)
            ax.set_xticks([xi + width * 2 for xi in x])
            ax.set_xticklabels([d.strftime('%Y-%m') for d in crash_df['crash_date']], rotation=45, fontsize=8)
            ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.set_title('Recovery Returns After Major Crashes')
        ax.set_ylabel('Return (%)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')

        # 4. Strategy comparison table
        ax = axes[1, 1]
        ax.axis('off')
        table_data = [['Strategy', 'Total Return', 'Ann. Return', 'Max DD', 'Sharpe', 'Trades', 'Win Rate']]
        for name, result in results.items():
            if hasattr(result, 'total_return_pct'):
                table_data.append([
                    result.strategy_name,
                    f"{result.total_return_pct:.1f}%",
                    f"{result.annualized_return_pct:.1f}%",
                    f"{result.max_drawdown_pct:.1f}%",
                    f"{result.sharpe_ratio:.2f}",
                    str(result.num_trades),
                    f"{result.win_rate:.0f}%"
                ])
        table = ax.table(cellText=table_data[1:], colLabels=table_data[0], loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.2, 1.5)
        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor('#4472C4')
                cell.set_text_props(color='white', fontweight='bold')
            elif row % 2 == 0:
                cell.set_facecolor('#D9E2F3')
        ax.set_title('Strategy Performance Summary', fontsize=11, fontweight='bold', pad=20)

        # 5. MVRV Z-Score
        ax = axes[2, 0]
        mvrv_data = self.df['mvrv_zscore'].dropna()
        if len(mvrv_data) > 0:
            ax.plot(mvrv_data.index, mvrv_data.values, color='purple', linewidth=0.8)
            ax.axhline(y=0, color='red', linestyle='--', label='Zero Line (Buy Signal)')
            ax.fill_between(mvrv_data.index, mvrv_data.values, 0,
                           where=mvrv_data.values < 0, alpha=0.3, color='green', label='Below Zero (Buy Zone)')
            ax.fill_between(mvrv_data.index, mvrv_data.values, 0,
                           where=mvrv_data.values > 0, alpha=0.3, color='red', label='Above Zero')
        ax.set_title('MVRV Z-Score (Proxy)')
        ax.set_ylabel('Z-Score')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

        # 6. Drawdown comparison
        ax = axes[2, 1]
        ax.fill_between(self.df.index, self.df['drawdown'] * 100, 0, alpha=0.4, color='red', label='BTC Drawdown')
        for name, result in results.items():
            if hasattr(result, 'equity_curve') and len(result.equity_curve) > 0:
                eq_peak = result.equity_curve.cummax()
                eq_dd = (result.equity_curve / eq_peak - 1) * 100
                ax.plot(eq_dd.index, eq_dd.values, label=f'{result.strategy_name} DD', alpha=0.7, linewidth=0.8)
        ax.set_title('Drawdown Comparison')
        ax.set_ylabel('Drawdown (%)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Chart saved to {save_path}")

    def print_report(self, results: dict):
        print("=" * 80)
        print("BITCOIN STRATEGY EVALUATION REPORT")
        print("Based on: 'Why the Bitcoin Crash is GREAT for YOU'")
        print("=" * 80)

        print(f"\nData range: {self.df.index[0].date()} to {self.df.index[-1].date()}")
        print(f"Total days: {(self.df.index[-1] - self.df.index[0]).days}")
        print(f"BTC price range: ${self.df['Close'].min():,.0f} - ${self.df['Close'].max():,.0f}")

        print("\n" + "-" * 80)
        print("CRASH EVENTS DETECTED")
        print("-" * 80)
        crash_df = results['crash_analysis']
        if len(crash_df) > 0:
            for _, row in crash_df.iterrows():
                print(f"\n  {row['crash_date'].date()}: BTC ${row['crash_price']:,.0f} -> ${row['low_price']:,.0f} "
                      f"({row['drawdown_pct']:.1f}% drawdown)")
                if not pd.isna(row.get('mvrv_zscore')):
                    print(f"    MVRV Z-Score: {row['mvrv_zscore']:.2f}")
                for period in ['return_30d', 'return_60d', 'return_90d', 'return_180d', 'return_365d']:
                    if not pd.isna(row[period]):
                        print(f"    {period.replace('return_', '').replace('d', '')} recovery: {row[period]:+.1f}%")
        else:
            print("  No major crash events detected with current threshold.")

        print("\n" + "-" * 80)
        print("SIGNAL SUMMARY")
        print("-" * 80)
        for sig_type, sigs in results['all_signals'].items():
            print(f"\n  {sig_type.upper()}: {len(sigs)} signals")
            for sig in sigs[-5:]:
                print(f"    {sig.date.date()}: ${sig.price:,.0f} (strength={sig.strength:.2f})")
            if len(sigs) > 5:
                print(f"    ... and {len(sigs) - 5} more")

        print("\n" + "-" * 80)
        print("STRATEGY PERFORMANCE COMPARISON")
        print("-" * 80)
        print(f"\n{'Strategy':<25} {'Total':>10} {'Annual':>10} {'Max DD':>10} {'Sharpe':>8} {'Trades':>7} {'Win%':>6}")
        print("-" * 80)
        for name, result in results.items():
            if hasattr(result, 'total_return_pct'):
                print(f"{result.strategy_name:<25} {result.total_return_pct:>9.1f}% {result.annualized_return_pct:>9.1f}% "
                      f"{result.max_drawdown_pct:>9.1f}% {result.sharpe_ratio:>7.2f} {result.num_trades:>6} {result.win_rate:>5.0f}%")

        print("\n" + "-" * 80)
        print("KEY INSIGHTS FROM TRANSCRIPT STRATEGY")
        print("-" * 80)

        best = max(results.values(), key=lambda r: r.total_return_pct if hasattr(r, 'total_return_pct') else -999)
        best_risk = max(results.values(), key=lambda r: r.sharpe_ratio if hasattr(r, 'sharpe_ratio') else -999)

        print(f"\n  Best total return:      {best.strategy_name} ({best.total_return_pct:+.1f}%)")
        print(f"  Best risk-adjusted:     {best_risk.strategy_name} (Sharpe={best_risk.sharpe_ratio:.2f})")

        bnh = results.get('buy_and_hold')
        if bnh:
            for name, result in results.items():
                if name != 'buy_and_hold' and hasattr(result, 'total_return_pct'):
                    diff = result.total_return_pct - bnh.total_return_pct
                    print(f"  {result.strategy_name} vs B&H:  {diff:+.1f}%")

        print("\n" + "-" * 80)
        print("STRATEGY ASSESSMENT")
        print("-" * 80)
        print("""
  The transcript claims:
  1. MVRV Z-Score below zero = buy signal (300%+ gains historically)
  2. Wyckoff accumulation = whales buying while retail panics
  3. Leverage flushes = optimal entry points
  4. Combined signals = highest conviction buys

  This tool backtests these claims against historical BTC data.
  Note: MVRV Z-Score is approximated (real version needs on-chain data).
  Illiquid supply data is not available via price APIs.
""")

        print("=" * 80)
        print("Report complete.")
        print("=" * 80)


if __name__ == "__main__":
    import yfinance as yf

    print("Fetching BTC data...")
    btc = yf.Ticker("BTC-USD")
    df = btc.history(period="max")
    df = df.reset_index()

    print("Initializing evaluator...")
    evaluator = StrategyEvaluator(df)

    print("Running full evaluation...")
    results = evaluator.run_full_evaluation(initial_capital=10000)

    evaluator.print_report(results)

    print("\nGenerating charts...")
    evaluator.plot_results(results)

    # Save detailed results
    crash_df = results['crash_analysis']
    crash_df.to_csv('data/crash_analysis.csv', index=False)

    signal_summary = []
    for sig_type, sigs in results['all_signals'].items():
        for s in sigs:
            signal_summary.append({
                'date': s.date,
                'type': s.signal_type,
                'price': s.price,
                'strength': s.strength,
                'details': s.details
            })
    pd.DataFrame(signal_summary).to_csv('data/signal_history.csv', index=False)

    print("\nAll outputs saved to data/ directory.")
