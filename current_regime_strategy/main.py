"""
Main Regime Trading Execution Script - FIXED VERSION
Integrates all components and runs the strategy
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import warnings
import yfinance as yf
from typing import Dict, List
from tqdm import tqdm
import time
import json

# Import strategy components
from regime_strategy import RegimeAdaptiveStrategy
from polygon_data import PolygonSDKEnhancer
from fred import FREDMacroSignals

warnings.filterwarnings('ignore')

class RegimeTradingSystem:
    """
    Complete regime-based trading system
    """
    
    def __init__(self, api_keys: Dict[str, str], 
                 start_date: str = "2015-01-01",
                 end_date: str = "2024-12-31",
                 initial_capital: float = 100000):
        """
        Initialize trading system
        
        Args:
            api_keys: Dictionary with 'polygon', 'fred', 'fmp' API keys
            start_date: Backtest start date
            end_date: Backtest end date
            initial_capital: Starting capital
        """
        self.api_keys = api_keys
        self.start_date = pd.to_datetime(start_date)
        self.end_date = pd.to_datetime(end_date)
        
        # Initialize strategy
        self.strategy = RegimeAdaptiveStrategy(
            polygon_api_key=api_keys.get('polygon'),
            fred_api_key=api_keys.get('fred'),
            fmp_api_key=api_keys.get('fmp'),
            initial_capital=initial_capital
        )
        
        # Data storage
        self.data_cache_dir = Path("data_cache")
        self.model_cache_dir = Path("model_cache")
        self.results_dir = Path("results")
        
        # Create directories
        for dir_path in [self.data_cache_dir, self.model_cache_dir, self.results_dir]:
            dir_path.mkdir(exist_ok=True)
        
    def load_historical_data(self, tickers: List[str] = None) -> Dict[str, pd.DataFrame]:
        """
        Load historical data for backtesting
        
        Args:
            tickers: List of tickers to load (None for default universe)
            
        Returns:
            Dictionary of ticker -> DataFrame
        """
        print("📊 Loading historical data...")
        
        if tickers is None:
            # Default universe - smaller for testing
            tickers = [
                # Core indices
                'SPY', 'QQQ', 'IWM', 
                # Major stocks
                'AAPL', 'MSFT', 'GOOGL', 'AMZN',
                # Financials
                'JPM', 'BAC',
                # Other sectors
                'XOM', 'JNJ', 'WMT',
                # Volatility
                'VXX',
                # Bonds
                'TLT',
                # Gold
                'GLD'
            ]
        
        historical_data = {}
        
        # Try to load from cache first
        print(f"  🔍 Checking cache for {len(tickers)} tickers...")
        
        for ticker in tqdm(tickers, desc="  Loading data"):
            cache_file = self.data_cache_dir / f"{ticker}.parquet"
            
            if cache_file.exists():
                try:
                    df = pd.read_parquet(cache_file)
                    # Ensure date range matches
                    df = df[(df.index >= self.start_date - timedelta(days=365)) & 
                           (df.index <= self.end_date)]
                    if len(df) > 0:
                        historical_data[ticker] = df
                        continue
                except:
                    pass
            
            # Download if not in cache or cache is invalid
            try:
                print(f"\n  📥 Downloading {ticker}...")
                df = yf.download(
                    ticker,
                    start=self.start_date - timedelta(days=365),  # Extra for indicators
                    end=self.end_date,
                    progress=False,
                    auto_adjust=True,  # Adjust for splits
                    actions=True  # Include dividends
                )
                
                if not df.empty and len(df) > 100:  # Minimum data requirement
                    # Save to cache
                    df.to_parquet(cache_file)
                    historical_data[ticker] = df
                    print(f"  ✓ {ticker} saved to cache ({len(df)} days)")
                else:
                    print(f"  ⚠️  Insufficient data for {ticker}")
            
            except Exception as e:
                print(f"  ⚠️  Error loading {ticker}: {e}")
            
            # Rate limit to avoid hitting yfinance limits
            time.sleep(0.5)
        
        print(f"\n✅ Loaded {len(historical_data)} tickers successfully")
        return historical_data
    
    def run_regime_backtest(self, retrain_models: bool = True):
        """
        Run complete regime-based backtest
        
        Args:
            retrain_models: Whether to retrain models or load from cache
        """
        print("\n🚀 REGIME-ADAPTIVE TRADING STRATEGY BACKTEST")
        print("=" * 60)
        
        # Load historical data
        historical_data = self.load_historical_data()
        
        if len(historical_data) < 10:
            print("❌ Insufficient data loaded")
            return
        
        # Train or load models
        if retrain_models:
            print("\n🧠 Training regime-specific models...")
            self.strategy.train_all_regime_models(historical_data)
            
            # Save models
            try:
                self.strategy.model_trainer.save_models(str(self.model_cache_dir))
            except Exception as e:
                print(f"  ⚠️  Error saving models: {e}")
        else:
            print("\n📂 Loading cached models...")
            try:
                self.strategy.model_trainer.load_models(str(self.model_cache_dir))
                print("  ✅ Models loaded successfully")
            except Exception as e:
                print(f"  ⚠️  No cached models found ({e}), training new models...")
                self.strategy.train_all_regime_models(historical_data)
                try:
                    self.strategy.model_trainer.save_models(str(self.model_cache_dir))
                except:
                    pass
        
        # Run backtest
        print("\n📈 Running backtest...")
        trading_dates = pd.date_range(
            start=self.start_date,
            end=self.end_date,
            freq='B'  # Business days
        )
        
        # Filter to dates where we have data
        available_dates = set()
        for ticker_data in historical_data.values():
            available_dates.update(ticker_data.index)
        
        trading_dates = [d for d in trading_dates if d in available_dates]
        
        # Track detailed results
        daily_results = []
        regime_transitions = []
        
        # Progress tracking
        total_days = len(trading_dates)
        print(f"  📅 Testing {total_days} trading days...")
        
        # Initialize progress bar
        pbar = tqdm(trading_dates, desc="  Backtesting")
        
        for i, current_date in enumerate(pbar):
            # Progress update
            if i % 63 == 0 and i > 0:  # Quarterly
                portfolio_value = self.strategy._calculate_portfolio_value(current_date, historical_data)
                pbar.set_description(f"  Backtesting - Portfolio: ${portfolio_value:,.0f}")
            
            # Get current data slice
            current_data = {}
            for ticker, data in historical_data.items():
                current_slice = data[data.index <= current_date].tail(252)  # Last year of data
                if len(current_slice) >= 20:  # Minimum for indicators
                    current_data[ticker] = current_slice
            
            if len(current_data) < 10:
                continue
            
            # Execute strategy
            try:
                results = self.strategy.execute_regime_adaptive_strategy(
                    current_date,
                    current_data,
                    list(current_data.keys())
                )
                
                daily_results.append({
                    'date': current_date,
                    **results
                })
                
                # Track regime transitions
                if results.get('regime_changed', False):
                    regime_transitions.append({
                        'date': current_date,
                        'new_regime': results['regime'],
                        'confidence': results['confidence'],
                        'portfolio_value': results['portfolio_value']
                    })
                    
                    # Print regime change
                    print(f"\n  🔄 Regime change on {current_date.strftime('%Y-%m-%d')}: "
                          f"{results['regime']} (confidence: {results['confidence']:.2%})")
                
            except Exception as e:
                print(f"\n  ⚠️  Error on {current_date.strftime('%Y-%m-%d')}: {str(e)}")
                # Continue with minimal result
                portfolio_value = self.strategy._calculate_portfolio_value(current_date, historical_data)
                daily_results.append({
                    'date': current_date,
                    'regime': self.strategy.current_regime or 'UNKNOWN',
                    'confidence': 0,
                    'regime_changed': False,
                    'regime_predictions': {},
                    'signals_generated': 0,
                    'trades_executed': 0,
                    'portfolio_value': portfolio_value,
                    'market_breadth': {}
                })
                continue
        
        # Close progress bar
        pbar.close()
        
        # Generate final report
        print("\n📊 Generating performance report...")
        self.backtest_results = self._analyze_backtest_results(daily_results, regime_transitions)
        
        # Save results
        self._save_results(daily_results, regime_transitions)
        
        # Print summary
        self._print_performance_summary()
    
    def _analyze_backtest_results(self, daily_results: List[Dict], 
                                 regime_transitions: List[Dict]) -> Dict:
        """Analyze backtest results"""
        if not daily_results:
            return {}
        
        # Get performance report from strategy
        performance = self.strategy.generate_performance_report()
        
        # Add additional analysis
        performance['total_days'] = len(daily_results)
        performance['regime_transitions'] = len(regime_transitions)
        
        # Regime duration analysis
        if regime_transitions:
            regime_durations = []
            for i in range(len(regime_transitions) - 1):
                duration = (regime_transitions[i+1]['date'] - regime_transitions[i]['date']).days
                regime_durations.append({
                    'regime': regime_transitions[i]['new_regime'],
                    'duration_days': duration
                })
            
            # Average duration by regime
            from collections import defaultdict
            regime_avg_duration = defaultdict(list)
            for rd in regime_durations:
                regime_avg_duration[rd['regime']].append(rd['duration_days'])
            
            performance['avg_regime_duration'] = {
                regime: np.mean(durations) 
                for regime, durations in regime_avg_duration.items()
            }
        
        # Best and worst periods
        if len(daily_results) > 1:
            portfolio_values = [r['portfolio_value'] for r in daily_results]
            daily_returns = []
            
            for i in range(1, len(portfolio_values)):
                if portfolio_values[i-1] > 0:
                    daily_return = (portfolio_values[i] / portfolio_values[i-1] - 1)
                    daily_returns.append(daily_return)
            
            if daily_returns:
                best_day_idx = np.argmax(daily_returns)
                worst_day_idx = np.argmin(daily_returns)
                
                performance['best_day'] = {
                    'date': daily_results[best_day_idx + 1]['date'],
                    'return': daily_returns[best_day_idx],
                    'regime': daily_results[best_day_idx + 1]['regime']
                }
                
                performance['worst_day'] = {
                    'date': daily_results[worst_day_idx + 1]['date'],
                    'return': daily_returns[worst_day_idx],
                    'regime': daily_results[worst_day_idx + 1]['regime']
                }
        
        # Trade statistics
        if self.strategy.trade_history:
            trades_df = pd.DataFrame(self.strategy.trade_history)
            
            # Average holding period
            sell_trades = trades_df[trades_df['action'] == 'SELL']
            if len(sell_trades) > 0:
                performance['avg_holding_days'] = sell_trades['holding_days'].mean()
                
                # Exit reason analysis
                exit_reasons = sell_trades['exit_reason'].value_counts().to_dict()
                performance['exit_reasons'] = exit_reasons
        
        return performance
    
    def _save_results(self, daily_results: List[Dict], regime_transitions: List[Dict]):
        """Save backtest results"""
        try:
            # Save daily results
            if daily_results:
                df_daily = pd.DataFrame(daily_results)
                
                # Extract nested dictionaries
                df_daily['date'] = pd.to_datetime(df_daily['date'])
                df_daily.to_csv(self.results_dir / 'daily_results.csv', index=False)
                
                # Save portfolio values for plotting
                portfolio_data = []
                for result in daily_results:
                    portfolio_data.append({
                        'date': result['date'],
                        'portfolio_value': result['portfolio_value'],
                        'regime': result['regime'],
                        'confidence': result.get('confidence', 0),
                        'signals_generated': result.get('signals_generated', 0),
                        'trades_executed': result.get('trades_executed', 0)
                    })
                
                df_portfolio = pd.DataFrame(portfolio_data)
                df_portfolio.to_csv(self.results_dir / 'portfolio_values.csv', index=False)
            
            # Save regime transitions
            if regime_transitions:
                df_transitions = pd.DataFrame(regime_transitions)
                df_transitions.to_csv(self.results_dir / 'regime_transitions.csv', index=False)
            
            # Save trade history
            if self.strategy.trade_history:
                df_trades = pd.DataFrame(self.strategy.trade_history)
                df_trades.to_csv(self.results_dir / 'trade_history.csv', index=False)
            
            # Save performance summary
            with open(self.results_dir / 'performance_summary.json', 'w') as f:
                # Convert datetime objects to strings for JSON serialization
                def convert_dates(obj):
                    if isinstance(obj, datetime):
                        return obj.strftime('%Y-%m-%d')
                    elif isinstance(obj, dict):
                        return {k: convert_dates(v) for k, v in obj.items()}
                    elif isinstance(obj, list):
                        return [convert_dates(item) for item in obj]
                    return obj
                
                json.dump(convert_dates(self.backtest_results), f, indent=2)
            
            print("  ✅ Results saved successfully")
            
        except Exception as e:
            print(f"  ⚠️  Error saving results: {e}")
    
    def _print_performance_summary(self):
        """Print performance summary"""
        if not self.backtest_results:
            return
        
        print("\n" + "=" * 80)
        print("📊 REGIME-ADAPTIVE STRATEGY PERFORMANCE SUMMARY")
        print("=" * 80)
        
        # Overall Performance
        print("\n💰 OVERALL PERFORMANCE:")
        print(f"Total Return: {self.backtest_results.get('total_return', 0):.2%}")
        print(f"Annualized Return: {self.backtest_results.get('annualized_return', 0):.2%}")
        print(f"Volatility: {self.backtest_results.get('volatility', 0):.2%}")
        print(f"Sharpe Ratio: {self.backtest_results.get('sharpe_ratio', 0):.2f}")
        print(f"Maximum Drawdown: {self.backtest_results.get('max_drawdown', 0):.2%}")
        
        # Trading Statistics
        print(f"\n📈 TRADING STATISTICS:")
        print(f"Total Trades: {self.backtest_results.get('total_trades', 0)}")
        print(f"Win Rate: {self.backtest_results.get('win_rate', 0):.2%}")
        print(f"Regime Transitions: {self.backtest_results.get('regime_transitions', 0)}")
        
        if 'avg_holding_days' in self.backtest_results:
            print(f"Average Holding Period: {self.backtest_results['avg_holding_days']:.1f} days")
        
        # Polygon Features Analysis
        if 'avg_iv_on_entry' in self.backtest_results:
            print(f"\n📊 POLYGON DATA INSIGHTS:")
            print(f"Average IV on Entry: {self.backtest_results['avg_iv_on_entry']:.2%}")
            print(f"Average Intraday Vol: {self.backtest_results['avg_intraday_vol']:.2%}")
        
        # Regime Performance
        print(f"\n🎯 REGIME PERFORMANCE:")
        regime_perf = self.backtest_results.get('regime_performance', {})
        
        if regime_perf:
            print(f"{'Regime':<20} {'Trades':<10} {'Win Rate':<12} {'Total P&L':<15} {'Avg P&L':<12}")
            print("-" * 70)
            
            for regime, perf in regime_perf.items():
                print(f"{regime:<20} {perf['trades']:<10} "
                      f"{perf['win_rate']:<12.2%} "
                      f"${perf['total_pnl']:<14,.2f} "
                      f"${perf['avg_pnl']:<11,.2f}")
        
        # Exit Reasons
        if 'exit_reasons' in self.backtest_results:
            print(f"\n🚪 EXIT REASONS:")
            for reason, count in self.backtest_results['exit_reasons'].items():
                print(f"{reason}: {count}")
        
        # Best/Worst Days
        if 'best_day' in self.backtest_results:
            best = self.backtest_results['best_day']
            worst = self.backtest_results['worst_day']
            
            print(f"\n📅 EXTREME DAYS:")
            print(f"Best Day: {best['date']} "
                  f"({best['return']:.2%}) in {best['regime']} regime")
            print(f"Worst Day: {worst['date']} "
                  f"({worst['return']:.2%}) in {worst['regime']} regime")
        
        # Current State
        print(f"\n🔍 CURRENT STATE:")
        print(f"Current Regime: {self.backtest_results.get('current_regime', 'UNKNOWN')}")
        print(f"Regime Confidence: {self.backtest_results.get('regime_confidence', 0):.2%}")
    
    def plot_results(self):
        """Generate performance plots"""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            # Set style
            plt.style.use('seaborn-v0_8-darkgrid')
            sns.set_palette("husl")
            
            # Load results
            df_portfolio = pd.read_csv(self.results_dir / 'portfolio_values.csv')
            df_portfolio['date'] = pd.to_datetime(df_portfolio['date'])
            
            # Create figure with subplots
            fig, axes = plt.subplots(3, 1, figsize=(12, 10))
            
            # 1. Portfolio Value with Regime Coloring
            ax1 = axes[0]
            
            # Plot portfolio value
            ax1.plot(df_portfolio['date'], df_portfolio['portfolio_value'], 
                    linewidth=2, color='black', label='Portfolio Value')
            
            # Color background by regime
            regimes = df_portfolio['regime'].unique()
            regime_colors = {
                'BULL_QUIET': 'lightgreen',
                'BULL_VOLATILE': 'green',
                'BEAR_QUIET': 'lightcoral',
                'BEAR_VOLATILE': 'darkred',
                'SIDEWAYS_LOW_VOL': 'lightblue',
                'SIDEWAYS_HIGH_VOL': 'blue',
                'CRISIS': 'red',
                'RECOVERY': 'gold'
            }
            
            # Create regime patches
            current_regime = df_portfolio.iloc[0]['regime']
            regime_start = df_portfolio.iloc[0]['date']
            
            for i in range(1, len(df_portfolio)):
                if df_portfolio.iloc[i]['regime'] != current_regime:
                    # Draw patch for previous regime
                    ax1.axvspan(regime_start, df_portfolio.iloc[i-1]['date'],
                               alpha=0.2, color=regime_colors.get(current_regime, 'gray'),
                               label=current_regime if current_regime not in ax1.get_legend_handles_labels()[1] else '')
                    
                    # Start new regime
                    current_regime = df_portfolio.iloc[i]['regime']
                    regime_start = df_portfolio.iloc[i]['date']
            
            # Draw final regime
            ax1.axvspan(regime_start, df_portfolio.iloc[-1]['date'],
                       alpha=0.2, color=regime_colors.get(current_regime, 'gray'),
                       label=current_regime if current_regime not in ax1.get_legend_handles_labels()[1] else '')
            
            ax1.set_title('Portfolio Value by Market Regime', fontsize=14)
            ax1.set_xlabel('Date')
            ax1.set_ylabel('Portfolio Value ($)')
            ax1.legend(loc='upper left', fontsize=8)
            ax1.grid(True, alpha=0.3)
            
            # Format y-axis
            ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
            
            # 2. Daily Returns Distribution by Regime
            ax2 = axes[1]
            
            # Calculate daily returns
            df_portfolio['returns'] = df_portfolio['portfolio_value'].pct_change()
            
            # Box plot of returns by regime
            returns_by_regime = []
            labels = []
            
            for regime in regimes:
                regime_returns = df_portfolio[df_portfolio['regime'] == regime]['returns'].dropna()
                if len(regime_returns) > 0:
                    returns_by_regime.append(regime_returns)
                    labels.append(regime)
            
            if returns_by_regime:
                bp = ax2.boxplot(returns_by_regime, labels=labels, patch_artist=True)
                
                # Color boxes
                for patch, regime in zip(bp['boxes'], labels):
                    patch.set_facecolor(regime_colors.get(regime, 'gray'))
                    patch.set_alpha(0.7)
            
            ax2.set_title('Return Distribution by Regime', fontsize=14)
            ax2.set_xlabel('Regime')
            ax2.set_ylabel('Daily Returns')
            ax2.grid(True, alpha=0.3)
            ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            
            # Rotate x labels
            plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
            
            # 3. Drawdown Chart
            ax3 = axes[2]
            
            # Calculate drawdown
            running_max = df_portfolio['portfolio_value'].expanding().max()
            drawdown = (df_portfolio['portfolio_value'] - running_max) / running_max
            
            ax3.fill_between(df_portfolio['date'], drawdown, 0, 
                           color='red', alpha=0.3, label='Drawdown')
            ax3.plot(df_portfolio['date'], drawdown, 
                    color='darkred', linewidth=1)
            
            ax3.set_title('Portfolio Drawdown', fontsize=14)
            ax3.set_xlabel('Date')
            ax3.set_ylabel('Drawdown (%)')
            ax3.grid(True, alpha=0.3)
            
            # Format y-axis as percentage
            ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.0%}'.format(y)))
            
            # Add max drawdown line
            max_dd = drawdown.min()
            max_dd_date = df_portfolio.loc[drawdown.idxmin(), 'date']
            ax3.axhline(y=max_dd, color='red', linestyle=':', alpha=0.7)
            ax3.text(max_dd_date, max_dd, f'Max DD: {max_dd:.1%}', 
                    verticalalignment='top', fontsize=9)
            
            plt.tight_layout()
            plt.savefig(self.results_dir / 'performance_plot.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print("\n📊 Performance plots saved to results/performance_plot.png")
            
            # Additional plots
            self._plot_regime_analysis()
            
        except Exception as e:
            print(f"⚠️  Error creating plots: {e}")
    
    def _plot_regime_analysis(self):
        """Create regime-specific analysis plots"""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            # Check if trade history exists
            trade_history_file = self.results_dir / 'trade_history.csv'
            if not trade_history_file.exists():
                print("  ⚠️  No trade history to plot")
                return
            
            # Load trade history
            df_trades = pd.read_csv(trade_history_file)
            df_trades['date'] = pd.to_datetime(df_trades['date'])
            
            # Filter for completed trades
            completed_trades = df_trades[df_trades['action'] == 'SELL'].copy()
            
            if completed_trades.empty:
                print("  ⚠️  No completed trades to analyze")
                return
            
            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            
            # 1. Win Rate by Regime
            ax1 = axes[0, 0]
            
            regime_stats = completed_trades.groupby('regime').agg({
                'pnl': ['count', lambda x: (x > 0).sum(), 'mean']
            }).round(2)
            
            if not regime_stats.empty:
                regime_stats.columns = ['trades', 'wins', 'avg_pnl']
                regime_stats['win_rate'] = regime_stats['wins'] / regime_stats['trades']
                
                regime_stats['win_rate'].plot(kind='bar', ax=ax1, color='steelblue')
                ax1.set_title('Win Rate by Regime')
                ax1.set_ylabel('Win Rate')
                ax1.set_ylim(0, 1)
                ax1.axhline(y=0.5, color='red', linestyle='--', alpha=0.5)
                
                # Rotate x labels
                plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
            
            # 2. Average P&L by Regime
            ax2 = axes[0, 1]
            if 'avg_pnl' in regime_stats.columns:
                colors = ['green' if x > 0 else 'red' for x in regime_stats['avg_pnl']]
                regime_stats['avg_pnl'].plot(kind='bar', ax=ax2, color=colors)
                ax2.set_title('Average P&L by Regime')
                ax2.set_ylabel('Average P&L ($)')
                ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)
                
                # Rotate x labels
                plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
            
            # 3. Trade Distribution Over Time
            ax3 = axes[1, 0]
            
            buy_trades = df_trades[df_trades['action'] == 'BUY'].copy()
            trade_counts = buy_trades.groupby(
                pd.Grouper(key='date', freq='M')
            ).size()
            
            if not trade_counts.empty:
                trade_counts.plot(ax=ax3, kind='line', marker='o')
                ax3.set_title('Trade Frequency Over Time')
                ax3.set_ylabel('Number of Trades')
                ax3.set_xlabel('Date')
            
            # 4. P&L Distribution
            ax4 = axes[1, 1]
            
            if 'pnl_pct' in completed_trades.columns:
                completed_trades['pnl_pct'].hist(bins=30, ax=ax4, color='skyblue', edgecolor='black')
                ax4.set_title('P&L Distribution')
                ax4.set_xlabel('Return (%)')
                ax4.set_ylabel('Frequency')
                ax4.axvline(x=0, color='red', linestyle='--', alpha=0.5)
                
                # Add mean line
                mean_return = completed_trades['pnl_pct'].mean()
                ax4.axvline(x=mean_return, color='green', linestyle='--', alpha=0.7)
                ax4.text(mean_return, ax4.get_ylim()[1] * 0.9, 
                        f'Mean: {mean_return:.2%}', rotation=90, verticalalignment='bottom')
            
            plt.tight_layout()
            plt.savefig(self.results_dir / 'regime_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print("📊 Regime analysis plots saved to results/regime_analysis.png")
            
        except Exception as e:
            print(f"⚠️  Error creating regime analysis plots: {e}")


def main():
    """
    Main execution function
    """
    print("🚀 REGIME-ADAPTIVE TRADING SYSTEM")
    print("=" * 60)
    
    # API Keys
    API_KEYS = {
        'polygon': 'GMRQHuE0R2B3QxyG07k5kqqADUro8T66',
        'fred': 'c4ac897a9e9b63d25065ed95c639dcaa',
        'fmp': 'giNSYIuVR1KgfjlQCEWmkYybAx6ZgssO'
    }
    
    # Initialize system
    trading_system = RegimeTradingSystem(
        api_keys=API_KEYS,
        start_date="2020-01-01",  # Start from 2020 for faster testing
        end_date="2024-12-31",
        initial_capital=100000
    )
    
    # Run backtest
    trading_system.run_regime_backtest(retrain_models=True)
    
    # Generate plots
    trading_system.plot_results()
    
    print("\n✅ Backtest complete! Check the 'results' folder for detailed outputs.")
    print("\nFiles created:")
    print("  - results/portfolio_values.csv")
    print("  - results/trade_history.csv")
    print("  - results/regime_transitions.csv")
    print("  - results/performance_summary.json")
    print("  - results/performance_plot.png")
    print("  - results/regime_analysis.png")


if __name__ == "__main__":
    main()