"""
Regime-Adaptive Trading Strategy with Full Polygon Integration
Integrates regime detection, model selection, and execution
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import warnings
from collections import defaultdict
import requests
import time

# Import your existing modules
from regime_detectorv2 import MarketRegimeDetector
from regime_models import RegimeSpecificModelTrainer
from polygon_data import PolygonSDKEnhancer
from fred import FREDMacroSignals

warnings.filterwarnings('ignore')

class RegimeAdaptiveStrategy:
    """
    Advanced trading strategy that adapts to market regimes
    Enhanced with full Polygon data integration
    """
    
    def __init__(self, 
                 polygon_api_key: str,
                 fred_api_key: str,
                 fmp_api_key: str,
                 initial_capital: float = 100000):
        """
        Initialize regime-adaptive strategy
        
        Args:
            polygon_api_key: Polygon.io API key
            fred_api_key: FRED API key
            fmp_api_key: FMP API key
            initial_capital: Starting capital
        """
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        
        # Initialize components
        self.regime_detector = MarketRegimeDetector(fred_api_key, fmp_api_key)
        self.model_trainer = RegimeSpecificModelTrainer(self.regime_detector)
        self.polygon_enhancer = PolygonSDKEnhancer(polygon_api_key)
        self.fred_enhancer = FREDMacroSignals(fred_api_key)
        
        # Portfolio management
        self.positions = {}
        self.trade_history = []
        self.portfolio_values = []
        
        # Risk management parameters by regime
        self.risk_params = {
            'BULL_QUIET': {
                'max_position_size': 0.15,
                'max_portfolio_risk': 0.85,
                'stop_loss': 0.08,
                'take_profit': 0.20,
                'max_positions': 15
            },
            'BULL_VOLATILE': {
                'max_position_size': 0.10,
                'max_portfolio_risk': 0.70,
                'stop_loss': 0.06,
                'take_profit': 0.15,
                'max_positions': 10
            },
            'BEAR_QUIET': {
                'max_position_size': 0.05,
                'max_portfolio_risk': 0.40,
                'stop_loss': 0.04,
                'take_profit': 0.08,
                'max_positions': 5
            },
            'BEAR_VOLATILE': {
                'max_position_size': 0.03,
                'max_portfolio_risk': 0.20,
                'stop_loss': 0.03,
                'take_profit': 0.06,
                'max_positions': 3
            },
            'SIDEWAYS_LOW_VOL': {
                'max_position_size': 0.12,
                'max_portfolio_risk': 0.75,
                'stop_loss': 0.05,
                'take_profit': 0.10,
                'max_positions': 12
            },
            'SIDEWAYS_HIGH_VOL': {
                'max_position_size': 0.08,
                'max_portfolio_risk': 0.60,
                'stop_loss': 0.05,
                'take_profit': 0.12,
                'max_positions': 8
            },
            'CRISIS': {
                'max_position_size': 0.02,
                'max_portfolio_risk': 0.10,
                'stop_loss': 0.02,
                'take_profit': 0.05,
                'max_positions': 2
            },
            'RECOVERY': {
                'max_position_size': 0.20,
                'max_portfolio_risk': 0.90,
                'stop_loss': 0.10,
                'take_profit': 0.30,
                'max_positions': 20
            }
        }
        
        # Performance tracking
        self.regime_performance = defaultdict(lambda: {
            'trades': 0,
            'wins': 0,
            'total_pnl': 0,
            'avg_return': 0,
            'sharpe': 0,
            'max_drawdown': 0
        })
        
        # Current state
        self.current_regime = None
        self.regime_confidence = 0
        self.last_regime_change = None
        
        # Market breadth cache
        self.market_breadth_cache = {}
        self.cache_duration = 300  # 5 minutes
        
    def execute_regime_adaptive_strategy(self, current_date: datetime, 
                                   current_data: Dict[str, pd.DataFrame],
                                   tickers: List[str]) -> Dict:
        """
        Execute strategy based on current regime with full Polygon data integration
    
        Args:
            current_date: Current trading date
            current_data: Current market data
            tickers: Universe of tradeable tickers
        
        Returns:
            Dictionary of execution results
        """
        print(f"\n📅 Executing strategy for {current_date.strftime('%Y-%m-%d')}")
    
        # Get market breadth from Polygon
        market_breadth = self._get_cached_market_breadth(current_date)
    
        # Enhance market data with breadth indicators
        market_data = self._prepare_market_data(current_data)
        for key, value in market_breadth.items():
            market_data[f'breadth_{key}'] = value
    
        # Detect current regime
        current_regime, confidence = self.regime_detector.detect_current_regime(market_data, current_date)
    
        # Check for regime change
        regime_changed = False
        if current_regime != self.current_regime:
            regime_changed = True
            self._handle_regime_change(current_regime, self.current_regime, current_date)
    
        self.current_regime = current_regime
        self.regime_confidence = confidence
    
        # Get regime change predictions
        regime_predictions = self.regime_detector.predict_regime_transition(market_data, current_date)
        regime_signals = self.regime_detector.get_regime_change_signals(market_data, current_date)
    
        # Adjust positions if regime change is likely
        if regime_signals.get('regime_change_probability', 0) > 0.7:
            self._prepare_for_regime_change(regime_predictions, current_date)
    
        # Filter tickers based on regime and liquidity
        filtered_tickers = self._filter_tickers_for_regime(tickers, current_regime, current_data)
    
        # Get enhanced features from Polygon for top candidates
        enhanced_tickers = []
        api_calls = 0
        max_api_calls = 10  # Can be more generous with 5-year data access
    
        for ticker in filtered_tickers[:30]:  # Process more tickers
            if api_calls >= max_api_calls:
                break
            
            try:
                # Skip if we already have a position
                if any(pos['ticker'] == ticker for pos in self.positions.values()):
                    continue
            
             # Get current price data
                if ticker in current_data:
                    ticker_data = current_data[ticker]
                
                    # Get base features
                    base_features = self._calculate_base_features(ticker_data)
                
                    # Enhance with Polygon data
                    polygon_features = self.polygon_enhancer.enhance_strategy_features(
                        ticker, current_date, base_features
                    )
                    api_calls += 1
                
                    # Store enhanced ticker data
                    enhanced_tickers.append({
                        'ticker': ticker,
                        'data': ticker_data,
                        'features': polygon_features,
                        'regime_fit': self._calculate_regime_fit_score(polygon_features, current_regime)
                    })
                
                    # Small rate limit to be safe
                    time.sleep(0.1)
                
            except Exception as e:
                print(f"  ⚠️ Error enhancing {ticker}: {e}")
                continue
    
        # Sort by regime fit score
        enhanced_tickers.sort(key=lambda x: x['regime_fit'], reverse=True)
    
        # Get signals from regime-specific models
        # Pass the full current_data dictionary to get_regime_specific_signals
        signals = self.model_trainer.get_regime_specific_signals(
            current_regime, 
            current_data,  # This is the full dictionary of ticker data
            [t['ticker'] for t in enhanced_tickers[:20]]  # Top 20 by regime fit
        )
    
        # Enhance signals with Polygon features
        for ticker, signal in signals.items():
            ticker_info = next((t for t in enhanced_tickers if t['ticker'] == ticker), None)
            if ticker_info:
                signal['polygon_features'] = ticker_info['features']
                signal['regime_fit'] = ticker_info['regime_fit']
    
        # Filter and enhance signals
        filtered_signals = self._filter_signals_by_regime_and_features(
            signals, current_regime, regime_signals, market_breadth
        )
    
        # Execute trades with enhanced data
        execution_results = self._execute_trades_enhanced(
            filtered_signals, current_date, enhanced_tickers, current_data
        )
    
        # Manage existing positions
        self._manage_positions(current_date, current_data, current_regime)
    
        # Update portfolio value
        portfolio_value = self._calculate_portfolio_value(current_date, current_data)
        self.portfolio_values.append({
            'date': current_date,
            'value': portfolio_value,
            'regime': current_regime,
            'confidence': confidence,
            'positions': len(self.positions),
            'cash': self.current_capital,
            'market_breadth': market_breadth.get('market_breadth_score', 0.5)
        })
    
        return {
            'regime': current_regime,
            'confidence': confidence,
            'regime_changed': regime_changed,
            'regime_predictions': regime_predictions,
            'signals_generated': len(signals),
            'trades_executed': execution_results['trades_executed'],
            'portfolio_value': portfolio_value,
            'market_breadth': market_breadth
        }

    def _execute_trades_enhanced(self, signals: Dict, current_date: datetime, 
                            enhanced_tickers: List[Dict], 
                            current_data: Dict[str, pd.DataFrame]) -> Dict:
        """Execute trades with enhanced Polygon features for position sizing"""
        trades_executed = 0
        trade_details = []
    
        risk_params = self.risk_params[self.current_regime]
    
        # Calculate available capital
        portfolio_value = self._calculate_portfolio_value(current_date, current_data)
        used_capital = sum(pos['cost_basis'] for pos in self.positions.values())
        available_capital = portfolio_value * risk_params['max_portfolio_risk'] - used_capital
    
        for ticker, signal in signals.items():
            if available_capital <= 0:
                break
        
            # Find enhanced ticker info
            ticker_info = next((t for t in enhanced_tickers if t['ticker'] == ticker), None)
            if not ticker_info:
                continue
        
            # Get current price (handle multi-level columns)
            ticker_data = ticker_info['data']
            if isinstance(ticker_data.columns, pd.MultiIndex):
                close_col = None
                for col in ticker_data.columns:
                    if isinstance(col, tuple) and 'Close' in col:
                        close_col = col
                        break
                current_price = ticker_data[close_col].iloc[-1] if close_col else ticker_data.iloc[:, 0].iloc[-1]
            else:
                current_price = ticker_data['Close'].iloc[-1] if 'Close' in ticker_data.columns else ticker_data.iloc[:, 0].iloc[-1]
        
            # Calculate enhanced position size using Polygon features
            polygon_features = ticker_info.get('features', {})
            position_size = self._calculate_position_size_enhanced(
                signal, 
                current_price, 
                available_capital,
                polygon_features,
                portfolio_value
            )
        
            if position_size > 0:
                # Execute trade
                position_id = f"{ticker}_{current_date.strftime('%Y%m%d')}_{len(self.positions)}"
            
                self.positions[position_id] = {
                    'ticker': ticker,
                    'entry_date': current_date,
                    'entry_price': current_price,
                    'shares': int(position_size / current_price),
                    'cost_basis': position_size,
                    'signal': signal,
                    'regime': self.current_regime,
                    'stop_loss': current_price * (1 - risk_params['stop_loss']),
                    'take_profit': current_price * (1 + risk_params['take_profit']),
                    'size': position_size / portfolio_value,
                    'polygon_features': polygon_features
                }
            
                self.current_capital -= position_size
                available_capital -= position_size
                trades_executed += 1
            
                trade_details.append({
                    'ticker': ticker,
                    'action': 'BUY',
                    'shares': self.positions[position_id]['shares'],
                    'price': current_price,
                    'value': position_size,
                    'signal_strength': signal['strength'],
                    'regime_fit': ticker_info.get('regime_fit', 0),
                    'rsi': polygon_features.get('rsi_14', 50),
                    'iv_level': polygon_features.get('iv_level', 0.25)
                })
            
                # Record trade with enhanced details
                self.trade_history.append({
                    'date': current_date,
                    'ticker': ticker,
                    'action': 'BUY',
                    'shares': self.positions[position_id]['shares'],
                    'price': current_price,
                    'regime': self.current_regime,
                    'signal': signal,
                    'rsi_14': polygon_features.get('rsi_14', None),
                    'sma_20': polygon_features.get('sma_20', None),
                    'macd': polygon_features.get('macd', None),
                    'iv_level': polygon_features.get('iv_level', None),
                    'intraday_vol': polygon_features.get('intraday_volatility', None),
                    'realized_vol_20d': polygon_features.get('realized_vol_20d', None),
                    'debt_to_equity': polygon_features.get('debt_to_equity', None),
                    'fcf_margin': polygon_features.get('fcf_margin', None)
                })
    
        return {
            'trades_executed': trades_executed,
            'trade_details': trade_details
        }

    def _calculate_position_size_enhanced(self, signal: Dict, price: float, 
                                    available_capital: float, 
                                    polygon_features: Dict,
                                    portfolio_value: float) -> float:
        """Enhanced position sizing using all Polygon features"""
        risk_params = self.risk_params[self.current_regime]
    
        # Base position size
        base_size = available_capital * risk_params['max_position_size']
    
        # Start with signal strength
        size = base_size * signal['strength']
    
        # Adjust by model agreement
        size *= signal.get('model_agreement', 1.0)
    
        # Technical indicator adjustments
        if 'rsi_14' in polygon_features and polygon_features['rsi_14'] is not None:
            rsi = polygon_features['rsi_14']
            if rsi > 70:  # Overbought
                size *= 0.7
            elif rsi < 30:  # Oversold
                size *= 1.2 if signal['direction'] == 'BUY' else 0.8
    
        # Volatility adjustment using realized volatility
        if 'realized_vol_20d' in polygon_features and polygon_features['realized_vol_20d'] is not None:
            vol_20d = polygon_features['realized_vol_20d']
            target_vol = 0.15  # 15% target volatility
            vol_adjustment = min(2.0, max(0.5, target_vol / max(vol_20d, 0.05)))
            size *= vol_adjustment
    
        # Intraday volatility adjustment (if available)
        if 'intraday_volatility' in polygon_features and polygon_features['intraday_volatility'] is not None:
            intraday_vol = polygon_features['intraday_volatility']
            if intraday_vol > 0.03:  # High intraday volatility
                size *= 0.8
            elif intraday_vol < 0.01:  # Very low volatility
                size *= 1.1
    
        # Volume/liquidity adjustment
        if 'volume_ratio_5_20' in polygon_features and polygon_features['volume_ratio_5_20'] is not None:
            vol_ratio = polygon_features['volume_ratio_5_20']
            if vol_ratio < 0.5:  # Low recent volume
                size *= 0.7
            elif vol_ratio > 2.0:  # High recent volume
                size *= 0.9  # Be cautious of volume spikes
    
        # Fundamental quality adjustment (for certain regimes)
        if self.current_regime in ['BEAR_QUIET', 'BEAR_VOLATILE', 'CRISIS']:
            # In bear markets, favor quality
            if 'debt_to_equity' in polygon_features and polygon_features['debt_to_equity'] is not None:
                debt_ratio = polygon_features['debt_to_equity']
                if debt_ratio < 0.3:
                    size *= 1.3
                elif debt_ratio > 1.0:
                    size *= 0.5
        
            if 'current_ratio' in polygon_features and polygon_features['current_ratio'] is not None:
                current_ratio = polygon_features['current_ratio']
                if current_ratio > 2.0:
                    size *= 1.1
                elif current_ratio < 1.0:
                    size *= 0.7
    
        # Momentum quality (for bull markets)
        if self.current_regime in ['BULL_QUIET', 'BULL_VOLATILE', 'RECOVERY']:
            if 'macd' in polygon_features and polygon_features['macd'] is not None:
                macd = polygon_features['macd']
                macd_signal = polygon_features.get('macd_signal', 0)
                if macd > macd_signal and macd > 0:
                    size *= 1.1
    
        # Options market sentiment (if available)
        if 'iv_level' in polygon_features and polygon_features['iv_level'] is not None:
            iv_level = polygon_features['iv_level']
            if signal.get('position_sizing') == 'volatility_scaled':
                # Kelly-like sizing based on IV
                size *= min(1.5, max(0.5, 0.25 / max(iv_level, 0.1)))
    
        # Market breadth adjustment
        if 'market_breadth_score' in polygon_features:
            breadth_score = polygon_features['market_breadth_score']
        else:
            breadth_score = 0.5
    
        if self.current_regime in ['BULL_QUIET', 'BULL_VOLATILE']:
            if breadth_score < 0.3:  # Poor breadth in bull market
                size *= 0.6
    
        # Ensure within limits
        size = min(size, base_size * 1.5)  # Max 150% of base size
        size = max(0, size)
    
        # Final portfolio risk check
        current_positions_value = sum(pos['cost_basis'] for pos in self.positions.values())
        if (current_positions_value + size) / portfolio_value > 0.95:
            # Don't exceed 95% invested
            size = max(0, portfolio_value * 0.95 - current_positions_value)
    
        return size
    
    def _get_cached_market_breadth(self, date: datetime) -> Dict:
        """Get market breadth with caching"""
        cache_key = date.strftime('%Y-%m-%d')
        
        # Check cache
        if cache_key in self.market_breadth_cache:
            cached_time, cached_data = self.market_breadth_cache[cache_key]
            if (datetime.now() - cached_time).seconds < self.cache_duration:
                return cached_data
        
        # Get fresh data
        breadth = self.polygon_enhancer.get_market_breadth(date)
        
        # Cache it
        self.market_breadth_cache[cache_key] = (datetime.now(), breadth)
        
        return breadth
    
    def _calculate_base_features(self, ticker_data: pd.DataFrame) -> Dict:
        """Calculate base features from price data"""
        features = {}
        
        # Handle multi-level columns
        if isinstance(ticker_data.columns, pd.MultiIndex):
            close_col = None
            volume_col = None
            for col in ticker_data.columns:
                if isinstance(col, tuple) and 'Close' in col:
                    close_col = col
                if isinstance(col, tuple) and 'Volume' in col:
                    volume_col = col
            
            close_prices = ticker_data[close_col] if close_col else ticker_data.iloc[:, 0]
            volume = ticker_data[volume_col] if volume_col else None
        else:
            close_prices = ticker_data['Close'] if 'Close' in ticker_data.columns else ticker_data.iloc[:, 0]
            volume = ticker_data['Volume'] if 'Volume' in ticker_data.columns else None
        
        # Price-based features
        features['return_1d'] = close_prices.pct_change(1).iloc[-1]
        features['return_5d'] = close_prices.pct_change(5).iloc[-1]
        features['return_20d'] = close_prices.pct_change(20).iloc[-1]
        
        # Volatility
        returns = close_prices.pct_change()
        features['volatility_20d'] = returns.tail(20).std() * np.sqrt(252)
        
        # Trend
        sma_20 = close_prices.tail(20).mean()
        sma_50 = close_prices.tail(50).mean() if len(close_prices) >= 50 else sma_20
        features['price_vs_sma20'] = (close_prices.iloc[-1] / sma_20 - 1) if sma_20 > 0 else 0
        features['price_vs_sma50'] = (close_prices.iloc[-1] / sma_50 - 1) if sma_50 > 0 else 0
        
        # Volume features
        if volume is not None:
            vol_20d = volume.tail(20).mean()
            features['volume_ratio'] = volume.iloc[-1] / vol_20d if vol_20d > 0 else 1.0
        else:
            features['volume_ratio'] = 1.0
        
        return features
    
    def _calculate_regime_fit_score(self, features: Dict, regime: str) -> float:
        """Calculate how well a stock fits the current regime"""
        score = 0.5  # Base score
        
        if regime == 'BULL_QUIET':
            # Prefer steady uptrend, low volatility
            if features.get('return_20d', 0) > 0.05:
                score += 0.2
            if features.get('intraday_volatility', 0.02) < 0.015:
                score += 0.2
            if features.get('price_vs_sma20', 0) > 0:
                score += 0.1
                
        elif regime == 'BULL_VOLATILE':
            # High momentum with protection
            if features.get('return_5d', 0) > 0.02:
                score += 0.2
            if features.get('rsi_14', 50) < 70:  # Not overbought
                score += 0.1
            if features.get('iv_level', 0.25) < 0.35:  # Not extreme IV
                score += 0.1
                
        elif regime == 'BEAR_QUIET':
            # Defensive stocks with low debt
            if features.get('debt_to_equity', 1) < 0.5:
                score += 0.2
            if features.get('current_ratio', 1.5) > 2:
                score += 0.1
            if features.get('fcf_margin', 0.05) > 0.1:
                score += 0.1
                
        elif regime == 'BEAR_VOLATILE':
            # Ultra-defensive, high cash
            if features.get('debt_to_equity', 1) < 0.3:
                score += 0.3
            if features.get('volatility_20d', 0.2) < 0.15:
                score += 0.2
                
        elif regime == 'SIDEWAYS_LOW_VOL':
            # Mean reversion candidates
            z_score = abs(features.get('price_vs_sma20', 0))
            if 0.02 < z_score < 0.05:  # Away from mean but not too far
                score += 0.3
            if features.get('volume_ratio', 1) > 1.2:
                score += 0.1
                
        elif regime == 'SIDEWAYS_HIGH_VOL':
            # High IV for options strategies
            if features.get('iv_level', 0.25) > 0.3:
                score += 0.2
            if features.get('iv_skew', 0) < 0:  # Put skew
                score += 0.1
                
        elif regime == 'CRISIS':
            # Cash-rich, minimal debt
            if features.get('debt_to_equity', 1) == 0:
                score += 0.4
            if features.get('current_ratio', 1.5) > 3:
                score += 0.2
                
        elif regime == 'RECOVERY':
            # Beaten down quality
            if features.get('return_20d', 0) < -0.1 and features.get('return_5d', 0) > 0:
                score += 0.3
            if features.get('gross_margin', 0.3) > 0.4:
                score += 0.2
        
        return min(1.0, max(0.0, score))
    
    def _filter_tickers_for_regime(self, tickers: List[str], regime: str, 
                                 current_data: Dict[str, pd.DataFrame]) -> List[str]:
        """Pre-filter tickers based on regime characteristics"""
        filtered = []
        
        for ticker in tickers:
            if ticker not in current_data:
                continue
            
            # Basic liquidity check
            ticker_data = current_data[ticker]
            if len(ticker_data) < 20:
                continue
            
            # Get close prices
            if isinstance(ticker_data.columns, pd.MultiIndex):
                close_col = None
                volume_col = None
                for col in ticker_data.columns:
                    if isinstance(col, tuple) and 'Close' in col:
                        close_col = col
                    if isinstance(col, tuple) and 'Volume' in col:
                        volume_col = col
                close_prices = ticker_data[close_col] if close_col else ticker_data.iloc[:, 0]
                volume = ticker_data[volume_col] if volume_col else None
            else:
                close_prices = ticker_data['Close'] if 'Close' in ticker_data.columns else ticker_data.iloc[:, 0]
                volume = ticker_data['Volume'] if 'Volume' in ticker_data.columns else None
            
            # Price filter (avoid penny stocks)
            if close_prices.iloc[-1] < 5:
                continue
            
            # Volume filter
            if volume is not None:
                avg_volume = volume.tail(20).mean()
                if avg_volume < 100000:  # Minimum liquidity
                    continue
            
            # Regime-specific filters
            if regime in ['CRISIS', 'BEAR_VOLATILE']:
                # Only highly liquid stocks
                if volume is not None and avg_volume < 1000000:
                    continue
            
            filtered.append(ticker)
        
        return filtered
    
    def _filter_signals_by_regime_and_features(self, signals: Dict, regime: str, 
                                             regime_signals: Dict, 
                                             market_breadth: Dict) -> Dict:
        """Enhanced signal filtering using Polygon features"""
        filtered = {}
        
        risk_params = self.risk_params[regime]
        
        for ticker, signal in signals.items():
            # Check basic signal strength
            if signal['strength'] < 0.6:
                continue
            
            # Get Polygon features
            polygon_features = signal.get('polygon_features', {})
            
            # Regime-specific filters
            if regime == 'CRISIS':
                # Only highest quality in crisis
                if signal['confidence'] < 0.9:
                    continue
                if polygon_features.get('debt_to_equity', 1) > 0.5:
                    continue
                    
            elif regime in ['BEAR_VOLATILE', 'BEAR_QUIET']:
                # Defensive filters
                if signal.get('risk_level') not in ['very_conservative', 'ultra_conservative']:
                    continue
                # Check IV isn't too high (avoid falling knives)
                if polygon_features.get('iv_level', 0.25) > 0.5:
                    continue
                    
            elif regime == 'BULL_QUIET':
                # Avoid overheated stocks
                if polygon_features.get('rsi_14', 50) > 75:
                    continue
                # Prefer stocks with good breadth participation
                if market_breadth.get('advance_decline_ratio', 1) < 0.5:
                    continue
                    
            elif regime == 'SIDEWAYS_HIGH_VOL':
                # Need high IV for options strategies
                if polygon_features.get('iv_level', 0.25) < 0.3:
                    continue
            
            # Market breadth filter
            breadth_score = market_breadth.get('market_breadth_score', 0.5)
            if breadth_score < 0.3 and signal['direction'] == 'BUY':
                # Poor breadth, reduce long signals
                signal['strength'] *= 0.7
            
            # Intraday momentum filter
            if polygon_features.get('intraday_momentum', 0) < -0.02 and signal['direction'] == 'BUY':
                # Negative intraday momentum
                continue
            
            # Volume confirmation
            if polygon_features.get('volume_concentration', 0.6) > 0.8:
                # Too much volume in open/close, might be manipulation
                signal['strength'] *= 0.8
            
            # Options flow confirmation
            if signal['direction'] == 'BUY' and polygon_features.get('put_call_volume_ratio', 1) > 2:
                # Heavy put buying, bearish signal
                continue
            
            filtered[ticker] = signal
        
        # Limit number of signals based on regime
        max_new_positions = risk_params['max_positions'] - len(self.positions)
        if len(filtered) > max_new_positions:
            # Sort by combination of strength and regime fit
            sorted_signals = sorted(
                filtered.items(),
                key=lambda x: x[1]['strength'] * x[1].get('regime_fit', 1),
                reverse=True
            )
            filtered = dict(sorted_signals[:max_new_positions])
        
        return filtered
    
    def _calculate_position_size(self, signal: Dict, price: float, 
                               available_capital: float, 
                               polygon_features: Dict) -> float:
        """Enhanced position sizing using Polygon features"""
        risk_params = self.risk_params[self.current_regime]
        
        # Base position size
        base_size = available_capital * risk_params['max_position_size']
        
        # Adjust by signal strength
        size = base_size * signal['strength']
        
        # Adjust by model agreement
        size *= signal.get('model_agreement', 1.0)
        
        # Volatility adjustment using Polygon data
        intraday_vol = polygon_features.get('intraday_volatility', 0.02)
        if intraday_vol > 0.03:  # High intraday volatility
            size *= 0.7
        elif intraday_vol < 0.01:  # Very low volatility
            size *= 1.2
        
        # IV adjustment for options-based sizing
        iv_level = polygon_features.get('iv_level', 0.25)
        if signal.get('position_sizing') == 'volatility_scaled':
            # Kelly-like sizing based on IV
            target_vol = 0.15  # Target 15% volatility
            size *= (target_vol / max(iv_level, 0.1))
        
        # Liquidity adjustment
        avg_trades = polygon_features.get('avg_trades_per_bar', 100)
        if avg_trades < 50:  # Low liquidity
            size *= 0.5
        
        # Market breadth adjustment
        breadth_score = polygon_features.get('market_breadth_score', 0.5)
        if self.current_regime in ['BULL_QUIET', 'BULL_VOLATILE']:
            if breadth_score < 0.3:  # Poor breadth in bull market
                size *= 0.6
        
        # Fundamental quality adjustment
        if self.current_regime in ['BEAR_QUIET', 'BEAR_VOLATILE', 'CRISIS']:
            # In bear markets, size up quality
            debt_ratio = polygon_features.get('debt_to_equity', 1)
            if debt_ratio < 0.3:
                size *= 1.3
            elif debt_ratio > 1:
                size *= 0.5
        
        # Ensure within limits
        size = min(size, base_size)
        size = max(0, size)
        
        return size
    
    # ... (rest of the methods remain largely the same but use enhanced features)
    
    def _prepare_market_data(self, historical_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Prepare market-wide data for regime detection"""
        # Get SPY as market proxy
        if 'SPY' in historical_data:
            spy_data = historical_data['SPY']
            
            # Handle multi-level columns from yfinance
            if isinstance(spy_data.columns, pd.MultiIndex):
                # Extract Close column
                close_col = None
                for col in spy_data.columns:
                    if isinstance(col, tuple) and 'Close' in col:
                        close_col = col
                        break
                
                if close_col:
                    spy_close = spy_data[close_col].copy()
                else:
                    spy_close = spy_data.iloc[:, 0].copy()  # Fallback to first column
            else:
                spy_close = spy_data['Close'].copy() if 'Close' in spy_data.columns else spy_data.iloc[:, 0].copy()
            
            spy_df = pd.DataFrame({'SPY': spy_close}, index=spy_close.index)
        else:
            # Use first available ticker as proxy
            first_ticker = list(historical_data.keys())[0]
            ticker_data = historical_data[first_ticker]
            
            # Handle multi-level columns
            if isinstance(ticker_data.columns, pd.MultiIndex):
                close_col = None
                for col in ticker_data.columns:
                    if isinstance(col, tuple) and 'Close' in col:
                        close_col = col
                        break
                
                if close_col:
                    ticker_close = ticker_data[close_col].copy()
                else:
                    ticker_close = ticker_data.iloc[:, 0].copy()
            else:
                ticker_close = ticker_data['Close'].copy() if 'Close' in ticker_data.columns else ticker_data.iloc[:, 0].copy()
            
            spy_df = pd.DataFrame({'SPY': ticker_close}, index=ticker_close.index)
        
        # Add VIX data (would come from API in real implementation)
        # For now, calculate pseudo-VIX from SPY volatility
        returns = spy_df['SPY'].pct_change()
        spy_df['VIX'] = returns.rolling(20).std() * np.sqrt(252) * 100
        spy_df['VIX'] = spy_df['VIX'].fillna(20)
        
        return spy_df
    
    def _handle_regime_change(self, new_regime: str, old_regime: str, current_date: datetime):
        """Handle transition between regimes"""
        if old_regime is None:
            print(f"\n🔍 Initial regime detected: {new_regime}")
        else:
            print(f"\n🔄 Regime change detected: {old_regime} → {new_regime}")
        
        self.last_regime_change = current_date
        
        # Adjust risk parameters immediately
        # Close positions that don't fit new regime
        positions_to_close = []
        
        for position_id, position in self.positions.items():
            # Check if position still valid for new regime
            if not self._is_position_valid_for_regime(position, new_regime):
                positions_to_close.append(position_id)
        
        # Close invalid positions
        for position_id in positions_to_close:
            self._close_position(position_id, current_date, reason='regime_change')
    
    def _prepare_for_regime_change(self, regime_predictions: Dict[str, float], 
                                  current_date: datetime):
        """Prepare portfolio for likely regime change"""
        # Find most likely future regime
        likely_regime = max(regime_predictions.items(), key=lambda x: x[1])[0]
        
        if likely_regime != self.current_regime:
            print(f"⚠️ Preparing for potential regime change to {likely_regime}")
            
            # Reduce position sizes
            for position_id, position in self.positions.items():
                if position['size'] > self.risk_params[likely_regime]['max_position_size']:
                    # Partial close to reduce risk
                    self._reduce_position(position_id, 0.5, current_date)
    
    def _execute_trades(self, signals: Dict, current_date: datetime, 
                       enhanced_tickers: List[Dict]) -> Dict:
        """Execute trades based on signals"""
        trades_executed = 0
        trade_details = []
        
        risk_params = self.risk_params[self.current_regime]
        
        # Calculate available capital
        portfolio_value = self._calculate_portfolio_value(current_date, {})
        used_capital = sum(pos['cost_basis'] for pos in self.positions.values())
        available_capital = portfolio_value * risk_params['max_portfolio_risk'] - used_capital
        
        for ticker, signal in signals.items():
            if available_capital <= 0:
                break
            
            # Find ticker data
            ticker_info = next((t for t in enhanced_tickers if t['ticker'] == ticker), None)
            if not ticker_info:
                continue
            
            # Get current price (handle multi-level columns)
            ticker_data = ticker_info['data']
            if isinstance(ticker_data.columns, pd.MultiIndex):
                close_col = None
                for col in ticker_data.columns:
                    if isinstance(col, tuple) and 'Close' in col:
                        close_col = col
                        break
                current_price = ticker_data[close_col].iloc[-1] if close_col else ticker_data.iloc[:, 0].iloc[-1]
            else:
                current_price = ticker_data['Close'].iloc[-1] if 'Close' in ticker_data.columns else ticker_data.iloc[:, 0].iloc[-1]
            
            # Calculate position size
            position_size = self._calculate_position_size(
                signal, 
                current_price, 
                available_capital,
                ticker_info.get('features', {})
            )
            
            if position_size > 0:
                # Execute trade
                position_id = f"{ticker}_{current_date.strftime('%Y%m%d')}_{len(self.positions)}"
                
                self.positions[position_id] = {
                    'ticker': ticker,
                    'entry_date': current_date,
                    'entry_price': current_price,
                    'shares': int(position_size / current_price),
                    'cost_basis': position_size,
                    'signal': signal,
                    'regime': self.current_regime,
                    'stop_loss': current_price * (1 - risk_params['stop_loss']),
                    'take_profit': current_price * (1 + risk_params['take_profit']),
                    'size': position_size / portfolio_value,
                    'polygon_features': ticker_info.get('features', {})
                }
                
                self.current_capital -= position_size
                available_capital -= position_size
                trades_executed += 1
                
                trade_details.append({
                    'ticker': ticker,
                    'action': 'BUY',
                    'shares': self.positions[position_id]['shares'],
                    'price': current_price,
                    'value': position_size,
                    'signal_strength': signal['strength'],
                    'regime_fit': ticker_info.get('regime_fit', 0)
                })
                
                # Record trade
                self.trade_history.append({
                    'date': current_date,
                    'ticker': ticker,
                    'action': 'BUY',
                    'shares': self.positions[position_id]['shares'],
                    'price': current_price,
                    'regime': self.current_regime,
                    'signal': signal,
                    'iv_level': ticker_info.get('features', {}).get('iv_level', None),
                    'intraday_vol': ticker_info.get('features', {}).get('intraday_volatility', None)
                })
        
        return {
            'trades_executed': trades_executed,
            'trade_details': trade_details
        }
    
    def _manage_positions(self, current_date: datetime, current_data: Dict[str, pd.DataFrame], 
                         regime: str):
        """Manage existing positions with enhanced exit logic"""
        positions_to_close = []
        
        for position_id, position in self.positions.items():
            ticker = position['ticker']
            
            if ticker not in current_data:
                continue
            
            # Get current price (handle multi-level columns)
            ticker_data = current_data[ticker]
            if isinstance(ticker_data.columns, pd.MultiIndex):
                close_col = None
                for col in ticker_data.columns:
                    if isinstance(col, tuple) and 'Close' in col:
                        close_col = col
                        break
                current_price = ticker_data[close_col].iloc[-1] if close_col else ticker_data.iloc[:, 0].iloc[-1]
            else:
                current_price = ticker_data['Close'].iloc[-1] if 'Close' in ticker_data.columns else ticker_data.iloc[:, 0].iloc[-1]
            
            # Calculate P&L
            pnl_pct = (current_price / position['entry_price'] - 1)
            
            # Get current features if available
            current_features = {}
            try:
                base_features = self._calculate_base_features(ticker_data)
                current_features = self.polygon_enhancer.enhance_strategy_features(
                    ticker, current_date, base_features
                )
            except:
                pass
            
            # Check exit conditions
            should_close = False
            reason = ''
            
            # Stop loss
            if current_price <= position['stop_loss']:
                should_close = True
                reason = 'stop_loss'
            
            # Take profit
            elif current_price >= position['take_profit']:
                should_close = True
                reason = 'take_profit'
            
            # Time-based exit
            elif (current_date - position['entry_date']).days >= position['signal']['holding_period']:
                should_close = True
                reason = 'time_exit'
            
            # Regime-based exit
            elif position['regime'] != regime:
                # Check if position still valid
                if not self._is_position_valid_for_regime(position, regime):
                    should_close = True
                    reason = 'regime_invalid'
            
            # Feature-based exits
            elif current_features:
                # IV spike exit (for options-sensitive positions)
                if position.get('polygon_features', {}).get('iv_level', 0.25) < 0.3:
                    if current_features.get('iv_level', 0.25) > 0.5:
                        should_close = True
                        reason = 'iv_spike'
                
                # Momentum breakdown
                if position['signal']['direction'] == 'BUY':
                    if current_features.get('intraday_momentum', 0) < -0.02:
                        # Negative intraday momentum developing
                        should_close = True
                        reason = 'momentum_breakdown'
                
                # Volume exhaustion
                if current_features.get('volume_concentration', 0.6) > 0.9:
                    # Extreme volume concentration, possible exhaustion
                    should_close = True
                    reason = 'volume_exhaustion'
            
            if should_close:
                positions_to_close.append((position_id, current_price, reason))
        
        # Close positions
        for position_id, exit_price, reason in positions_to_close:
            self._close_position(position_id, current_date, exit_price, reason)
    
    def _close_position(self, position_id: str, current_date: datetime, 
                       exit_price: float = None, reason: str = ''):
        """Close a position"""
        if position_id not in self.positions:
            return
            
        position = self.positions[position_id]
        
        if exit_price is None:
            # Use entry price as fallback
            exit_price = position['entry_price']
        
        # Calculate P&L
        pnl = (exit_price - position['entry_price']) * position['shares']
        pnl_pct = (exit_price / position['entry_price'] - 1)
        
        # Update capital
        self.current_capital += exit_price * position['shares']
        
        # Record trade
        self.trade_history.append({
            'date': current_date,
            'ticker': position['ticker'],
            'action': 'SELL',
            'shares': position['shares'],
            'price': exit_price,
            'pnl': pnl,
            'pnl_pct': pnl_pct,
            'regime': self.current_regime,
            'exit_reason': reason,
            'holding_days': (current_date - position['entry_date']).days
        })
        
        # Update regime performance
        regime = position['regime']
        self.regime_performance[regime]['trades'] += 1
        if pnl > 0:
            self.regime_performance[regime]['wins'] += 1
        self.regime_performance[regime]['total_pnl'] += pnl
        
        # Remove position
        del self.positions[position_id]
    
    def _reduce_position(self, position_id: str, reduction_pct: float, current_date: datetime):
        """Reduce position size"""
        if position_id not in self.positions:
            return
            
        position = self.positions[position_id]
        
        shares_to_sell = int(position['shares'] * reduction_pct)
        if shares_to_sell > 0:
            # Update position
            position['shares'] -= shares_to_sell
            position['cost_basis'] *= (1 - reduction_pct)
            position['size'] *= (1 - reduction_pct)
            
            # Record partial close
            # Implementation details...
    
    def _is_position_valid_for_regime(self, position: Dict, regime: str) -> bool:
        """Check if position is still valid for new regime"""
        # Crisis regime - only keep defensive positions
        if regime == 'CRISIS':
            # Check fundamentals
            if position.get('polygon_features', {}).get('debt_to_equity', 1) > 0.5:
                return False
            return position['signal'].get('risk_level') in ['ultra_conservative', 'maximum_defense']
        
        # Recovery regime - keep all positions
        elif regime == 'RECOVERY':
            return True
        
        # Bear regimes - reduce risk
        elif 'BEAR' in regime:
            # Check if position is defensive enough
            if position.get('polygon_features', {}).get('iv_level', 0.25) > 0.4:
                return False  # Too volatile for bear market
            return position['size'] <= self.risk_params[regime]['max_position_size']
        
        # Default - keep if within risk parameters
        return position['size'] <= self.risk_params[regime]['max_position_size'] * 1.5
    
    def _calculate_portfolio_value(self, current_date: datetime, 
                                 current_data: Dict[str, pd.DataFrame]) -> float:
        """Calculate total portfolio value"""
        total_value = self.current_capital
        
        for position in self.positions.values():
            ticker = position['ticker']
            if ticker in current_data:
                # Get current price (handle multi-level columns)
                ticker_data = current_data[ticker]
                if isinstance(ticker_data.columns, pd.MultiIndex):
                    close_col = None
                    for col in ticker_data.columns:
                        if isinstance(col, tuple) and 'Close' in col:
                            close_col = col
                            break
                    current_price = ticker_data[close_col].iloc[-1] if close_col else ticker_data.iloc[:, 0].iloc[-1]
                else:
                    current_price = ticker_data['Close'].iloc[-1] if 'Close' in ticker_data.columns else ticker_data.iloc[:, 0].iloc[-1]
                
                total_value += current_price * position['shares']
            else:
                # Use entry price as fallback
                total_value += position['entry_price'] * position['shares']
        
        return total_value
    
    def train_all_regime_models(self, historical_data: Dict[str, pd.DataFrame]):
        """
        Train models for all market regimes
        
        Args:
            historical_data: Dictionary of ticker -> historical price data
        """
        print("🚀 Training regime-specific models...")
        print(f"  DEBUG: Historical data contains {len(historical_data)} tickers")
        
        # Debug sample ticker
        if historical_data:
            sample_ticker = list(historical_data.keys())[0]
            sample_data = historical_data[sample_ticker]
            print(f"  DEBUG: Sample ticker {sample_ticker} shape: {sample_data.shape}")
            print(f"  DEBUG: Sample ticker columns: {sample_data.columns.tolist()}")
            print(f"  DEBUG: Sample ticker index type: {type(sample_data.index)}")
        
        # First, identify historical regimes
        market_data = self._prepare_market_data(historical_data)
        print(f"  DEBUG: Market data prepared, shape: {market_data.shape}")
        
        # Train regime detector
        print("\n  DEBUG: Training regime detector...")
        self.regime_detector.train_regime_prediction_models(market_data)
        
        # Split data by regime
        print("\n  DEBUG: Splitting data by regime...")
        regime_data = self._split_data_by_regime(historical_data, market_data)
        
        # Train models for each regime
        for regime, data in regime_data.items():
            if data:
                print(f"\n📊 Training models for {regime} regime ({len(data)} tickers)...")
                self.model_trainer.train_regime_models(regime, data)
            else:
                print(f"\n⚠️ No data for {regime} regime, skipping...")
        
        print("\n✅ All regime models trained successfully!")
    
    def _split_data_by_regime(self, historical_data: Dict[str, pd.DataFrame], 
                            market_data: pd.DataFrame) -> Dict[str, Dict[str, pd.DataFrame]]:
        """Split historical data by detected regimes"""
        print("\n  DEBUG: Starting regime data splitting...")
        regime_data = defaultdict(dict)
        
        # Detect regime for each period
        dates_to_process = market_data.index[252:]  # Start after 1 year
        print(f"  DEBUG: Processing {len(dates_to_process)} dates for regime detection")
        
        regime_counts = defaultdict(int)
        
        for i, date in enumerate(dates_to_process):
            if i % 100 == 0:
                print(f"  DEBUG: Processing date {i}/{len(dates_to_process)}")
                
            regime, _ = self.regime_detector.detect_current_regime(market_data, date)
            regime_counts[regime] += 1
            
            # Store 60 days of data for each regime
            start_date = date - timedelta(days=60)
            
            for ticker, data in historical_data.items():
                # Ensure data has DatetimeIndex
                if not isinstance(data.index, pd.DatetimeIndex):
                    print(f"  WARNING: {ticker} doesn't have DatetimeIndex, skipping")
                    continue
                
                ticker_slice = data[(data.index >= start_date) & (data.index <= date)]
                if len(ticker_slice) >= 30:  # Minimum data requirement
                    if ticker not in regime_data[regime]:
                        regime_data[regime][ticker] = []
                    regime_data[regime][ticker].append(ticker_slice)
        
        print(f"\n  DEBUG: Regime detection complete. Counts: {dict(regime_counts)}")
        
        # Concatenate data for each ticker in each regime
        final_regime_data = {}
        for regime, ticker_data in regime_data.items():
            print(f"\n  DEBUG: Processing {regime} regime with {len(ticker_data)} tickers")
            final_regime_data[regime] = {}
            
            for ticker, data_list in ticker_data.items():
                if data_list:
                    # Concatenate and remove duplicates
                    concatenated = pd.concat(data_list)
                    # Remove duplicate indices
                    concatenated = concatenated[~concatenated.index.duplicated(keep='first')]
                    final_regime_data[regime][ticker] = concatenated.sort_index()
                    
                    if ticker == 'AAPL':  # Debug one ticker
                        print(f"    DEBUG: {ticker} in {regime} - {len(data_list)} slices, final shape: {concatenated.shape}")
        
        # Print summary
        print("\n  DEBUG: Final regime data summary:")
        for regime, data in final_regime_data.items():
            print(f"    {regime}: {len(data)} tickers")
            if data:
                sample_ticker = list(data.keys())[0]
                print(f"      Sample ({sample_ticker}): shape {data[sample_ticker].shape}")
        
        return final_regime_data
    
    def generate_performance_report(self) -> Dict:
        """Generate comprehensive performance report"""
        if not self.portfolio_values:
            return {}
        
        # Overall metrics
        initial_value = self.initial_capital
        final_value = self.portfolio_values[-1]['value']
        total_return = (final_value / initial_value - 1)
        
        # Calculate daily returns
        returns = []
        for i in range(1, len(self.portfolio_values)):
            daily_return = (self.portfolio_values[i]['value'] / 
                          self.portfolio_values[i-1]['value'] - 1)
            returns.append(daily_return)
        
        returns = np.array(returns)
        
        # Risk metrics
        volatility = np.std(returns) * np.sqrt(252) if len(returns) > 0 else 0
        sharpe_ratio = (np.mean(returns) * 252) / volatility if volatility > 0 else 0
        
        # Maximum drawdown
        values = [pv['value'] for pv in self.portfolio_values]
        peak = values[0]
        max_drawdown = 0
        
        for value in values:
            if value > peak:
                peak = value
            drawdown = (value - peak) / peak
            if drawdown < max_drawdown:
                max_drawdown = drawdown
        
        # Regime analysis
        regime_analysis = {}
        for regime, performance in self.regime_performance.items():
            if performance['trades'] > 0:
                regime_analysis[regime] = {
                    'trades': performance['trades'],
                    'win_rate': performance['wins'] / performance['trades'],
                    'total_pnl': performance['total_pnl'],
                    'avg_pnl': performance['total_pnl'] / performance['trades']
                }
        
        # Trade analysis
        total_trades = len([t for t in self.trade_history if t['action'] == 'BUY'])
        winning_trades = len([t for t in self.trade_history 
                            if t['action'] == 'SELL' and t.get('pnl', 0) > 0])
        
        # Polygon feature analysis
        avg_iv_on_entry = np.mean([t.get('iv_level', 0.25) for t in self.trade_history 
                                  if t['action'] == 'BUY' and 'iv_level' in t])
        avg_intraday_vol = np.mean([t.get('intraday_vol', 0.02) for t in self.trade_history 
                                   if t['action'] == 'BUY' and 'intraday_vol' in t])
        
        return {
            'total_return': total_return,
            'annualized_return': (final_value / initial_value) ** (252 / len(self.portfolio_values)) - 1 if len(self.portfolio_values) > 0 else 0,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'total_trades': total_trades,
            'win_rate': winning_trades / total_trades if total_trades > 0 else 0,
            'regime_performance': regime_analysis,
            'current_regime': self.current_regime,
            'regime_confidence': self.regime_confidence,
            'avg_iv_on_entry': avg_iv_on_entry,
            'avg_intraday_vol': avg_intraday_vol
        }