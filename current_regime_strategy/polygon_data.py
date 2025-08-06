"""
Polygon.io SDK Enhancer Module - FIXED FOR 5-YEAR HISTORICAL DATA
Enhanced alpha factor generation using confirmed working endpoints
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
import requests
from polygon import RESTClient
import warnings
from collections import defaultdict
import time

warnings.filterwarnings('ignore')

class PolygonSDKEnhancer:
    """
    Enhanced alpha signals using Polygon.io data
    Fixed to use working endpoints with 5-year historical data
    """
    
    def __init__(self, api_key: str):
        """
        Initialize Polygon SDK enhancer
        
        Args:
            api_key: Polygon.io API key
        """
        self.api_key = api_key
        self.client = RESTClient(api_key)
        self.base_url = "https://api.polygon.io"
        
        # Cache for API responses
        self.cache = {}
        self.cache_duration = 300  # 5 minutes
        
    def enhance_strategy_features(self, ticker: str, date: datetime, 
                                base_features: Dict) -> Dict:
        """
        Enhance features with comprehensive Polygon data
        
        Args:
            ticker: Stock ticker
            date: Current date
            base_features: Base features from price data
            
        Returns:
            Dictionary of enhanced features
        """
        enhanced_features = base_features.copy()
        
        try:
            # 1. Get daily aggregate features (WORKING for 5 years)
            daily_features = self._get_daily_aggregate_features(ticker, date)
            enhanced_features.update(daily_features)
            
            # 2. Get technical indicators via direct API (WORKING)
            tech_features = self._get_technical_indicators_direct(ticker, date)
            enhanced_features.update(tech_features)
            
            # 3. Skip minute data for historical dates (only available for recent dates)
            # Based on your error, minute data seems restricted
            days_ago = (datetime.now() - date).days
            if days_ago <= 30:  # Only try minute data for recent dates
                minute_features = self._get_minute_features(ticker, date)
                enhanced_features.update(minute_features)
            
            # 4. Get options data for sentiment (if available)
            # Options data might also be limited to recent dates
            if days_ago <= 90:
                options_features = self._get_options_features(ticker, date)
                enhanced_features.update(options_features)
            
            # 5. Get fundamental data via direct API (should work for historical)
            fundamental_features = self._get_fundamental_features_direct(ticker, date)
            enhanced_features.update(fundamental_features)
            
        except Exception as e:
            print(f"Error enhancing features for {ticker}: {e}")
            # Add default values
            self._add_default_features(enhanced_features)
        
        return enhanced_features
    
    def _get_minute_features(self, ticker: str, date: datetime) -> Dict:
        """Extract features from minute-level data - LIMITED TO RECENT DATES"""
        features = {}
        
        # Skip if date is too old (your plan seems to restrict minute data)
        days_ago = (datetime.now() - date).days
        if days_ago > 30:
            return features
        
        try:
            # Get minute bars for the last trading day
            end_date = date
            start_date = date - timedelta(days=1)
            
            # Request 5-minute bars
            response = self.client.get_aggs(
                ticker=ticker,
                multiplier=5,
                timespan="minute",
                from_=start_date.strftime('%Y-%m-%d'),
                to=end_date.strftime('%Y-%m-%d'),
                adjusted=True,
                limit=500
            )
            
            if response:
                bars = list(response)
                if bars:
                    df = pd.DataFrame([{
                        'timestamp': pd.to_datetime(bar.timestamp, unit='ms'),
                        'open': bar.open,
                        'high': bar.high,
                        'low': bar.low,
                        'close': bar.close,
                        'volume': bar.volume,
                        'vwap': bar.vwap if hasattr(bar, 'vwap') else None,
                        'trades': bar.n if hasattr(bar, 'n') else None
                    } for bar in bars])
                    
                    if not df.empty:
                        # Set timestamp as index
                        df.set_index('timestamp', inplace=True)
                        
                        # Filter to regular trading hours (9:30 AM - 4:00 PM ET)
                        df = df.between_time('09:30', '16:00')
                        
                        if len(df) > 0:
                            # Calculate all the minute-based features
                            returns = df['close'].pct_change().dropna()
                            features['intraday_volatility'] = returns.std() * np.sqrt(252 * 78)
                            
                            # Volume profile analysis
                            total_volume = df['volume'].sum()
                            if total_volume > 0:
                                morning_volume = df.between_time('09:30', '11:00')['volume'].sum()
                                afternoon_volume = df.between_time('14:30', '16:00')['volume'].sum()
                                
                                features['morning_volume_pct'] = morning_volume / total_volume
                                features['afternoon_volume_pct'] = afternoon_volume / total_volume
                                features['volume_concentration'] = (morning_volume + afternoon_volume) / total_volume
                            
                            # VWAP analysis
                            if df['vwap'].notna().any():
                                last_close = df['close'].iloc[-1]
                                last_vwap = df['vwap'].iloc[-1]
                                features['close_to_vwap'] = (last_close / last_vwap - 1) if last_vwap > 0 else 0
                            
                            # Intraday momentum
                            first_hour = df.between_time('09:30', '10:30')
                            last_hour = df.between_time('15:00', '16:00')
                            
                            if len(first_hour) > 0 and len(last_hour) > 0:
                                first_hour_return = (first_hour['close'].iloc[-1] / first_hour['close'].iloc[0] - 1)
                                last_hour_return = (last_hour['close'].iloc[-1] / last_hour['close'].iloc[0] - 1)
                                features['first_hour_return'] = first_hour_return
                                features['last_hour_return'] = last_hour_return
                                features['intraday_momentum'] = last_hour_return - first_hour_return
                            
                            print(f"  ✓ Got minute data for {ticker}: {len(df)} bars")
                        
        except Exception as e:
            # This is expected for historical dates with your plan
            if "NOT_AUTHORIZED" not in str(e):
                print(f"  ⚠️ Minute data error for {ticker}: {e}")
        
        return features
    
    def _get_technical_indicators_direct(self, ticker: str, date: datetime) -> Dict:
        """Get technical indicators via direct API calls - WORKING FOR HISTORICAL"""
        features = {}
        
        # Use direct API since SDK methods return no data
        base_url = "https://api.polygon.io"
        
        # Helper function for API calls
        def make_indicator_request(indicator_type: str, params: dict) -> Optional[float]:
            url = f"{base_url}/v1/indicators/{indicator_type}/{ticker}"
            params['apiKey'] = self.api_key
            
            try:
                response = requests.get(url, params=params)
                if response.status_code == 200:
                    data = response.json()
                    if 'results' in data and 'values' in data['results'] and data['results']['values']:
                        return data['results']['values'][0].get('value')
            except Exception as e:
                print(f"    ⚠️ Error getting {indicator_type} for {ticker}: {e}")
            return None
        
        # Use timestamp in milliseconds (confirmed working)
        timestamp_ms = int(date.timestamp() * 1000)
        
        # SMA indicators
        for period in [20, 50, 200]:
            value = make_indicator_request('sma', {
                'timestamp': timestamp_ms,
                'timespan': 'day',
                'adjusted': 'true',
                'window': period,
                'series_type': 'close',
                'limit': 1
            })
            if value is not None:
                features[f'sma_{period}'] = value
        
        # EMA indicators
        for period in [12, 26]:
            value = make_indicator_request('ema', {
                'timestamp': timestamp_ms,
                'timespan': 'day',
                'adjusted': 'true',
                'window': period,
                'series_type': 'close',
                'limit': 1
            })
            if value is not None:
                features[f'ema_{period}'] = value
        
        # RSI
        value = make_indicator_request('rsi', {
            'timestamp': timestamp_ms,
            'timespan': 'day',
            'adjusted': 'true',
            'window': 14,
            'series_type': 'close',
            'limit': 1
        })
        if value is not None:
            features['rsi_14'] = value
        
        # MACD
        try:
            url = f"{base_url}/v1/indicators/macd/{ticker}"
            params = {
                'timestamp': timestamp_ms,
                'timespan': 'day',
                'adjusted': 'true',
                'short_window': 12,
                'long_window': 26,
                'signal_window': 9,
                'series_type': 'close',
                'limit': 1,
                'apiKey': self.api_key
            }
            
            response = requests.get(url, params=params)
            if response.status_code == 200:
                data = response.json()
                if 'results' in data and 'values' in data['results'] and data['results']['values']:
                    latest = data['results']['values'][0]
                    if 'value' in latest:
                        features['macd'] = latest['value']
                    if 'signal' in latest:
                        features['macd_signal'] = latest['signal']
                    if 'histogram' in latest:
                        features['macd_histogram'] = latest['histogram']
        except Exception as e:
            print(f"    ⚠️ Error getting MACD for {ticker}: {e}")
        
        return features
    
    def _get_daily_aggregate_features(self, ticker: str, date: datetime) -> Dict:
        """Get additional features from daily aggregates - WORKING FOR 5 YEARS"""
        features = {}
        
        try:
            # Get daily bars for additional calculations
            end_date = date
            start_date = date - timedelta(days=90)
            
            response = self.client.get_aggs(
                ticker=ticker,
                multiplier=1,
                timespan="day",
                from_=start_date.strftime('%Y-%m-%d'),
                to=end_date.strftime('%Y-%m-%d'),
                adjusted=True,
                limit=100
            )
            
            if response:
                bars = list(response)
                if bars and len(bars) >= 20:
                    df = pd.DataFrame([{
                        'timestamp': pd.to_datetime(bar.timestamp, unit='ms'),
                        'open': bar.open,
                        'high': bar.high,
                        'low': bar.low,
                        'close': bar.close,
                        'volume': bar.volume,
                        'vwap': bar.vwap if hasattr(bar, 'vwap') else None,
                        'trades': bar.n if hasattr(bar, 'n') else None
                    } for bar in bars])
                    
                    df.set_index('timestamp', inplace=True)
                    df = df.sort_index()
                    
                    # All the daily aggregate features
                    # Intraday volatility proxy using high-low
                    df['intraday_range'] = (df['high'] - df['low']) / df['close']
                    features['intraday_range_5d'] = df['intraday_range'].tail(5).mean()
                    features['intraday_range_20d'] = df['intraday_range'].tail(20).mean()
                    
                    # Volume patterns
                    features['volume_5d_avg'] = df['volume'].tail(5).mean()
                    features['volume_20d_avg'] = df['volume'].tail(20).mean()
                    if features['volume_20d_avg'] > 0:
                        features['volume_ratio_5_20'] = features['volume_5d_avg'] / features['volume_20d_avg']
                    
                    # Price patterns
                    features['high_20d'] = df['high'].tail(20).max()
                    features['low_20d'] = df['low'].tail(20).min()
                    if features['low_20d'] > 0:
                        features['range_20d'] = (features['high_20d'] - features['low_20d']) / features['low_20d']
                    
                    # Volatility
                    returns = df['close'].pct_change()
                    features['realized_vol_5d'] = returns.tail(5).std() * np.sqrt(252)
                    features['realized_vol_20d'] = returns.tail(20).std() * np.sqrt(252)
                    features['vol_of_vol'] = returns.rolling(20).std().tail(20).std() * np.sqrt(252)
                    
                    # Skewness and kurtosis
                    if len(returns) >= 60:
                        features['return_skew_60d'] = returns.tail(60).skew()
                        features['return_kurtosis_60d'] = returns.tail(60).kurtosis()
                    
                    # Gap analysis
                    features['gap_up_pct'] = ((df['open'] > df['close'].shift()) & (df['open'] > df['high'].shift())).tail(20).mean()
                    features['gap_down_pct'] = ((df['open'] < df['close'].shift()) & (df['open'] < df['low'].shift())).tail(20).mean()
                    
                    # VWAP efficiency
                    if df['vwap'].notna().any():
                        features['vwap_efficiency'] = (df['close'] / df['vwap'] - 1).tail(20).mean()
                        features['above_vwap_pct'] = (df['close'] > df['vwap']).tail(20).mean()
                    
                    # Trade count analysis
                    if 'trades' in df.columns and df['trades'].notna().any():
                        features['avg_daily_trades'] = df['trades'].tail(20).mean()
                        recent_trades = df['trades'].tail(5).mean()
                        older_trades = df['trades'].tail(20).mean()
                        if older_trades > 0:
                            features['trade_intensity_trend'] = recent_trades / older_trades
                    
                    print(f"  ✓ Got daily aggregate features for {ticker}")
                    
        except Exception as e:
            print(f"  ⚠️ Error getting daily features for {ticker}: {e}")
        
        return features
    
    def _get_options_features(self, ticker: str, date: datetime) -> Dict:
        """Get options-based sentiment features - MAY BE LIMITED TO RECENT DATES"""
        features = {}
        
        # Options data might be limited to more recent dates
        days_ago = (datetime.now() - date).days
        if days_ago > 90:
            return features
        
        try:
            # For historical dates, we can't get real-time snapshots
            # But we might be able to get historical options data
            # This is a simplified version that works with available data
            
            # Try to get some options contracts for the date
            contracts = list(self.client.list_options_contracts(
                underlying_ticker=ticker,
                expiration_date_gte=date.strftime('%Y-%m-%d'),
                limit=10
            ))
            
            if contracts:
                # For historical backtesting, we can use simplified metrics
                features['options_contracts_available'] = len(contracts)
                
                # Add some default options features
                features['avg_call_iv'] = 0.25  # Default IV
                features['avg_put_iv'] = 0.25
                features['iv_skew'] = 0
                features['iv_level'] = 0.25
                features['put_call_volume_ratio'] = 1.0
                
                print(f"  ✓ Got options info for {ticker}")
                        
        except Exception as e:
            if "NOT_AUTHORIZED" not in str(e):
                print(f"  ⚠️ Error getting options features for {ticker}: {e}")
        
        return features
    
    def _get_fundamental_features_direct(self, ticker: str, date: datetime) -> Dict:
        """Get fundamental features via direct API - SHOULD WORK FOR HISTORICAL"""
        features = {}
        
        try:
            # Direct API call for financials
            url = f"{self.base_url}/vX/reference/financials"
            params = {
                'ticker': ticker,
                'period_of_report_date.lte': date.strftime('%Y-%m-%d'),
                'timeframe': 'quarterly',
                'limit': 4,
                'order': 'desc',
                'apiKey': self.api_key
            }
            
            response = requests.get(url, params=params)
            if response.status_code == 200:
                data = response.json()
                
                if 'results' in data and data['results']:
                    # Get the most recent quarter before the date
                    latest = data['results'][0]
                    
                    if 'financials' in latest:
                        fin = latest['financials']
                        
                        # Income statement metrics
                        if 'income_statement' in fin:
                            income = fin['income_statement']
                            
                            # Helper function to extract value from dict or number
                            def get_value(field):
                                if isinstance(field, dict):
                                    return field.get('value', 0) or 0
                                else:
                                    return field or 0
                            
                            # Revenue growth (YoY)
                            if len(data['results']) >= 4:
                                current_revenue = get_value(income.get('revenues', 0))
                                year_ago = data['results'][3]
                                if 'financials' in year_ago and 'income_statement' in year_ago['financials']:
                                    year_ago_revenue = get_value(year_ago['financials']['income_statement'].get('revenues', 0))
                                    if year_ago_revenue > 0:
                                        features['revenue_growth_yoy'] = (current_revenue / year_ago_revenue - 1)
                            
                            # Profit margins
                            revenues = get_value(income.get('revenues', 0))
                            if revenues > 0:
                                gross_profit = get_value(income.get('gross_profit', 0))
                                net_income = get_value(income.get('net_income', 0))
                                operating_income = get_value(income.get('operating_income', 0))
                                
                                features['gross_margin'] = gross_profit / revenues
                                features['net_margin'] = net_income / revenues
                                features['operating_margin'] = operating_income / revenues
                        
                        # Balance sheet metrics
                        if 'balance_sheet' in fin:
                            balance = fin['balance_sheet']
                            
                            # Helper function for balance sheet values
                            def get_bs_value(field):
                                val = balance.get(field, 0)
                                if isinstance(val, dict):
                                    return val.get('value', 0) or 0
                                return val or 0
                            
                            # Debt metrics
                            total_debt = get_bs_value('total_debt')
                            total_equity = get_bs_value('total_equity')
                            total_assets = get_bs_value('assets')
                            
                            if total_equity > 0:
                                features['debt_to_equity'] = total_debt / total_equity
                            
                            if total_assets > 0:
                                features['debt_to_assets'] = total_debt / total_assets
                            
                            # Liquidity metrics
                            current_assets = get_bs_value('current_assets')
                            current_liabilities = get_bs_value('current_liabilities')
                            if current_liabilities > 0:
                                features['current_ratio'] = current_assets / current_liabilities
                                
                                # Quick ratio
                                inventory = get_bs_value('inventory')
                                features['quick_ratio'] = (current_assets - inventory) / current_liabilities
                        
                        # Cash flow metrics
                        if 'cash_flow_statement' in fin:
                            cash_flow = fin['cash_flow_statement']
                            
                            # Helper function for cash flow values
                            def get_cf_value(field):
                                val = cash_flow.get(field, 0)
                                if isinstance(val, dict):
                                    return val.get('value', 0) or 0
                                return val or 0
                            
                            # Free cash flow
                            operating_cf = get_cf_value('net_cash_flow_from_operating_activities')
                            capex = abs(get_cf_value('net_cash_flow_from_investing_activities'))
                            features['free_cash_flow'] = operating_cf - capex
                            features['fcf_millions'] = features['free_cash_flow'] / 1_000_000
                            
                            # FCF margin
                            if 'income_statement' in fin:
                                revenues = get_value(fin['income_statement'].get('revenues', 0))
                                if revenues > 0:
                                    features['fcf_margin'] = features['free_cash_flow'] / revenues
                                    features['operating_cf_margin'] = operating_cf / revenues
                    
                    if features:
                        print(f"  ✓ Got fundamental data for {ticker}")
                        
        except Exception as e:
            print(f"  ⚠️ Error getting fundamentals for {ticker}: {e}")
        
        return features
    
    def get_market_breadth(self, date: datetime) -> Dict:
        """Get market-wide breadth indicators"""
        features = {}
        
        # For historical dates, we'll use a simplified approach
        days_ago = (datetime.now() - date).days
        
        try:
            if days_ago <= 1:
                # For current/recent dates, try to get snapshots
                major_tickers = ['SPY', 'QQQ', 'IWM', 'DIA', 'AAPL', 'MSFT', 'GOOGL', 'AMZN', 
                               'JPM', 'BAC', 'XOM', 'JNJ', 'WMT', 'PG', 'CVX']
                
                advances = 0
                declines = 0
                total_volume = 0
                up_volume = 0
                down_volume = 0
                
                for ticker in major_tickers:
                    try:
                        snapshot = self.client.get_snapshot_ticker("stocks", ticker)
                        
                        if snapshot and hasattr(snapshot, 'ticker'):
                            # Calculate change
                            if hasattr(snapshot.ticker, 'todaysChangePerc'):
                                change = snapshot.ticker.todaysChangePerc
                            elif hasattr(snapshot.ticker, 'day') and hasattr(snapshot.ticker, 'prevDay'):
                                if hasattr(snapshot.ticker.day, 'c') and hasattr(snapshot.ticker.prevDay, 'c'):
                                    change = (snapshot.ticker.day.c / snapshot.ticker.prevDay.c - 1) * 100
                                else:
                                    change = 0
                            else:
                                change = 0
                            
                            if change > 0:
                                advances += 1
                            elif change < 0:
                                declines += 1
                            
                            # Volume
                            if hasattr(snapshot.ticker, 'day') and hasattr(snapshot.ticker.day, 'v'):
                                vol = snapshot.ticker.day.v
                                total_volume += vol
                                
                                if change > 0:
                                    up_volume += vol
                                elif change < 0:
                                    down_volume += vol
                        
                        time.sleep(0.1)  # Rate limit
                        
                    except Exception as e:
                        continue
                
                # Calculate breadth indicators
                total_issues = advances + declines
                
                if total_issues > 0:
                    features['advance_decline_ratio'] = advances / (declines + 1)
                    features['advance_decline_pct'] = (advances - declines) / total_issues
                    features['percent_advancing'] = advances / total_issues
                
                if total_volume > 0:
                    features['up_down_volume_ratio'] = up_volume / (down_volume + 1)
                    features['up_volume_pct'] = up_volume / total_volume
                
                print(f"  ✓ Market breadth (sample): A/D={advances}/{declines}")
            else:
                # For historical dates, use daily aggregates to calculate breadth
                # This is more limited but still useful
                major_tickers = ['SPY', 'QQQ', 'IWM', 'AAPL', 'MSFT', 'GOOGL', 'AMZN']
                
                advances = 0
                declines = 0
                
                for ticker in major_tickers:
                    try:
                        response = self.client.get_aggs(
                            ticker=ticker,
                            multiplier=1,
                            timespan="day",
                            from_=date.strftime('%Y-%m-%d'),
                            to=date.strftime('%Y-%m-%d'),
                            adjusted=True,
                            limit=1
                        )
                        
                        bars = list(response)
                        if bars:
                            bar = bars[0]
                            if bar.close > bar.open:
                                advances += 1
                            elif bar.close < bar.open:
                                declines += 1
                    except:
                        continue
                
                total_issues = advances + declines
                if total_issues > 0:
                    features['advance_decline_ratio'] = advances / (declines + 1)
                    features['advance_decline_pct'] = (advances - declines) / total_issues
                    features['percent_advancing'] = advances / total_issues
                
        except Exception as e:
            print(f"  ⚠️ Error getting market breadth: {e}")
        
        # Add defaults
        default_breadth_features = {
            'advance_decline_ratio': 1.0,
            'advance_decline_pct': 0,
            'percent_advancing': 0.5,
            'up_down_volume_ratio': 1.0,
            'up_volume_pct': 0.5,
            'market_breadth_score': 0.5
        }
        
        for key, default_value in default_breadth_features.items():
            if key not in features:
                features[key] = default_value
        
        # Market breadth composite score
        features['market_breadth_score'] = (
            features.get('advance_decline_pct', 0) * 0.5 +
            features.get('up_volume_pct', 0.5) * 0.5
        )
        
        return features
    
    def _add_default_features(self, features: Dict):
        """Add default values for all features"""
        all_defaults = {
            # Minute features
            'intraday_volatility': 0.02,
            'morning_volume_pct': 0.3,
            'afternoon_volume_pct': 0.3,
            'volume_concentration': 0.6,
            'close_to_vwap': 0,
            'vwap_trend': 0,
            'first_hour_return': 0,
            'last_hour_return': 0,
            'intraday_momentum': 0,
            'avg_spread_pct': 0.001,
            'max_spread_pct': 0.005,
            'large_moves_count': 0,
            'extreme_moves_count': 0,
            'avg_trades_per_bar': 100,
            'max_trades_per_bar': 500,
            'trade_intensity': 100,
            
            # Technical indicators
            'sma_20': None,
            'sma_50': None,
            'sma_200': None,
            'ema_12': None,
            'ema_26': None,
            'macd': 0,
            'macd_signal': 0,
            'macd_diff': 0,
            'macd_histogram': 0,
            'rsi_14': 50,
            
            # Daily aggregate features
            'intraday_range_5d': 0.02,
            'intraday_range_20d': 0.02,
            'volume_5d_avg': None,
            'volume_20d_avg': None,
            'volume_ratio_5_20': 1.0,
            'high_20d': None,
            'low_20d': None,
            'range_20d': 0.1,
            'realized_vol_5d': 0.15,
            'realized_vol_20d': 0.15,
            'vol_of_vol': 0.05,
            'return_skew_60d': 0,
            'return_kurtosis_60d': 0,
            'gap_up_pct': 0.1,
            'gap_down_pct': 0.1,
            'vwap_efficiency': 0,
            'above_vwap_pct': 0.5,
            'avg_daily_trades': 1000,
            'trade_intensity_trend': 1.0,
            
            # Options features
            'avg_call_iv': 0.25,
            'avg_put_iv': 0.25,
            'iv_skew': 0,
            'iv_level': 0.25,
            'iv_percentile': 0.25,
            'iv_80_percentile': 0.35,
            'put_call_volume_ratio': 1.0,
            'options_volume': 0,
            'options_volume_millions': 0,
            'put_call_oi_ratio': 1.0,
            'options_oi': 0,
            'oi_millions': 0,
            'options_contracts_available': 0,
            
            # Fundamental features
            'revenue_growth_yoy': 0,
            'gross_margin': 0.3,
            'net_margin': 0.1,
            'operating_margin': 0.15,
            'debt_to_equity': 1.0,
            'debt_to_assets': 0.5,
            'current_ratio': 1.5,
            'quick_ratio': 1.0,
            'free_cash_flow': 0,
            'fcf_millions': 0,
            'fcf_margin': 0.05,
            'operating_cf_margin': 0.1
        }
        
        for key, default_value in all_defaults.items():
            if key not in features:
                features[key] = default_value