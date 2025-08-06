"""
Market Regime Detection and Prediction Module
Uses multiple data sources to identify and predict market regimes
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import warnings
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from collections import deque
import requests
from tqdm import tqdm

warnings.filterwarnings('ignore')

class MarketRegimeDetector:
    """
    Advanced market regime detection and prediction system
    """
    
    def __init__(self, fred_api_key: str, fmp_api_key: str):
        """
        Initialize regime detector with API keys
        
        Args:
            fred_api_key: FRED API key for macro data
            fmp_api_key: FMP API key for news and market data
        """
        self.fred_api_key = fred_api_key
        self.fmp_api_key = fmp_api_key
        
        # Define market regimes
        self.regime_definitions = {
            'BULL_QUIET': {
                'description': 'Steady uptrend with low volatility',
                'vix_range': (10, 20),
                'market_return': (0.05, 0.25),
                'characteristics': ['low_volatility', 'positive_trend', 'risk_on']
            },
            'BULL_VOLATILE': {
                'description': 'Uptrend with high volatility',
                'vix_range': (20, 30),
                'market_return': (0.0, 0.20),
                'characteristics': ['high_volatility', 'positive_trend', 'uncertainty']
            },
            'BEAR_QUIET': {
                'description': 'Steady downtrend with moderate volatility',
                'vix_range': (15, 25),
                'market_return': (-0.20, -0.05),
                'characteristics': ['moderate_volatility', 'negative_trend', 'risk_off']
            },
            'BEAR_VOLATILE': {
                'description': 'Sharp downtrend with high volatility',
                'vix_range': (25, 80),
                'market_return': (-0.50, -0.10),
                'characteristics': ['extreme_volatility', 'negative_trend', 'panic']
            },
            'SIDEWAYS_LOW_VOL': {
                'description': 'Range-bound market with low volatility',
                'vix_range': (10, 18),
                'market_return': (-0.05, 0.05),
                'characteristics': ['low_volatility', 'no_trend', 'complacency']
            },
            'SIDEWAYS_HIGH_VOL': {
                'description': 'Range-bound market with high volatility',
                'vix_range': (18, 35),
                'market_return': (-0.10, 0.10),
                'characteristics': ['high_volatility', 'no_trend', 'indecision']
            },
            'CRISIS': {
                'description': 'Market crisis with extreme volatility',
                'vix_range': (35, 100),
                'market_return': (-0.60, -0.20),
                'characteristics': ['extreme_volatility', 'crash', 'fear']
            },
            'RECOVERY': {
                'description': 'Sharp rebound from oversold conditions',
                'vix_range': (20, 40),
                'market_return': (0.10, 0.50),
                'characteristics': ['declining_volatility', 'strong_momentum', 'hope']
            }
        }
        
        # Historical regime data storage
        self.regime_history = []
        self.current_regime = None
        self.regime_confidence = 0.0
        
        # Feature cache
        self.feature_cache = {}
        
        # Models for regime prediction
        self.regime_classifier = None
        self.regime_transition_model = None
        self.regime_labels = None
        self.future_regime_labels = None
        
        # News sentiment tracking
        self.news_sentiment_history = deque(maxlen=30)  # 30 days
        
    def calculate_market_features(self, market_data: pd.DataFrame, current_date: datetime) -> Dict:
        """
        Calculate comprehensive market features for regime detection
        
        Args:
            market_data: DataFrame with market data (SPY, VIX, etc.)
            current_date: Current date
            
        Returns:
            Dictionary of market features
        """
        features = {}
        
        try:
            # Get data up to current date
            data = market_data[market_data.index <= current_date].copy()
            
            if len(data) < 60:
                return self._get_default_features()
            
            # Price momentum features
            spy_returns = data['SPY'].pct_change()
            features['return_1d'] = spy_returns.iloc[-1] if not pd.isna(spy_returns.iloc[-1]) else 0
            features['return_5d'] = (data['SPY'].iloc[-1] / data['SPY'].iloc[-5] - 1) if len(data) >= 5 else 0
            features['return_20d'] = (data['SPY'].iloc[-1] / data['SPY'].iloc[-20] - 1) if len(data) >= 20 else 0
            features['return_60d'] = (data['SPY'].iloc[-1] / data['SPY'].iloc[-60] - 1) if len(data) >= 60 else 0
            
            # Volatility features
            features['vix_level'] = data['VIX'].iloc[-1] if 'VIX' in data.columns else 20
            features['vix_5d_avg'] = data['VIX'].tail(5).mean() if 'VIX' in data.columns else 20
            features['vix_20d_avg'] = data['VIX'].tail(20).mean() if 'VIX' in data.columns else 20
            
            if 'VIX' in data.columns and len(data) >= 5:
                features['vix_change_5d'] = (data['VIX'].iloc[-1] / data['VIX'].iloc[-5] - 1)
            else:
                features['vix_change_5d'] = 0
            
            # Realized volatility
            features['realized_vol_5d'] = spy_returns.tail(5).std() * np.sqrt(252) if len(spy_returns) >= 5 else 0.15
            features['realized_vol_20d'] = spy_returns.tail(20).std() * np.sqrt(252) if len(spy_returns) >= 20 else 0.15
            features['realized_vol_60d'] = spy_returns.tail(60).std() * np.sqrt(252) if len(spy_returns) >= 60 else 0.15
            
            # Trend strength
            sma_20 = data['SPY'].tail(20).mean()
            sma_50 = data['SPY'].tail(50).mean() if len(data) >= 50 else sma_20
            sma_200 = data['SPY'].tail(200).mean() if len(data) >= 200 else sma_50
            
            features['price_vs_sma20'] = (data['SPY'].iloc[-1] / sma_20 - 1) if sma_20 > 0 else 0
            features['price_vs_sma50'] = (data['SPY'].iloc[-1] / sma_50 - 1) if sma_50 > 0 else 0
            features['price_vs_sma200'] = (data['SPY'].iloc[-1] / sma_200 - 1) if sma_200 > 0 else 0
            features['sma20_vs_sma50'] = (sma_20 / sma_50 - 1) if sma_50 > 0 else 0
            
            # Market breadth (if available)
            if 'ADVANCE_DECLINE' in data.columns:
                features['advance_decline_ratio'] = data['ADVANCE_DECLINE'].iloc[-1]
                features['advance_decline_5d_avg'] = data['ADVANCE_DECLINE'].tail(5).mean()
            else:
                features['advance_decline_ratio'] = 0.5
                features['advance_decline_5d_avg'] = 0.5
            
            # High-low spread
            high_20d = data['SPY'].tail(20).max()
            low_20d = data['SPY'].tail(20).min()
            features['high_low_spread'] = (high_20d - low_20d) / low_20d if low_20d > 0 else 0.1
            features['price_position_20d'] = (data['SPY'].iloc[-1] - low_20d) / (high_20d - low_20d) if high_20d != low_20d else 0.5
            
            # Volume features (if available)
            if 'VOLUME' in data.columns:
                vol_20d_mean = data['VOLUME'].tail(20).mean()
                features['volume_ratio'] = data['VOLUME'].iloc[-1] / vol_20d_mean if vol_20d_mean > 0 else 1.0
            else:
                features['volume_ratio'] = 1.0
            
            # VIX term structure (if available)
            if 'VXV' in data.columns and 'VIX' in data.columns:  # 3-month VIX
                vix_current = data['VIX'].iloc[-1]
                features['vix_term_structure'] = (data['VXV'].iloc[-1] / vix_current - 1) if vix_current > 0 else 0
            else:
                features['vix_term_structure'] = 0.0
            
            # Correlation breakdown
            if len(data) >= 60 and 'VIX' in data.columns:
                spy_ret_60 = spy_returns.tail(60)
                vix_ret_60 = data['VIX'].pct_change().tail(60)
                rolling_corr = spy_ret_60.rolling(20).corr(vix_ret_60)
                features['spy_vix_correlation'] = rolling_corr.iloc[-1] if not pd.isna(rolling_corr.iloc[-1]) else -0.5
            else:
                features['spy_vix_correlation'] = -0.5
            
            # Enhanced features
            
            # Market Microstructure Features
            if len(data) >= 20:
                # Intraday volatility proxy
                if 'High' in data.columns and 'Low' in data.columns:
                    daily_ranges = (data['High'] - data['Low']) / data['SPY']
                    features['intraday_volatility'] = daily_ranges.tail(5).mean()
                    dr_5d = daily_ranges.tail(5).mean()
                    dr_20d = daily_ranges.tail(20).mean()
                    features['intraday_vol_trend'] = (dr_5d / dr_20d - 1) if dr_20d > 0 else 0
                else:
                    features['intraday_volatility'] = features['realized_vol_5d'] * 0.5
                    features['intraday_vol_trend'] = 0
            else:
                features['intraday_volatility'] = 0.15
                features['intraday_vol_trend'] = 0
            
            # Options-based features (proxy using VIX relationships)
            if 'VIX' in data.columns:
                vix_sma = data['VIX'].tail(20).mean()
                features['pcr_proxy'] = data['VIX'].iloc[-1] / vix_sma if vix_sma > 0 else 1.0
                features['options_skew_proxy'] = features['vix_change_5d'] - features['return_5d'] * 10
                
                if 'VXV' in data.columns:
                    vix_current = data['VIX'].iloc[-1]
                    features['vix_term_steepness'] = (data['VXV'].iloc[-1] - vix_current) / vix_current if vix_current > 0 else 0
                else:
                    features['vix_term_steepness'] = features['vix_term_structure']
            else:
                features['pcr_proxy'] = 1.0
                features['options_skew_proxy'] = 0.0
                features['vix_term_steepness'] = 0.0
            
            # Market Breadth Enhanced Features
            if len(data) >= 50:
                if 'ADVANCE_DECLINE' in data.columns:
                    adv_dec_10d = data['ADVANCE_DECLINE'].tail(10).mean()
                    adv_dec_50d = data['ADVANCE_DECLINE'].tail(50).mean()
                    features['breadth_momentum'] = adv_dec_10d - adv_dec_50d
                else:
                    features['breadth_momentum'] = 0
                
                features['new_high_proxy'] = 1 if features['price_position_20d'] > 0.9 else 0
                features['new_low_proxy'] = 1 if features['price_position_20d'] < 0.1 else 0
            else:
                features['breadth_momentum'] = 0
                features['new_high_proxy'] = 0
                features['new_low_proxy'] = 0
            
            # Cross-Asset Correlations
            if len(data) >= 60:
                # Stock-bond correlation proxy
                if 'TLT' in data.columns:
                    spy_returns_60d = data['SPY'].pct_change().tail(60)
                    tlt_returns_60d = data['TLT'].pct_change().tail(60)
                    features['stock_bond_corr'] = spy_returns_60d.corr(tlt_returns_60d)
                else:
                    features['stock_bond_corr'] = -0.3
                
                # Dollar strength impact
                if 'DXY' in data.columns:
                    dxy_returns = data['DXY'].pct_change().tail(20)
                    features['dollar_impact'] = spy_returns.tail(20).corr(dxy_returns)
                else:
                    features['dollar_impact'] = -0.2
            else:
                features['stock_bond_corr'] = -0.3
                features['dollar_impact'] = -0.2
            
            # Volatility Regime Features
            if len(spy_returns) >= 60:
                vol_5d = spy_returns.tail(5).std() * np.sqrt(252)
                vol_20d = spy_returns.tail(20).std() * np.sqrt(252)
                vol_60d = spy_returns.tail(60).std() * np.sqrt(252)
                
                features['vol_clustering'] = (vol_5d / vol_20d - 1) if vol_20d > 0 else 0
                features['vol_mean_reversion'] = (vol_20d - vol_60d) / vol_60d if vol_60d > 0 else 0
                
                # Volatility of volatility
                vol_series = spy_returns.rolling(20).std() * np.sqrt(252)
                features['vol_of_vol'] = vol_series.tail(60).std()
            else:
                features['vol_clustering'] = 0.0
                features['vol_mean_reversion'] = 0.0
                features['vol_of_vol'] = 0.1
            
            # Momentum Quality Features
            if len(data) >= 60:
                # Momentum consistency
                weekly_returns = data['SPY'].pct_change(5).tail(12)
                positive_weeks = (weekly_returns > 0).sum()
                features['momentum_consistency'] = positive_weeks / 12
                
                # Add return_10d
                features['return_10d'] = (data['SPY'].iloc[-1] / data['SPY'].iloc[-10] - 1) if len(data) >= 10 else features['return_5d']
                
                # Momentum acceleration
                features['momentum_acceleration'] = features['return_10d'] - features['return_20d']
                features['momentum_deceleration'] = features['return_20d'] - features['return_60d']
            else:
                features['momentum_consistency'] = 0.5
                features['return_10d'] = 0.0
                features['momentum_acceleration'] = 0.0
                features['momentum_deceleration'] = 0.0
            
            # Liquidity Features
            if 'VOLUME' in data.columns and len(data) >= 40:
                vol_5d_sum = data['VOLUME'].tail(5).sum()
                vol_20d_sum = data['VOLUME'].tail(20).sum()
                features['volume_concentration'] = (vol_5d_sum / vol_20d_sum * 4) if vol_20d_sum > 0 else 1.0
                
                vol_20d_mean = data['VOLUME'].tail(20).mean()
                vol_prev_20d_mean = data['VOLUME'].iloc[-40:-20].mean()
                volume_change_20d = (vol_20d_mean / vol_prev_20d_mean - 1) if vol_prev_20d_mean > 0 else 0
                features['volume_price_divergence'] = volume_change_20d - features['return_20d']
            else:
                features['volume_concentration'] = 1.0
                features['volume_price_divergence'] = 0.0
            
            # Tail Risk Features
            if len(spy_returns) >= 100:
                # Left tail frequency
                extreme_losses = spy_returns[spy_returns < -0.02]
                features['left_tail_frequency'] = len(extreme_losses) / len(spy_returns)
                
                # Conditional VaR proxy
                if len(extreme_losses) > 0:
                    features['cvar_proxy'] = extreme_losses.mean()
                else:
                    features['cvar_proxy'] = -0.02
                
                # Jump risk
                daily_moves = spy_returns.abs()
                features['jump_risk'] = (daily_moves > daily_moves.std() * 3).sum() / len(daily_moves)
            else:
                features['left_tail_frequency'] = 0.02
                features['cvar_proxy'] = -0.02
                features['jump_risk'] = 0.01
            
        except Exception as e:
            print(f"Error calculating market features: {e}")
            return self._get_default_features()
        
        # Ensure all features have valid values
        for key in features:
            if pd.isna(features[key]) or np.isinf(features[key]):
                features[key] = self._get_default_features().get(key, 0)
        
        return features
    
    def get_macro_features(self, current_date: datetime) -> Dict:
        """
        Get macroeconomic features from FRED API
        
        Args:
            current_date: Current date
            
        Returns:
            Dictionary of macro features
        """
        features = {}
        
        try:
            # Key FRED series for regime detection
            series_ids = {
                'DGS10': 'ten_year_yield',
                'DGS2': 'two_year_yield',
                'DEXUSEU': 'usd_eur',
                'DCOILWTICO': 'oil_price',
                'GOLDAMGBD228NLBM': 'gold_price',
                'UNRATE': 'unemployment_rate',
                'CPIAUCSL': 'cpi',
                'INDPRO': 'industrial_production'
            }
            
            for series_id, feature_name in series_ids.items():
                value = self._fetch_fred_data(series_id, current_date)
                if value is not None:
                    features[f'fred_{feature_name}'] = value
                    
                    # Calculate changes
                    value_prev = self._fetch_fred_data(series_id, current_date - timedelta(days=30))
                    if value_prev is not None and value_prev != 0:
                        features[f'fred_{feature_name}_change'] = (value / value_prev - 1)
                    else:
                        features[f'fred_{feature_name}_change'] = 0
                else:
                    features[f'fred_{feature_name}'] = 0
                    features[f'fred_{feature_name}_change'] = 0
            
            # Calculate derived features
            if 'fred_ten_year_yield' in features and 'fred_two_year_yield' in features:
                features['yield_curve_slope'] = features['fred_ten_year_yield'] - features['fred_two_year_yield']
                features['yield_curve_inverted'] = 1 if features['yield_curve_slope'] < 0 else 0
            else:
                features['yield_curve_slope'] = 0
                features['yield_curve_inverted'] = 0
            
        except Exception as e:
            print(f"Error fetching macro features: {e}")
            # Return default macro features
            default_macro = {
                'fred_ten_year_yield': 4.0,
                'fred_two_year_yield': 4.5,
                'fred_usd_eur': 1.08,
                'fred_oil_price': 75,
                'fred_gold_price': 2000,
                'fred_unemployment_rate': 3.7,
                'fred_cpi': 310,
                'fred_industrial_production': 105,
                'yield_curve_slope': -0.5,
                'yield_curve_inverted': 1
            }
            for key in default_macro:
                if key not in features:
                    features[key] = default_macro[key]
                if key.startswith('fred_'):
                    features[f'{key}_change'] = 0
        
        return features
    
    def get_news_sentiment(self, current_date: datetime, lookback_days: int = 7) -> Dict:
        """
        Get news sentiment analysis from FMP API
        
        Args:
            current_date: Current date
            lookback_days: Days to look back for news
            
        Returns:
            Dictionary of news sentiment features
        """
        features = {}
        
        try:
            # Format dates for FMP API
            end_date = current_date.strftime('%Y-%m-%d')
            start_date = (current_date - timedelta(days=lookback_days)).strftime('%Y-%m-%d')
            
            all_articles = []
            
            # Use the working stock_news endpoint
            try:
                url = f"https://financialmodelingprep.com/api/v3/stock_news"
                params = {
                    'limit': 100,
                    'apikey': self.fmp_api_key
                }
                
                print(f"  📰 Fetching stock news for date range [{start_date} to {end_date}]...")
                response = requests.get(url, params=params, timeout=30)
                if response.status_code == 200:
                    data = response.json()
                    if isinstance(data, list):
                        # Filter by date manually
                        date_filtered = 0
                        for article in data:
                            if 'publishedDate' in article:
                                try:
                                    pub_date = article['publishedDate']
                                    article_date = pd.to_datetime(pub_date)
                                    article_date_str = article_date.strftime('%Y-%m-%d')
                                    if start_date <= article_date_str <= end_date:
                                        all_articles.append(article)
                                        date_filtered += 1
                                except Exception:
                                    continue
                        print(f"    ✓ Got {len(data)} articles, {date_filtered} within date range")
                else:
                    print(f"    ❌ HTTP {response.status_code}")
            except Exception as e:
                print(f"    ❌ Error fetching stock news: {e}")
            
            # Process articles for sentiment
            if all_articles:
                sentiments = []
                regime_keywords = {
                    'crisis': ['crash', 'crisis', 'collapse', 'panic', 'fear', 'recession', 'plunge', 'turmoil'],
                    'bearish': ['decline', 'fall', 'drop', 'bearish', 'concern', 'weakness', 'slump', 'down'],
                    'bullish': ['rally', 'surge', 'gain', 'bullish', 'optimism', 'strength', 'rise', 'up'],
                    'uncertainty': ['volatile', 'uncertainty', 'unclear', 'mixed', 'choppy', 'swing']
                }
                
                keyword_counts = {k: 0 for k in regime_keywords.keys()}
                
                for article in all_articles:
                    # Extract text content
                    title = str(article.get('title', '')).lower() if article.get('title') else ''
                    text = str(article.get('text', '')).lower() if article.get('text') else ''
                    full_text = f"{title} {text}"
                    
                    if not full_text.strip():
                        continue
                    
                    # Count regime keywords
                    for regime, keywords in regime_keywords.items():
                        for keyword in keywords:
                            if keyword in full_text:
                                keyword_counts[regime] += 1
                    
                    # Sentiment scoring
                    positive_words = ['gain', 'rise', 'surge', 'rally', 'optimism', 'strong', 'growth', 
                                     'advance', 'improve', 'recover', 'boost', 'upbeat', 'bullish', 'buy']
                    negative_words = ['fall', 'drop', 'decline', 'fear', 'concern', 'weak', 'loss',
                                     'tumble', 'slide', 'plummet', 'warning', 'risk', 'bearish', 'sell']
                    
                    pos_count = sum(1 for word in positive_words if word in full_text)
                    neg_count = sum(1 for word in negative_words if word in full_text)
                    
                    if pos_count + neg_count > 0:
                        sentiment = (pos_count - neg_count) / (pos_count + neg_count)
                        sentiments.append(sentiment)
                
                # Aggregate sentiment features
                if sentiments:
                    features['news_sentiment_mean'] = np.mean(sentiments)
                    features['news_sentiment_std'] = np.std(sentiments) if len(sentiments) > 1 else 0.1
                    features['news_sentiment_skew'] = self._calculate_skew(sentiments)
                    features['news_sentiment_positive_pct'] = sum(1 for s in sentiments if s > 0) / len(sentiments)
                    features['news_sentiment_negative_pct'] = sum(1 for s in sentiments if s < 0) / len(sentiments)
                
                # Normalize keyword counts
                total_keywords = sum(keyword_counts.values())
                if total_keywords > 0:
                    for regime, count in keyword_counts.items():
                        features[f'news_regime_{regime}_score'] = count / total_keywords
                else:
                    for regime in regime_keywords.keys():
                        features[f'news_regime_{regime}_score'] = 0.25
                
                # News volume and intensity
                features['news_volume'] = len(all_articles)
                features['news_intensity'] = len(all_articles) / lookback_days
                
                # News momentum
                if lookback_days > 1 and len(sentiments) > 2:
                    recent_sentiment = np.mean(sentiments[:len(sentiments)//2])
                    older_sentiment = np.mean(sentiments[len(sentiments)//2:])
                    features['news_sentiment_momentum'] = recent_sentiment - older_sentiment
                else:
                    features['news_sentiment_momentum'] = 0
                    
        except Exception as e:
            print(f"  ❌ Error in news sentiment analysis: {e}")
        
        # Default values
        default_features = {
            'news_sentiment_mean': 0.0,
            'news_sentiment_std': 0.1,
            'news_sentiment_skew': 0.0,
            'news_sentiment_positive_pct': 0.5,
            'news_sentiment_negative_pct': 0.5,
            'news_sentiment_momentum': 0.0,
            'news_regime_crisis_score': 0.0,
            'news_regime_bearish_score': 0.25,
            'news_regime_bullish_score': 0.25,
            'news_regime_uncertainty_score': 0.5,
            'news_volume': 50,
            'news_intensity': 7
        }
        
        for key, default_value in default_features.items():
            if key not in features:
                features[key] = default_value
        
        return features
    
    def detect_current_regime(self, market_data: pd.DataFrame, current_date: datetime) -> Tuple[str, float]:
        """
        Detect current market regime with confidence score
        
        Args:
            market_data: Market data DataFrame
            current_date: Current date
            
        Returns:
            Tuple of (regime_name, confidence_score)
        """
        # Get all features
        market_features = self.calculate_market_features(market_data, current_date)
        macro_features = self.get_macro_features(current_date)
        news_features = self.get_news_sentiment_hybrid(current_date, market_data)
        
        # Combine all features
        all_features = {**market_features, **macro_features, **news_features}
        
        # Rule-based detection with scoring
        regime_scores = {}
        
        for regime, definition in self.regime_definitions.items():
            score = 0.0
            
            # VIX range check
            vix_level = all_features.get('vix_level', 20)
            if definition['vix_range'][0] <= vix_level <= definition['vix_range'][1]:
                score += 0.3
            
            # Return range check
            return_20d = all_features.get('return_20d', 0)
            if definition['market_return'][0] <= return_20d <= definition['market_return'][1]:
                score += 0.3
            
            # Characteristic matching
            characteristic_scores = {
                'low_volatility': 1 - min(1, vix_level / 30),
                'high_volatility': min(1, vix_level / 20) - 0.5,
                'extreme_volatility': min(1, max(0, vix_level - 30) / 20),
                'positive_trend': min(1, max(0, all_features.get('price_vs_sma50', 0) * 10)),
                'negative_trend': min(1, max(0, -all_features.get('price_vs_sma50', 0) * 10)),
                'no_trend': 1 - abs(all_features.get('price_vs_sma50', 0) * 10),
                'risk_on': all_features.get('news_regime_bullish_score', 0.25),
                'risk_off': all_features.get('news_regime_bearish_score', 0.25),
                'panic': all_features.get('news_regime_crisis_score', 0),
                'crash': max(0, -return_20d * 5) if return_20d < -0.1 else 0,
                'fear': min(1, vix_level / 40),
                'strong_momentum': min(1, max(0, all_features.get('return_5d', 0) * 20)),
                'declining_volatility': max(0, -all_features.get('vix_change_5d', 0) * 2),
                'hope': all_features.get('news_sentiment_mean', 0) + 0.5,
                'uncertainty': all_features.get('news_regime_uncertainty_score', 0.5),
                'complacency': 1 - min(1, vix_level / 15),
                'indecision': all_features.get('realized_vol_5d', 0.15) * 3,
                'moderate_volatility': 0.5 if 15 <= vix_level <= 25 else 0
            }
            
            for characteristic in definition['characteristics']:
                if characteristic in characteristic_scores:
                    score += characteristic_scores[characteristic] * 0.2
            
            regime_scores[regime] = min(1.0, score)
        
        # Find best matching regime
        best_regime = max(regime_scores.items(), key=lambda x: x[1])
        
        # Store in history
        self.regime_history.append({
            'date': current_date,
            'regime': best_regime[0],
            'confidence': best_regime[1],
            'features': all_features
        })
        
        self.current_regime = best_regime[0]
        self.regime_confidence = best_regime[1]
        
        return best_regime
    
    def train_regime_prediction_models(self, historical_data: pd.DataFrame):
        """
        Train models to predict regime transitions
        
        Args:
            historical_data: Historical market data
        """
        print("🧠 Training regime prediction models...")
        
        # Prepare training data
        X_list = []
        y_current = []
        y_future = []
        
        # Generate features for each day
        dates = historical_data.index[252:]  # Start after 1 year for feature calculation
        print(f"  📊 Processing {len(dates)} days of data...")
        
        # Process in batches to save memory
        batch_size = 100
        for batch_start in range(0, len(dates) - 20, batch_size):
            batch_end = min(batch_start + batch_size, len(dates) - 20)
            batch_dates = dates[batch_start:batch_end]
            
            for i, date in enumerate(batch_dates):
                try:
                    # Get features
                    market_features = self.calculate_market_features(historical_data, date)
                    macro_features = self.get_macro_features(date)
                    
                    # Use synthetic news for historical data
                    news_features = self.generate_synthetic_news_sentiment(historical_data, date)
                    
                    all_features = {**market_features, **macro_features, **news_features}
                    
                    # Detect current regime
                    current_regime, _ = self.detect_current_regime(historical_data, date)
                    
                    # Detect future regime (5 days ahead)
                    future_idx = dates.get_loc(date) + 5
                    if future_idx < len(dates):
                        future_date = dates[future_idx]
                        future_regime, _ = self.detect_current_regime(historical_data, future_date)
                    else:
                        continue
                    
                    # Create feature vector
                    feature_vector = list(all_features.values())
                    
                    # Check for valid data
                    if not any(pd.isna(feature_vector)) and not any(np.isinf(feature_vector)):
                        X_list.append(feature_vector)
                        y_current.append(current_regime)
                        y_future.append(future_regime)
                        
                except Exception as e:
                    continue
        
        print(f"  ✅ Generated {len(X_list)} training samples")
        
        if len(X_list) < 100:
            print("  ⚠️ Insufficient training data")
            return
        
        # Convert to numpy arrays
        X = np.array(X_list)
        
        # Handle any remaining NaN/inf values
        X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train regime classifier
        le_current = LabelEncoder()
        y_current_encoded = le_current.fit_transform(y_current)
        
        print("  🔧 Training current regime classifier...")
        self.regime_classifier = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            verbosity=0,
            use_label_encoder=False,
            eval_metric='mlogloss'
        )
        self.regime_classifier.fit(X_scaled, y_current_encoded)
        self.regime_labels = le_current.classes_
        
        # Train regime transition predictor
        le_future = LabelEncoder()
        y_future_encoded = le_future.fit_transform(y_future)
        
        print("  🔧 Training regime transition predictor...")
        self.regime_transition_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            random_state=42,
            n_jobs=-1
        )
        self.regime_transition_model.fit(X_scaled, y_future_encoded)
        self.future_regime_labels = le_future.classes_
        
        print("✅ Regime prediction models trained!")
    
    def predict_regime_transition(self, market_data: pd.DataFrame, current_date: datetime, 
                                horizon_days: int = 5) -> Dict[str, float]:
        """
        Predict probability of regime transitions
        
        Args:
            market_data: Market data
            current_date: Current date
            horizon_days: Prediction horizon
            
        Returns:
            Dictionary of regime probabilities
        """
        # Get current features
        market_features = self.calculate_market_features(market_data, current_date)
        macro_features = self.get_macro_features(current_date)
        news_features = self.get_news_sentiment_hybrid(current_date, market_data)
        
        all_features = {**market_features, **macro_features, **news_features}
        X = np.array([list(all_features.values())])
        X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        predictions = {}
        
        if self.regime_transition_model is not None and self.future_regime_labels is not None:
            try:
                # Get transition probabilities
                probs = self.regime_transition_model.predict_proba(X_scaled)[0]
                
                for i, regime in enumerate(self.future_regime_labels):
                    predictions[regime] = probs[i]
            except Exception as e:
                print(f"Error predicting regime transition: {e}")
        
        # Default equal probabilities if prediction fails
        if not predictions:
            for regime in self.regime_definitions.keys():
                predictions[regime] = 1.0 / len(self.regime_definitions)
        
        return predictions
    
    def get_regime_change_signals(self, market_data: pd.DataFrame, current_date: datetime) -> Dict:
        """
        Get signals indicating potential regime change
        
        Args:
            market_data: Market data
            current_date: Current date
            
        Returns:
            Dictionary of regime change signals
        """
        signals = {}
        
        # Get current regime
        current_regime, confidence = self.detect_current_regime(market_data, current_date)
        
        # Get transition probabilities
        transition_probs = self.predict_regime_transition(market_data, current_date)
        
        # Calculate regime stability
        current_regime_future_prob = transition_probs.get(current_regime, 0.5)
        signals['regime_stability'] = current_regime_future_prob
        
        # Find most likely future regime
        most_likely_future = max(transition_probs.items(), key=lambda x: x[1])
        signals['most_likely_future_regime'] = most_likely_future[0]
        signals['future_regime_probability'] = most_likely_future[1]
        
        # Regime change probability
        signals['regime_change_probability'] = 1 - current_regime_future_prob
        
        # Specific transition signals
        if current_regime in ['BULL_QUIET', 'BULL_VOLATILE']:
            # Bull to bear transition risk
            bear_prob = (transition_probs.get('BEAR_QUIET', 0) + 
                        transition_probs.get('BEAR_VOLATILE', 0) +
                        transition_probs.get('CRISIS', 0))
            signals['bull_to_bear_risk'] = bear_prob
        
        if current_regime in ['BEAR_QUIET', 'BEAR_VOLATILE', 'CRISIS']:
            # Bear to bull transition opportunity
            bull_prob = (transition_probs.get('BULL_QUIET', 0) + 
                        transition_probs.get('BULL_VOLATILE', 0) +
                        transition_probs.get('RECOVERY', 0))
            signals['bear_to_bull_opportunity'] = bull_prob
        
        # Volatility regime change
        current_vol = 'high' if 'VOLATILE' in current_regime or current_regime == 'CRISIS' else 'low'
        future_high_vol_prob = sum(prob for regime, prob in transition_probs.items() 
                                  if 'VOLATILE' in regime or regime == 'CRISIS')
        
        if current_vol == 'low' and future_high_vol_prob > 0.6:
            signals['volatility_increase_warning'] = future_high_vol_prob
        elif current_vol == 'high' and future_high_vol_prob < 0.4:
            signals['volatility_decrease_signal'] = 1 - future_high_vol_prob
        
        return signals
    
    def _fetch_fred_data(self, series_id: str, date: datetime) -> Optional[float]:
        """Fetch single data point from FRED API"""
        try:
            # Mock data for testing
            mock_values = {
                'DGS10': 4.5 + np.random.normal(0, 0.1),
                'DGS2': 4.8 + np.random.normal(0, 0.1),
                'DEXUSEU': 1.08 + np.random.normal(0, 0.01),
                'DCOILWTICO': 75 + np.random.normal(0, 2),
                'GOLDAMGBD228NLBM': 2000 + np.random.normal(0, 20),
                'UNRATE': 3.7 + np.random.normal(0, 0.1),
                'CPIAUCSL': 310 + np.random.normal(0, 1),
                'INDPRO': 105 + np.random.normal(0, 1)
            }
            return mock_values.get(series_id, 0.0)
        except:
            return None
    
    def generate_synthetic_news_sentiment(self, market_data: pd.DataFrame, current_date: datetime) -> Dict:
        """
        Generate synthetic news sentiment based on market conditions
        """
        try:
            # Get market data up to current date
            data = market_data[market_data.index <= current_date]
            if len(data) < 20:
                return self._get_default_news_features()
            
            # Extract market metrics
            if 'SPY' in data.columns:
                spy_col = 'SPY'
            else:
                spy_col = data.columns[0]
            
            # Calculate returns and volatility
            spy_returns = data[spy_col].pct_change().dropna()
            returns_1d = spy_returns.iloc[-1] if len(spy_returns) > 0 else 0
            returns_5d = (data[spy_col].iloc[-1] / data[spy_col].iloc[-6] - 1) if len(data) >= 6 else 0
            returns_20d = (data[spy_col].iloc[-1] / data[spy_col].iloc[-21] - 1) if len(data) >= 21 else 0
            volatility = spy_returns.tail(20).std() * np.sqrt(252) if len(spy_returns) >= 20 else 0.15
            
            # Get VIX level
            vix_level = data['VIX'].iloc[-1] if 'VIX' in data.columns else volatility * 100
            
            # Generate base sentiment
            base_sentiment = 0.0
            
            # Recent return impact
            if returns_5d > 0.03:
                base_sentiment += 0.5
            elif returns_5d > 0.01:
                base_sentiment += 0.2
            elif returns_5d < -0.03:
                base_sentiment -= 0.5
            elif returns_5d < -0.01:
                base_sentiment -= 0.2
            
            # Trend impact
            if returns_20d > 0.05:
                base_sentiment += 0.2
            elif returns_20d < -0.05:
                base_sentiment -= 0.2
            
            # VIX impact
            if vix_level > 35:
                base_sentiment -= 0.4
            elif vix_level > 25:
                base_sentiment -= 0.2
            elif vix_level < 15:
                base_sentiment += 0.1
            
            # Add noise
            noise = np.random.normal(0, 0.15)
            final_sentiment = np.clip(base_sentiment + noise, -1, 1)
            
            # Generate regime scores
            crisis_score = min(1.0, max(0, (vix_level - 30) / 50) + max(0, -returns_5d * 10))
            bearish_score = min(1.0, max(0, -returns_20d * 3) + (vix_level > 25) * 0.2)
            bullish_score = min(1.0, max(0, returns_20d * 3) + (vix_level < 20) * 0.2)
            uncertainty_score = min(1.0, volatility / 0.20 + (20 < vix_level < 30) * 0.3)
            
            # Normalize scores
            total = crisis_score + bearish_score + bullish_score + uncertainty_score
            if total > 0:
                crisis_score /= total
                bearish_score /= total
                bullish_score /= total
                uncertainty_score /= total
            else:
                crisis_score = 0
                bearish_score = 0.25
                bullish_score = 0.25
                uncertainty_score = 0.5
            
            # Generate features
            sentiment_std = 0.1 + volatility * 0.5
            sentiment_skew = -0.5 if vix_level > 30 else (0.5 if vix_level < 15 else 0)
            
            # News volume increases during volatile times
            base_volume = 50
            if abs(returns_5d) > 0.03:
                base_volume += 30
            if volatility > 0.25:
                base_volume += 20
            if vix_level > 30:
                base_volume += 40
            
            return {
                'news_sentiment_mean': final_sentiment,
                'news_sentiment_std': sentiment_std,
                'news_sentiment_skew': sentiment_skew,
                'news_sentiment_positive_pct': max(0.1, min(0.9, 0.5 + final_sentiment * 0.4)),
                'news_sentiment_negative_pct': max(0.1, min(0.9, 0.5 - final_sentiment * 0.4)),
                'news_sentiment_momentum': returns_5d - returns_20d,
                'news_regime_crisis_score': crisis_score,
                'news_regime_bearish_score': bearish_score,
                'news_regime_bullish_score': bullish_score,
                'news_regime_uncertainty_score': uncertainty_score,
                'news_volume': base_volume,
                'news_intensity': base_volume / 7
            }
            
        except Exception as e:
            print(f"Error generating synthetic news sentiment: {e}")
            return self._get_default_news_features()
    
    def get_news_sentiment_hybrid(self, current_date: datetime, market_data: pd.DataFrame = None) -> Dict:
        """
        Hybrid approach: Use real news for recent dates, synthetic for historical
        """
        # Check if date is within last 7 days
        seven_days_ago = datetime.now() - timedelta(days=7)
        
        if current_date >= seven_days_ago:
            # Try real news data first
            real_news = self.get_news_sentiment(current_date)
            
            # Check if we got any articles
            if real_news.get('news_volume', 0) > 0:
                return real_news
            elif market_data is not None:
                return self.generate_synthetic_news_sentiment(market_data, current_date)
            else:
                return self._get_default_news_features()
        else:
            # Use synthetic data for historical dates
            if market_data is not None:
                return self.generate_synthetic_news_sentiment(market_data, current_date)
            else:
                return self._get_default_news_features()
    
    def _get_default_news_features(self) -> Dict:
        """Get default news feature values"""
        return {
            'news_sentiment_mean': 0.0,
            'news_sentiment_std': 0.1,
            'news_sentiment_skew': 0.0,
            'news_sentiment_positive_pct': 0.5,
            'news_sentiment_negative_pct': 0.5,
            'news_sentiment_momentum': 0.0,
            'news_regime_crisis_score': 0.0,
            'news_regime_bearish_score': 0.25,
            'news_regime_bullish_score': 0.25,
            'news_regime_uncertainty_score': 0.5,
            'news_volume': 50,
            'news_intensity': 7
        }
    
    def _calculate_skew(self, data: List[float]) -> float:
        """Calculate skewness of data"""
        if len(data) < 3:
            return 0.0
        
        data_array = np.array(data)
        mean = np.mean(data_array)
        std = np.std(data_array)
        
        if std == 0:
            return 0.0
        
        skew = np.mean(((data_array - mean) / std) ** 3)
        return skew
    
    def _get_default_features(self) -> Dict:
        """Get default feature values when data is insufficient"""
        return {
            'return_1d': 0.0,
            'return_5d': 0.0,
            'return_10d': 0.0,
            'return_20d': 0.0,
            'return_60d': 0.0,
            'vix_level': 20.0,
            'vix_5d_avg': 20.0,
            'vix_20d_avg': 20.0,
            'vix_change_5d': 0.0,
            'realized_vol_5d': 0.15,
            'realized_vol_20d': 0.15,
            'realized_vol_60d': 0.15,
            'price_vs_sma20': 0.0,
            'price_vs_sma50': 0.0,
            'price_vs_sma200': 0.0,
            'sma20_vs_sma50': 0.0,
            'advance_decline_ratio': 0.5,
            'advance_decline_5d_avg': 0.5,
            'high_low_spread': 0.1,
            'price_position_20d': 0.5,
            'volume_ratio': 1.0,
            'vix_term_structure': 0.0,
            'spy_vix_correlation': -0.5,
            'intraday_volatility': 0.15,
            'intraday_vol_trend': 0.0,
            'pcr_proxy': 1.0,
            'options_skew_proxy': 0.0,
            'vix_term_steepness': 0.0,
            'breadth_momentum': 0.0,
            'new_high_proxy': 0,
            'new_low_proxy': 0,
            'stock_bond_corr': -0.3,
            'dollar_impact': -0.2,
            'vol_clustering': 0.0,
            'vol_mean_reversion': 0.0,
            'vol_of_vol': 0.1,
            'momentum_consistency': 0.5,
            'momentum_acceleration': 0.0,
            'momentum_deceleration': 0.0,
            'volume_concentration': 1.0,
            'volume_price_divergence': 0.0,
            'left_tail_frequency': 0.02,
            'cvar_proxy': -0.02,
            'jump_risk': 0.01
        }