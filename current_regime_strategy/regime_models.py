"""
Regime-Specific Model Training Module - FIXED VERSION
Trains specialized models for each market regime
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
import warnings
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import joblib
import json
import joblib
import json
from tqdm import tqdm

warnings.filterwarnings('ignore')

class RegimeSpecificModelTrainer:
    """
    Trains and manages regime-specific models for optimal performance
    """
    
    def __init__(self, regime_detector):
        """
        Initialize model trainer
        
        Args:
            regime_detector: MarketRegimeDetector instance
        """
        self.regime_detector = regime_detector
        
        # Model storage
        self.regime_models = {}
        self.feature_scalers = {}
        self.model_performance = {}
        
        # Model configurations for each regime
        self.model_configs = {
            'BULL_QUIET': {
                'models': ['xgboost', 'lightgbm', 'catboost'],
                'features_focus': ['trend', 'momentum', 'breadth'],
                'target_horizon': 5,
                'rebalance_frequency': 'weekly',
                'position_sizing': 'kelly',
                'risk_level': 'moderate'
            },
            'BULL_VOLATILE': {
                'models': ['xgboost', 'random_forest', 'gradient_boosting'],
                'features_focus': ['volatility', 'momentum', 'sentiment'],
                'target_horizon': 3,
                'rebalance_frequency': 'daily',
                'position_sizing': 'volatility_scaled',
                'risk_level': 'conservative'
            },
            'BEAR_QUIET': {
                'models': ['catboost', 'xgboost', 'mlp'],
                'features_focus': ['defensive', 'quality', 'value'],
                'target_horizon': 10,
                'rebalance_frequency': 'weekly',
                'position_sizing': 'fixed',
                'risk_level': 'very_conservative'
            },
            'BEAR_VOLATILE': {
                'models': ['random_forest', 'xgboost', 'gradient_boosting'],
                'features_focus': ['volatility', 'correlation', 'defensive'],
                'target_horizon': 1,
                'rebalance_frequency': 'intraday',
                'position_sizing': 'minimum',
                'risk_level': 'ultra_conservative'
            },
            'SIDEWAYS_LOW_VOL': {
                'models': ['lightgbm', 'xgboost', 'catboost'],
                'features_focus': ['mean_reversion', 'range', 'seasonality'],
                'target_horizon': 5,
                'rebalance_frequency': 'bi_weekly',
                'position_sizing': 'optimal_f',
                'risk_level': 'moderate'
            },
            'SIDEWAYS_HIGH_VOL': {
                'models': ['xgboost', 'catboost', 'mlp'],
                'features_focus': ['volatility', 'mean_reversion', 'options'],
                'target_horizon': 2,
                'rebalance_frequency': 'daily',
                'position_sizing': 'volatility_scaled',
                'risk_level': 'conservative'
            },
            'CRISIS': {
                'models': ['random_forest', 'gradient_boosting'],
                'features_focus': ['defensive', 'correlation', 'liquidity'],
                'target_horizon': 1,
                'rebalance_frequency': 'continuous',
                'position_sizing': 'crisis_mode',
                'risk_level': 'maximum_defense'
            },
            'RECOVERY': {
                'models': ['xgboost', 'lightgbm', 'random_forest'],
                'features_focus': ['momentum', 'quality', 'beta'],
                'target_horizon': 10,
                'rebalance_frequency': 'weekly',
                'position_sizing': 'aggressive',
                'risk_level': 'aggressive'
            }
        }
        
        # Feature importance tracking
        self.feature_importance = {}
        
        # Training history
        self.training_history = []
        
    def create_regime_specific_features(self, data: pd.DataFrame, regime: str, ticker: str = None) -> pd.DataFrame:
        """
        Create features optimized for specific regime
        
        Args:
            data: Price/volume data
            regime: Market regime
            ticker: Optional ticker for stock-specific features
            
        Returns:
            DataFrame with regime-specific features
        """
        print(f"\n    DEBUG: Creating features for {ticker} in {regime} regime")
        print(f"    DEBUG: Input data shape: {data.shape}")
        print(f"    DEBUG: Input data columns: {data.columns.tolist()}")
        
        features = pd.DataFrame(index=data.index)
        
        # Handle multi-level columns from yfinance
        if isinstance(data.columns, pd.MultiIndex):
            print(f"    DEBUG: Multi-level columns detected")
            # Extract the price columns
            close_col = None
            volume_col = None
            high_col = None
            low_col = None
            
            for col in data.columns:
                if isinstance(col, tuple):
                    if col[0] == 'Close' or (len(col) > 1 and col[1] == 'Close'):
                        close_col = col
                    elif col[0] == 'Volume' or (len(col) > 1 and col[1] == 'Volume'):
                        volume_col = col
                    elif col[0] == 'High' or (len(col) > 1 and col[1] == 'High'):
                        high_col = col
                    elif col[0] == 'Low' or (len(col) > 1 and col[1] == 'Low'):
                        low_col = col
            
            print(f"    DEBUG: Found columns - Close: {close_col}, Volume: {volume_col}, High: {high_col}, Low: {low_col}")
            
            # Create a simplified dataframe with single-level columns
            simple_data = pd.DataFrame(index=data.index)
            if close_col:
                simple_data['Close'] = data[close_col]
            if volume_col:
                simple_data['Volume'] = data[volume_col]
            if high_col:
                simple_data['High'] = data[high_col]
            if low_col:
                simple_data['Low'] = data[low_col]
            
            data = simple_data
            print(f"    DEBUG: Simplified data columns: {data.columns.tolist()}")
        
        # Ensure we have at least Close prices
        if 'Close' not in data.columns:
            print(f"    ERROR: No 'Close' column found in data for {ticker}")
            raise ValueError(f"No 'Close' column found in data for {ticker}")
        
        print(f"    DEBUG: Starting feature creation...")
        
        # Base features for all regimes
        features['returns_1d'] = data['Close'].pct_change(1)
        features['returns_5d'] = data['Close'].pct_change(5)
        features['returns_20d'] = data['Close'].pct_change(20)
        print(f"    DEBUG: Created base return features")
        
        # Volume features
        has_volume = 'Volume' in data.columns and data['Volume'].notna().any()
        print(f"    DEBUG: Has volume data: {has_volume}")
        
        if has_volume:
            print(f"    DEBUG: Creating volume features...")
            # Volume features
            vol_20_mean = data['Volume'].rolling(20).mean()
            vol_5_mean = data['Volume'].rolling(5).mean()
            
            # Debug volume values
            print(f"    DEBUG: Volume type: {type(data['Volume'])}")
            print(f"    DEBUG: Volume sample: {data['Volume'].iloc[-5:].values}")
            print(f"    DEBUG: vol_20_mean sample: {vol_20_mean.iloc[-5:].values}")
            print(f"    DEBUG: Any zeros in vol_20_mean: {(vol_20_mean == 0).any()}")
            
            # Convert to numpy arrays
            volume_values = data['Volume'].values
            vol_20_mean_values = vol_20_mean.values
            vol_5_mean_values = vol_5_mean.values
            
            features['volume_ratio'] = pd.Series(
                volume_values / np.where(vol_20_mean_values == 0, 1, vol_20_mean_values),
                index=data.index
            )
            features['volume_trend'] = pd.Series(
                vol_5_mean_values / np.where(vol_20_mean_values == 0, 1, vol_20_mean_values),
                index=data.index
            )
            print(f"    DEBUG: Volume features created successfully")
        else:
            features['volume_ratio'] = 1.0
            features['volume_trend'] = 1.0
            print(f"    DEBUG: Using default volume features")
        
        # Volatility
        features['volatility_5d'] = features['returns_1d'].rolling(5).std() * np.sqrt(252)
        features['volatility_20d'] = features['returns_1d'].rolling(20).std() * np.sqrt(252)
        print(f"    DEBUG: Created volatility features")
        
        # Regime-specific features
        focus_areas = self.model_configs[regime]['features_focus']
        print(f"    DEBUG: Focus areas for {regime}: {focus_areas}")
        
        try:
            if 'trend' in focus_areas:
                print(f"    DEBUG: Creating trend features...")
                # Trend features
                features['sma_5'] = data['Close'].rolling(5).mean()
                features['sma_20'] = data['Close'].rolling(20).mean()
                features['sma_50'] = data['Close'].rolling(50).mean()
                
                # Debug SMA values
                print(f"    DEBUG: sma_20 sample: {features['sma_20'].iloc[-5:].values}")
                print(f"    DEBUG: Any zeros in sma_20: {(features['sma_20'] == 0).any()}")
                
                features['price_vs_sma20'] = data['Close'] / np.where(features['sma_20'] == 0, 1, features['sma_20']) - 1
                features['price_vs_sma50'] = data['Close'] / np.where(features['sma_50'] == 0, 1, features['sma_50']) - 1
                features['sma_5_20_cross'] = features['sma_5'] / np.where(features['sma_20'] == 0, 1, features['sma_20']) - 1
                
                # ADX for trend strength
                features['adx'] = self._calculate_adx(data, 14)
                print(f"    DEBUG: Trend features created successfully")
                
        except Exception as e:
            print(f"    ERROR in trend features: {str(e)}")
            print(f"    ERROR type: {type(e)}")
            import traceback
            traceback.print_exc()
            raise
            
        try:
            if 'momentum' in focus_areas:
                print(f"    DEBUG: Creating momentum features...")
                # Momentum features
                features['rsi_14'] = self._calculate_rsi(data['Close'], 14)
                features['rsi_5'] = self._calculate_rsi(data['Close'], 5)
                
                # Debug shift operations
                close_shift_10 = data['Close'].shift(10)
                close_shift_20 = data['Close'].shift(20)
                print(f"    DEBUG: close_shift_10 sample: {close_shift_10.iloc[-5:].values}")
                print(f"    DEBUG: Any zeros in close_shift_10: {(close_shift_10 == 0).any()}")
                
                features['momentum_10d'] = data['Close'] / np.where(close_shift_10 == 0, 1, close_shift_10) - 1
                features['momentum_20d'] = data['Close'] / np.where(close_shift_20 == 0, 1, close_shift_20) - 1
                
                # MACD
                exp1 = data['Close'].ewm(span=12, adjust=False).mean()
                exp2 = data['Close'].ewm(span=26, adjust=False).mean()
                features['macd'] = exp1 - exp2
                features['macd_signal'] = features['macd'].ewm(span=9, adjust=False).mean()
                features['macd_diff'] = features['macd'] - features['macd_signal']
                print(f"    DEBUG: Momentum features created successfully")
                
        except Exception as e:
            print(f"    ERROR in momentum features: {str(e)}")
            print(f"    ERROR type: {type(e)}")
            import traceback
            traceback.print_exc()
            raise
            
        try:
            if 'volatility' in focus_areas:
                print(f"    DEBUG: Creating volatility features...")
                # Enhanced volatility features
                features['atr_14'] = self._calculate_atr(data, 14)
                
                # Debug volatility values
                print(f"    DEBUG: volatility_20d sample: {features['volatility_20d'].iloc[-5:].values}")
                print(f"    DEBUG: Any zeros in volatility_20d: {(features['volatility_20d'] == 0).any()}")
                
                vol_20d = np.where(features['volatility_20d'] == 0, 1, features['volatility_20d'])
                features['volatility_ratio'] = features['volatility_5d'] / vol_20d
                features['realized_vol_skew'] = features['returns_1d'].rolling(20).skew()
                features['vol_of_vol'] = features['volatility_5d'].rolling(20).std()
                
                # Bollinger Bands
                bb_sma = data['Close'].rolling(20).mean()
                bb_std = data['Close'].rolling(20).std()
                features['bb_upper'] = bb_sma + (bb_std * 2)
                features['bb_lower'] = bb_sma - (bb_std * 2)
                bb_width = features['bb_upper'] - features['bb_lower']
                
                print(f"    DEBUG: bb_width sample: {bb_width.iloc[-5:].values}")
                print(f"    DEBUG: Any zeros in bb_width: {(bb_width == 0).any()}")
                
                features['bb_position'] = np.where(bb_width != 0, 
                                                 (data['Close'] - features['bb_lower']) / bb_width, 
                                                 0.5)
                print(f"    DEBUG: Volatility features created successfully")
                
        except Exception as e:
            print(f"    ERROR in volatility features: {str(e)}")
            print(f"    ERROR type: {type(e)}")
            import traceback
            traceback.print_exc()
            raise
            
        # Add other feature categories (mean_reversion, defensive, etc.) - keeping the same as before
        # but with proper error handling
        
        if 'mean_reversion' in focus_areas:
            # Mean reversion features
            if 'sma_20' not in features.columns:
                features['sma_20'] = data['Close'].rolling(20).mean()
            if 'sma_50' not in features.columns:
                features['sma_50'] = data['Close'].rolling(50).mean()
            
            # Z-score calculations
            std_20 = data['Close'].rolling(20).std()
            std_50 = data['Close'].rolling(50).std()
            
            # Convert to numpy arrays for the operation
            std_20_values = std_20.values
            std_50_values = std_50.values
            sma_20_values = features['sma_20'].values
            sma_50_values = features['sma_50'].values
            close_values = data['Close'].values
            
            features['z_score_20d'] = (close_values - sma_20_values) / np.where(std_20_values == 0, 1, std_20_values)
            features['z_score_50d'] = (close_values - sma_50_values) / np.where(std_50_values == 0, 1, std_50_values)
            
            # Price position in range
            has_high_low = 'High' in data.columns and 'Low' in data.columns
            
            if has_high_low:
                high_20d = data['High'].rolling(20).max()
                low_20d = data['Low'].rolling(20).min()
            else:
                high_20d = data['Close'].rolling(20).max()
                low_20d = data['Close'].rolling(20).min()
            
            range_20d = high_20d - low_20d
            
            # Convert to numpy arrays
            range_20d_values = range_20d.values
            close_values = data['Close'].values
            low_20d_values = low_20d.values
            
            features['price_position_20d'] = np.where(range_20d_values != 0,
                                                     (close_values - low_20d_values) / range_20d_values,
                                                     0.5)
            
            # Deviation from VWAP
            if has_volume:
                vwap_num = (data['Close'] * data['Volume']).rolling(20).sum()
                vwap_den = data['Volume'].rolling(20).sum()
                
                # Convert to numpy arrays
                vwap_num_values = vwap_num.values
                vwap_den_values = vwap_den.values
                close_values = data['Close'].values
                
                features['vwap'] = pd.Series(
                    vwap_num_values / np.where(vwap_den_values == 0, close_values, vwap_den_values),
                    index=data.index
                )
                
                vwap_values = features['vwap'].values
                features['price_vs_vwap'] = pd.Series(
                    close_values / np.where(vwap_values == 0, 1, vwap_values) - 1,
                    index=data.index
                )
            
        if 'defensive' in focus_areas:
            # Defensive/quality features
            negative_returns = np.where(features['returns_1d'] < 0, features['returns_1d'], 0)
            features['downside_volatility'] = pd.Series(negative_returns, index=features.index).rolling(20).std() * np.sqrt(252)
            features['max_drawdown_20d'] = self._calculate_max_drawdown(data['Close'], 20)
            
            # Sharpe ratio
            mean_return = features['returns_1d'].rolling(20).mean()
            std_return = features['returns_1d'].rolling(20).std()
            features['sharpe_ratio_20d'] = (mean_return / np.where(std_return == 0, 1, std_return)) * np.sqrt(252)
            
        if 'correlation' in focus_areas:
            # Correlation features
            features['rolling_correlation'] = features['returns_5d'].rolling(20).corr(features['returns_1d'].shift(1))
            
        if 'breadth' in focus_areas:
            # Market breadth features
            if 'returns_20d' not in features.columns:
                features['returns_20d'] = data['Close'].pct_change(20)
            features['relative_strength'] = features['returns_20d'] - features['returns_20d'].rolling(252).mean()
            
        if 'quality' in focus_areas:
            # Quality metrics
            if 'returns_20d' not in features.columns:
                features['returns_20d'] = data['Close'].pct_change(20)
            
            # Return consistency
            rolling_returns = data['Close'].pct_change().rolling(20)
            features['return_consistency'] = rolling_returns.apply(lambda x: (x > 0).sum() / len(x))
            
            # Volatility-adjusted returns
            vol_20d = np.where(features['volatility_20d'] == 0, 1, features['volatility_20d'])
            features['risk_adjusted_return'] = features['returns_20d'] / vol_20d
            
        if 'value' in focus_areas:
            # Value metrics
            features['price_reversal_potential'] = -features['returns_20d']
            
            # Mean reversion value
            if 'sma_50' not in features.columns:
                features['sma_50'] = data['Close'].rolling(50).mean()
            features['value_discount'] = (features['sma_50'] - data['Close']) / np.where(features['sma_50'] == 0, 1, features['sma_50'])
            
        if 'range' in focus_areas:
            # Range-trading features
            has_high_low = 'High' in data.columns and 'Low' in data.columns
            if has_high_low:
                high_10d = data['High'].rolling(10).max()
                low_10d = data['Low'].rolling(10).min()
            else:
                high_10d = data['Close'].rolling(10).max()
                low_10d = data['Close'].rolling(10).min()
            
            features['range_width'] = (high_10d - low_10d) / np.where(data['Close'] == 0, 1, data['Close'])
            range_10d = high_10d - low_10d
            features['range_position'] = np.where(range_10d != 0,
                                                (data['Close'] - low_10d) / range_10d,
                                                0.5)
            
        if 'options' in focus_areas:
            # Options-related features
            features['iv_proxy'] = features['volatility_20d'] * 1.2
            features['vol_smile_proxy'] = features['realized_vol_skew'].fillna(0)
            
            # Term structure proxy
            vol_20d = np.where(features['volatility_20d'] == 0, 1, features['volatility_20d'])
            features['vol_term_structure'] = features['volatility_5d'] / vol_20d
            
        if 'liquidity' in focus_areas:
            # Liquidity features
            if has_volume:
                vol_50_mean = data['Volume'].rolling(50).mean()
                vol_20_mean = data['Volume'].rolling(20).mean()
                vol_5_mean = data['Volume'].rolling(5).mean()
                
                features['liquidity_ratio'] = data['Volume'] / np.where(vol_50_mean == 0, 1, vol_50_mean)
                features['liquidity_trend'] = vol_5_mean / np.where(vol_20_mean == 0, 1, vol_20_mean)
                
                # Amihud illiquidity ratio
                abs_returns = features['returns_1d'].abs()
                volume_safe = np.where(data['Volume'] == 0, 1, data['Volume'])
                features['illiquidity'] = abs_returns / volume_safe
            
        if 'beta' in focus_areas:
            # Market beta features
            if 'momentum_20d' not in features:
                features['momentum_20d'] = data['Close'].pct_change(20)
            features['high_beta_score'] = features['volatility_20d'] * features['momentum_20d'].abs()
            
            # Beta change proxy
            features['beta_momentum'] = features['volatility_5d'] - features['volatility_20d']
            
        if 'sentiment' in focus_areas:
            # Price-based sentiment proxies
            features['sentiment_momentum'] = features['returns_5d'] - features['returns_20d']
            features['sentiment_acceleration'] = features['returns_1d'] - features['returns_5d']
            
        if 'seasonality' in focus_areas:
            # Seasonal features
            features['day_of_week'] = pd.to_datetime(data.index).dayofweek
            features['day_of_month'] = pd.to_datetime(data.index).day
            features['month'] = pd.to_datetime(data.index).month
            features['quarter'] = pd.to_datetime(data.index).quarter
            
        # Clean up features
        print(f"    DEBUG: Cleaning up features...")
        print(f"    DEBUG: Features shape before cleanup: {features.shape}")
        print(f"    DEBUG: Features with inf values: {features.columns[(features == np.inf).any()].tolist()}")
        print(f"    DEBUG: Features with -inf values: {features.columns[(features == -np.inf).any()].tolist()}")
        print(f"    DEBUG: Features with NaN values: {features.columns[features.isna().any()].tolist()}")
        
        features = features.replace([np.inf, -np.inf], np.nan)
        features = features.fillna(method='ffill', limit=5).fillna(0)
        
        print(f"    DEBUG: Features shape after cleanup: {features.shape}")
        print(f"    DEBUG: Final feature columns: {features.columns.tolist()}")
        print(f"    DEBUG: Feature creation completed successfully for {ticker}")
        
        return features
    
    def train_regime_models(self, regime: str, train_data: Dict[str, pd.DataFrame], 
                      target_type: str = 'direction') -> Dict:
        """
        Train multiple models for a specific regime
    
        Args:
            regime: Market regime
            train_data: Dictionary of ticker -> price data
            target_type: 'direction' for classification, 'returns' for regression
        
        Returns:
            Dictionary of trained models and performance metrics
        """
        print(f"\n🔧 Training models for {regime} regime...")
    
        # Prepare combined training data
        X_combined = []
        y_combined = []
        successful_tickers = 0
        failed_tickers = []
    
        print(f"  📊 Processing {len(train_data)} tickers...")
    
        for ticker, data in tqdm(train_data.items(), desc="  Creating features"):
            try:
                print(f"\n  DEBUG: Processing ticker {ticker}")
                print(f"  DEBUG: Data shape: {data.shape}")
            
                # Create features
                features = self.create_regime_specific_features(data, regime, ticker)
                print(f"  DEBUG: Features created, shape: {features.shape}")
            
                # Create target
                horizon = self.model_configs[regime]['target_horizon']
                print(f"  DEBUG: Target horizon: {horizon}")
            
                # Get close prices properly
                if 'Close' in data.columns:
                    close_prices = data['Close']
                else:
                    # Already handled in feature creation
                    close_prices = data.iloc[:, 0]
            
                if target_type == 'direction':
                    # Classification target - looking forward 'horizon' days
                    # Calculate returns first
                    future_returns = close_prices.pct_change(horizon).shift(-horizon)
                
                    # Create binary target (1 for positive, 0 for negative/zero)
                    # FIX: Create target as a Series with the same index as data
                    target = pd.Series(0, index=data.index, dtype=int)
                
                    # Use .loc for proper indexing
                    positive_returns_mask = future_returns > 0
                    positive_returns_mask = positive_returns_mask.fillna(False)
                    target.loc[positive_returns_mask] = 1
                
                    print(f"  DEBUG: Created classification target")
                    print(f"  DEBUG: Future returns shape: {future_returns.shape}")
                    print(f"  DEBUG: Future returns non-NaN: {future_returns.notna().sum()}")
                    print(f"  DEBUG: Target value counts: {target.value_counts().to_dict()}")
                else:
                    # Regression target
                    target = close_prices.pct_change(horizon).shift(-horizon)
                    print(f"  DEBUG: Created regression target")
            
                # Ensure target is a Series with proper index
                if isinstance(target, pd.DataFrame):
                    target = target.iloc[:, 0]
            
                # Convert target to DataFrame to ensure proper alignment
                target_df = pd.DataFrame({'target': target}, index=data.index)
                print(f"  DEBUG: Target shape: {target_df.shape}")
                print(f"  DEBUG: Target NaN count: {target_df['target'].isna().sum()}")
                print(f"  DEBUG: Expected NaN count (last {horizon} values): {horizon}")
                print(f"  DEBUG: First few target values: {target_df['target'].head(10).values}")
                print(f"  DEBUG: Last few target values: {target_df['target'].tail(10).values}")
            
                # Align features and target - Remove rows with NaN
                features_nan = features.isna().any(axis=1)
                target_nan = target_df['target'].isna()
            
                # Create valid index mask
                valid_idx = ~(features_nan | target_nan)
            
                print(f"  DEBUG: Features with NaN (rows): {features_nan.sum()}")
                print(f"  DEBUG: Target with NaN: {target_nan.sum()}")
                print(f"  DEBUG: Valid rows: {valid_idx.sum()}")
            
                # Only add if we have valid data
                if valid_idx.sum() > 0:
                    X_combined.append(features[valid_idx])
                    y_combined.append(target_df['target'][valid_idx])
                    successful_tickers += 1
                    print(f"  DEBUG: Successfully processed {ticker}")
                else:
                    failed_tickers.append(ticker)
                    print(f"  DEBUG: No valid data for {ticker}")
                
            except Exception as e:
                print(f"  ⚠️ Error processing {ticker}: {str(e)}")
                print(f"  ERROR type: {type(e)}")
                import traceback
                traceback.print_exc()
                failed_tickers.append(ticker)
                continue
    
        print(f"\n  DEBUG: Successfully processed {successful_tickers} tickers")
        print(f"  DEBUG: Failed tickers: {failed_tickers}")
    
        if not X_combined:
            print(f"  ⚠️ No valid training data for {regime}")
            return {
                'models': {},
                'performances': {},
                'best_model': None,
                'scaler': None
            }
    
        # Combine all data
        print(f"\n  DEBUG: Combining data from all tickers...")
        X = pd.concat(X_combined, axis=0)
        y = pd.concat(y_combined, axis=0)
    
        print(f"  DEBUG: Combined X shape: {X.shape}")
        print(f"  DEBUG: Combined y shape: {y.shape}")
    
        # Double-check for NaN values in target
        nan_mask = y.isna()
        if nan_mask.any():
            print(f"  ⚠️ Found {nan_mask.sum()} NaN values in target, removing...")
            X = X[~nan_mask]
            y = y[~nan_mask]
            print(f"  DEBUG: X shape after NaN removal: {X.shape}")
            print(f"  DEBUG: y shape after NaN removal: {y.shape}")
    
        # Ensure we have enough data
        if len(X) < 100:
            print(f"  ⚠️ Insufficient data for {regime} ({len(X)} samples)")
            return {
                'models': {},
                'performances': {},
                'best_model': None,
                'scaler': None
            }
    
        print(f"  ✓ Using {len(X)} samples for training")
    
        # Split data
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
    
        print(f"  DEBUG: Train set size: {len(X_train)}")
        print(f"  DEBUG: Test set size: {len(X_test)}")
    
        # Scale features
        print(f"  DEBUG: Scaling features...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
    
        print(f"  DEBUG: Scaled train shape: {X_train_scaled.shape}")
        print(f"  DEBUG: Scaled test shape: {X_test_scaled.shape}")
    
        # Store scaler
        self.feature_scalers[regime] = scaler
    
        # Train models
        models = {}
        performances = {}
    
        for model_name in self.model_configs[regime]['models']:
            print(f"\n  Training {model_name}...")
        
            try:
                if model_name == 'xgboost':
                    model = xgb.XGBClassifier(
                        n_estimators=200,
                        max_depth=6,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=42,
                        use_label_encoder=False,
                        eval_metric='logloss'
                    )
                elif model_name == 'lightgbm':
                    model = lgb.LGBMClassifier(
                        n_estimators=200,
                        max_depth=6,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=42,
                        verbose=-1
                    )
                elif model_name == 'catboost':
                    model = CatBoostClassifier(
                        iterations=200,
                        depth=6,
                        learning_rate=0.05,
                        random_state=42,
                        verbose=False
                    )
                elif model_name == 'random_forest':
                    model = RandomForestClassifier(
                        n_estimators=200,
                        max_depth=8,
                        min_samples_split=10,
                        random_state=42,
                        n_jobs=-1
                    )
                elif model_name == 'gradient_boosting':
                    model = GradientBoostingClassifier(
                        n_estimators=100,
                        max_depth=4,
                        learning_rate=0.1,
                        random_state=42
                    )
                elif model_name == 'mlp':
                    model = MLPClassifier(
                        hidden_layer_sizes=(100, 50, 25),
                        activation='relu',
                        solver='adam',
                        learning_rate='adaptive',
                        max_iter=500,
                        random_state=42
                    )   
                else:
                    continue
            
                print(f"    DEBUG: Training {model_name} model...")
                print(f"    DEBUG: y_train unique values: {np.unique(y_train)}")
                print(f"    DEBUG: y_train value counts: {pd.Series(y_train).value_counts()}")
            
                # Train model
                model.fit(X_train_scaled, y_train)
                print(f"    DEBUG: Model trained successfully")
            
                # Evaluate
                y_pred = model.predict(X_test_scaled)
                accuracy = accuracy_score(y_test, y_pred)
                precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=0)
            
                models[model_name] = model
                performances[model_name] = {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1': f1
                }
            
                print(f"    {model_name} - Accuracy: {accuracy:.3f}, F1: {f1:.3f}")
            
                # Get feature importance
                if hasattr(model, 'feature_importances_'):
                    importance = model.feature_importances_
                    feature_importance = dict(zip(X.columns, importance))
                    sorted_importance = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]
                    print(f"    Top features: {[f[0] for f in sorted_importance[:5]]}")
                
            except Exception as e:
                print(f"    ⚠️ Error training {model_name}: {str(e)}")
                print(f"    ERROR type: {type(e)}")
                import traceback
                traceback.print_exc()
                continue
    
        # Store models and performance
        self.regime_models[regime] = models
        self.model_performance[regime] = performances
    
        # Select best model
        if performances:
            best_model = max(performances.items(), key=lambda x: x[1]['f1'])[0]
            print(f"  ✅ Best model for {regime}: {best_model}")
        else:
            best_model = None
            print(f"  ⚠️ No models successfully trained for {regime}")
    
        return {
            'models': models,
            'performances': performances,
            'best_model': best_model,
            'scaler': scaler
        }
    def get_regime_specific_signals(self, regime: str, market_data: pd.DataFrame, 
                              tickers: List[str]) -> Dict[str, Dict]:
        """
        Generate trading signals using regime-specific models
    
        Args:
            regime: Current market regime
            market_data: Market-wide data
            tickers: List of tickers to analyze
        
        Returns:
            Dictionary of ticker -> signal information
        """
        signals = {}
    
        # Check if we have models for this regime
        if regime not in self.regime_models or not self.regime_models[regime]:
            print(f"  ⚠️ No models available for {regime} regime")
            return signals
    
        # Get the best model for this regime
        if regime in self.model_performance:
            performances = self.model_performance[regime]
            if performances:
                best_model_name = max(performances.items(), key=lambda x: x[1]['f1'])[0]
                best_model = self.regime_models[regime].get(best_model_name)
                print(f"  📊 Using {best_model_name} model for {regime} regime")
            else:
                best_model = None
        else:
            best_model = None
    
        if best_model is None:
            print(f"  ⚠️ No best model found for {regime} regime")
            return signals
    
        # Get scaler for this regime
        scaler = self.feature_scalers.get(regime)
        if scaler is None:
            print(f"  ⚠️ No feature scaler found for {regime} regime")
            return signals
    
        # Get all models for ensemble predictions
        all_models = self.regime_models[regime]
        config = self.model_configs[regime]
    
        # Process each ticker
        processed_count = 0
        for ticker in tickers[:20]:  # Limit to top 20 tickers
            if processed_count >= 10:  # Further limit to avoid too many API calls
                break
            
            try:
                # Get ticker's historical data from market_data
                # Assuming market_data is a dict of ticker -> DataFrame
                if isinstance(market_data, dict) and ticker in market_data:
                    ticker_data = market_data[ticker]
                else:
                    # Skip if we don't have data
                    continue
            
                # Ensure we have enough data
                if len(ticker_data) < 60:
                    continue
            
                # Create features for this ticker
                try:
                    features = self.create_regime_specific_features(ticker_data, regime, ticker)
                except Exception as e:
                    print(f"  ⚠️ Error creating features for {ticker}: {e}")
                    continue
            
                # Get the latest features (excluding NaN rows)
                valid_features = features.dropna()
                if len(valid_features) == 0:
                    continue
            
                # Use the most recent valid features
                latest_features = valid_features.iloc[-1:].copy()
            
                # Scale features
                try:
                    latest_features_scaled = scaler.transform(latest_features)
                except Exception as e:
                    print(f"  ⚠️ Error scaling features for {ticker}: {e}")
                    continue
            
                # Get predictions from all models
                predictions = []
                confidences = []
            
                for model_name, model in all_models.items():
                    try:
                        # Get prediction probability
                        pred_proba = model.predict_proba(latest_features_scaled)
                        prediction = model.predict(latest_features_scaled)[0]
                    
                        # Get confidence (probability of predicted class)
                        if len(pred_proba[0]) > 1:
                            confidence = pred_proba[0][1] if prediction == 1 else pred_proba[0][0]
                        else:
                            confidence = 0.5
                    
                        predictions.append(prediction)
                        confidences.append(confidence)
                    
                    except Exception as e:
                        print(f"  ⚠️ Error getting prediction from {model_name} for {ticker}: {e}")
                        continue
            
                if not predictions:
                    continue
            
            # Ensemble prediction
                avg_prediction = np.mean(predictions)
                avg_confidence = np.mean(confidences)
                model_agreement = np.std(predictions) if len(predictions) > 1 else 1.0
                model_agreement = 1.0 - model_agreement  # Convert to agreement score
            
                # Determine signal direction based on regime and prediction
                if avg_prediction > 0.6:
                    if regime in ['BULL_QUIET', 'BULL_VOLATILE', 'RECOVERY']:
                        direction = 'BUY'
                    elif regime in ['BEAR_QUIET', 'BEAR_VOLATILE', 'CRISIS']:
                        # In bear markets, strong signals might indicate shorts or defensive positions
                        direction = 'SELL' if avg_prediction > 0.8 else 'HOLD'
                    else:  # SIDEWAYS
                        direction = 'BUY'
                elif avg_prediction < 0.4:
                    direction = 'SELL'
                else:
                    direction = 'HOLD'
            
            # Calculate signal strength based on:
            # 1. Model confidence
            # 2. Model agreement
            # 3. Feature strength
                signal_strength = avg_confidence * model_agreement
            
            # Adjust strength based on regime
                if regime == 'CRISIS':
                # Be more conservative in crisis
                    signal_strength *= 0.7
                elif regime == 'RECOVERY':
                # Be more aggressive in recovery
                    signal_strength *= 1.2
            
            # Extract key feature values for additional context
                feature_values = latest_features.iloc[0].to_dict()
            
            # Create signal only if strong enough
                if signal_strength > 0.5 or (regime == 'CRISIS' and signal_strength > 0.3):
                    signals[ticker] = {
                        'direction': direction,
                        'strength': min(1.0, signal_strength),
                        'confidence': avg_confidence,
                        'model_agreement': model_agreement,
                        'holding_period': config['target_horizon'],
                        'risk_level': config['risk_level'],
                        'position_sizing': config['position_sizing'],
                        'predicted_by': best_model_name,
                        'ensemble_size': len(predictions),
                        'prediction_raw': avg_prediction,
                    # Add key features for decision context
                        'rsi_14': feature_values.get('rsi_14', 50),
                        'volatility_20d': feature_values.get('volatility_20d', 0.15),
                        'momentum_20d': feature_values.get('momentum_20d', 0),
                        'volume_ratio': feature_values.get('volume_ratio', 1.0),
                        'price_vs_sma20': feature_values.get('price_vs_sma20', 0)
                    }
                
                    processed_count += 1
                    print(f"  ✓ Signal for {ticker}: {direction} "
                        f"(strength: {signal_strength:.2f}, prediction: {avg_prediction:.2f})")
            
            except Exception as e:
                print(f"  ⚠️ Error generating signal for {ticker}: {e}")
                continue
    
        print(f"  📊 Generated {len(signals)} signals for {regime} regime")
        return signals
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI"""
        delta = prices.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        
        avg_gain = gain.rolling(window=period).mean()
        avg_loss = loss.rolling(window=period).mean()
        
        rs = avg_gain / np.where(avg_loss == 0, 1, avg_loss)
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_atr(self, data: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Average True Range"""
        if 'High' in data.columns and 'Low' in data.columns:
            high_low = data['High'] - data['Low']
            high_close = (data['High'] - data['Close'].shift()).abs()
            low_close = (data['Low'] - data['Close'].shift()).abs()
            ranges = pd.concat([high_low, high_close, low_close], axis=1)
            true_range = ranges.max(axis=1)
        else:
            true_range = (data['Close'] - data['Close'].shift()).abs()
        
        return true_range.rolling(period).mean()
    
    def _calculate_adx(self, data: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate ADX (simplified)"""
        if 'High' in data.columns and 'Low' in data.columns:
            plus_dm = data['High'].diff()
            minus_dm = -data['Low'].diff()
            plus_dm = plus_dm.clip(lower=0)
            minus_dm = minus_dm.clip(lower=0)
            
            tr = self._calculate_atr(data, 1)
            tr_mean = tr.rolling(period).mean()
            tr_mean = np.where(tr_mean == 0, 1, tr_mean)
            
            plus_di = 100 * (plus_dm.rolling(period).mean() / tr_mean)
            minus_di = 100 * (minus_dm.rolling(period).mean() / tr_mean)
            
            di_sum = np.where((plus_di + minus_di) == 0, 1, (plus_di + minus_di))
            dx = 100 * (plus_di - minus_di).abs() / di_sum
            adx = dx.rolling(period).mean()
        else:
            # Simplified version using just close prices
            returns = data['Close'].pct_change()
            adx = returns.rolling(period).std() * np.sqrt(252) * 100
        
        return adx
    
    def save_models(self, path: str):
        """Save all trained models"""
        import os
        os.makedirs(path, exist_ok=True)
        
        model_data = {
            'regime_models': {},
            'feature_scalers': {},
            'model_performance': self.model_performance,
            'model_configs': self.model_configs
        }
        
        # Save models
        for regime, models in self.regime_models.items():
            model_data['regime_models'][regime] = {}
            for model_name, model in models.items():
                model_filename = f"{path}/model_{regime}_{model_name}.pkl"
                joblib.dump(model, model_filename)
                model_data['regime_models'][regime][model_name] = model_filename
        
        # Save scalers
        for regime, scaler in self.feature_scalers.items():
            scaler_filename = f"{path}/scaler_{regime}.pkl"
            joblib.dump(scaler, scaler_filename)
            model_data['feature_scalers'][regime] = scaler_filename
        
        # Save metadata
        with open(f"{path}/model_metadata.json", 'w') as f:
            json.dump(model_data, f, indent=2)
        
        print(f"✅ Models saved to {path}")
    
    def load_models(self, path: str):
        """Load saved models"""
        with open(f"{path}/model_metadata.json", 'r') as f:
            model_data = json.load(f)
        
        # Load models
        self.regime_models = {}
        for regime, model_files in model_data['regime_models'].items():
            self.regime_models[regime] = {}
            for model_name, filename in model_files.items():
                self.regime_models[regime][model_name] = joblib.load(filename)
        
        # Load scalers
        self.feature_scalers = {}
        for regime, filename in model_data['feature_scalers'].items():
            self.feature_scalers[regime] = joblib.load(filename)
        
        # Load metadata
        self.model_performance = model_data['model_performance']
        self.model_configs = model_data['model_configs']
        
        print(f"✅ Models loaded from {path}")
    
    def _calculate_max_drawdown(self, prices: pd.Series, window: int) -> pd.Series:
        """Calculate rolling maximum drawdown"""
        rolling_max = prices.rolling(window).max()
        drawdown = (prices - rolling_max) / np.where(rolling_max == 0, 1, rolling_max)
        return drawdown