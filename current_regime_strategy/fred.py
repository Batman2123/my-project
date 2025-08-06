"""
FRED Macro Signals Module
Integrates Federal Reserve Economic Data for enhanced regime detection
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import warnings

warnings.filterwarnings('ignore')

class FREDMacroSignals:
    """
    Enhanced macro signal generation using FRED API
    """
    
    def __init__(self, fred_api_key: str):
        """
        Initialize FRED macro signals
        
        Args:
            fred_api_key: Your FRED API key
        """
        self.fred_api_key = fred_api_key
        self.base_url = "https://api.stlouisfed.org/fred"
        
        # Cache for FRED data
        self.fred_cache = {}
        
        # Key economic indicators
        self.key_indicators = {
            # VIX and Volatility
            'VIXCLS': 'VIX Close',
            'VXVCLS': 'VXV (3-month VIX)',
            
            # Interest Rates
            'DFF': 'Federal Funds Rate',
            'DGS10': '10-Year Treasury Rate',
            'DGS2': '2-Year Treasury Rate',
            'DGS3MO': '3-Month Treasury Rate',
            
            # Economic Indicators  
            'UNRATE': 'Unemployment Rate',
            'CPIAUCSL': 'Consumer Price Index',
            'GDP': 'Gross Domestic Product',
            'INDPRO': 'Industrial Production Index',
            
            # Market Indicators
            'DEXUSEU': 'USD/EUR Exchange Rate',
            'DCOILWTICO': 'WTI Oil Price',
            'GOLDAMGBD228NLBM': 'Gold Price',
            
            # Fed Policy
            'EFFR': 'Effective Federal Funds Rate',
            'FEDFUNDS': 'Federal Funds Target Rate'
        }
        
    def _make_fred_request(self, series_id: str, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        """Make FRED API request for a specific series"""
        cache_key = f"{series_id}_{start_date.strftime('%Y-%m-%d')}_{end_date.strftime('%Y-%m-%d')}"
        
        if cache_key in self.fred_cache:
            return self.fred_cache[cache_key]
        
        try:
            url = f"{self.base_url}/series/observations"
            params = {
                'series_id': series_id,
                'api_key': self.fred_api_key,
                'file_type': 'json',
                'start_date': start_date.strftime('%Y-%m-%d'),
                'end_date': end_date.strftime('%Y-%m-%d'),
                'sort_order': 'desc',
                'limit': 1000
            }
            
            response = requests.get(url, params=params)
            
            if response.status_code == 200:
                data = response.json()
                
                if 'observations' in data:
                    observations = data['observations']
                    
                    # Convert to DataFrame
                    df_data = []
                    for obs in observations:
                        if obs['value'] != '.':  # FRED uses '.' for missing values
                            try:
                                df_data.append({
                                    'date': pd.to_datetime(obs['date']),
                                    'value': float(obs['value'])
                                })
                            except (ValueError, TypeError):
                                continue
                    
                    if df_data:
                        df = pd.DataFrame(df_data)
                        df.set_index('date', inplace=True)
                        df.sort_index(inplace=True)
                        
                        self.fred_cache[cache_key] = df
                        return df
            
        except Exception as e:
            print(f"⚠️  FRED API error for {series_id}: {e}")
        
        # Return empty DataFrame if request fails
        return pd.DataFrame()
    
    def get_vix_term_structure_signals(self, current_date: datetime) -> Dict:
        """
        Get VIX term structure signals for enhanced crisis detection
        
        Args:
            current_date: Current trading date
            
        Returns:
            Dictionary with VIX term structure features
        """
        features = {}
        
        try:
            # Get VIX and VXV data
            start_date = current_date - timedelta(days=365)
            
            vix_data = self._make_fred_request('VIXCLS', start_date, current_date)
            vxv_data = self._make_fred_request('VXVCLS', start_date, current_date)
            
            if not vix_data.empty and not vxv_data.empty:
                # Get current values
                current_vix = vix_data['value'].iloc[-1] if len(vix_data) > 0 else 20
                current_vxv = vxv_data['value'].iloc[-1] if len(vxv_data) > 0 else 20
                
                # Term structure slope
                features['vix_term_structure_slope'] = (current_vxv - current_vix) / current_vix if current_vix > 0 else 0
                
                # VIX percentile (1-year lookback)
                if len(vix_data) > 50:
                    vix_values = vix_data['value'].values
                    vix_percentile = (vix_values < current_vix).sum() / len(vix_values) * 100
                    features['vix_percentile'] = vix_percentile
                else:
                    features['vix_percentile'] = 50
                
                # VIX momentum (10-day change)
                if len(vix_data) >= 10:
                    vix_10d_ago = vix_data['value'].iloc[-10]
                    features['vix_momentum'] = (current_vix - vix_10d_ago) / vix_10d_ago if vix_10d_ago > 0 else 0
                else:
                    features['vix_momentum'] = 0
                
                # Contango/Backwardation signal
                if current_vxv > current_vix * 1.05:
                    features['vix_regime'] = 'CONTANGO'
                    features['vix_regime_numeric'] = 1
                elif current_vxv < current_vix * 0.95:
                    features['vix_regime'] = 'BACKWARDATION'
                    features['vix_regime_numeric'] = -1
                else:
                    features['vix_regime'] = 'NEUTRAL'
                    features['vix_regime_numeric'] = 0
                
                # Crisis probability based on VIX term structure
                crisis_score = 0
                if current_vix > 30:
                    crisis_score += 0.3
                if features['vix_term_structure_slope'] < -0.1:  # Steep backwardation
                    crisis_score += 0.4
                if features['vix_percentile'] > 80:
                    crisis_score += 0.3
                
                features['vix_crisis_probability'] = min(1.0, crisis_score)
            
        except Exception as e:
            print(f"⚠️  Error getting VIX term structure: {e}")
        
        # Default values if API fails
        default_features = {
            'vix_term_structure_slope': 0.0,
            'vix_percentile': 50,
            'vix_momentum': 0.0,
            'vix_regime': 'NEUTRAL',
            'vix_regime_numeric': 0,
            'vix_crisis_probability': 0.2
        }
        
        for key, default_value in default_features.items():
            if key not in features:
                features[key] = default_value
        
        return features
    
    def get_yield_curve_signals(self, current_date: datetime) -> Dict:
        """
        Get yield curve signals for regime detection
        
        Args:
            current_date: Current trading date
            
        Returns:
            Dictionary with yield curve features
        """
        features = {}
        
        try:
            start_date = current_date - timedelta(days=365)
            
            # Get yield data
            ten_year = self._make_fred_request('DGS10', start_date, current_date)
            two_year = self._make_fred_request('DGS2', start_date, current_date)
            three_month = self._make_fred_request('DGS3MO', start_date, current_date)
            
            if not ten_year.empty and not two_year.empty:
                current_10y = ten_year['value'].iloc[-1] if len(ten_year) > 0 else 4.0
                current_2y = two_year['value'].iloc[-1] if len(two_year) > 0 else 3.5
                
                # 10-2 year spread
                features['yield_curve_10_2'] = current_10y - current_2y
                
                # Yield curve shape
                if features['yield_curve_10_2'] > 0.5:
                    features['yield_curve_shape'] = 'NORMAL'
                    features['yield_curve_numeric'] = 1
                elif features['yield_curve_10_2'] < -0.1:
                    features['yield_curve_shape'] = 'INVERTED'
                    features['yield_curve_numeric'] = -1
                else:
                    features['yield_curve_shape'] = 'FLAT'
                    features['yield_curve_numeric'] = 0
                
                # Yield curve momentum
                if len(ten_year) >= 20 and len(two_year) >= 20:
                    prev_10y = ten_year['value'].iloc[-20]
                    prev_2y = two_year['value'].iloc[-20]
                    prev_spread = prev_10y - prev_2y
                    features['yield_curve_momentum'] = features['yield_curve_10_2'] - prev_spread
                else:
                    features['yield_curve_momentum'] = 0
                
                # Add 3-month for complete curve analysis
                if not three_month.empty:
                    current_3m = three_month['value'].iloc[-1] if len(three_month) > 0 else 3.0
                    features['yield_curve_3m_10y'] = current_10y - current_3m
                    features['yield_curve_steepness'] = features['yield_curve_3m_10y'] / 10  # Normalize
                else:
                    features['yield_curve_3m_10y'] = 1.0
                    features['yield_curve_steepness'] = 0.1
                
                # Recession probability based on yield curve
                recession_score = 0
                if features['yield_curve_10_2'] < 0:
                    recession_score += 0.4
                if features['yield_curve_momentum'] < -0.2:
                    recession_score += 0.3
                if features['yield_curve_3m_10y'] < 0.5:
                    recession_score += 0.3
                
                features['recession_probability'] = min(1.0, recession_score)
            
        except Exception as e:
            print(f"⚠️  Error getting yield curve data: {e}")
        
        # Default values
        default_features = {
            'yield_curve_10_2': 0.5,
            'yield_curve_shape': 'NORMAL',
            'yield_curve_numeric': 1,
            'yield_curve_momentum': 0.0,
            'yield_curve_3m_10y': 1.0,
            'yield_curve_steepness': 0.1,
            'recession_probability': 0.2
        }
        
        for key, default_value in default_features.items():
            if key not in features:
                features[key] = default_value
        
        return features
    
    def get_fed_policy_signals(self, current_date: datetime) -> Dict:
        """
        Get Federal Reserve policy signals
        
        Args:
            current_date: Current trading date
            
        Returns:
            Dictionary with Fed policy features
        """
        features = {}
        
        try:
            start_date = current_date - timedelta(days=365)
            
            # Get Fed funds rate data
            fed_funds = self._make_fred_request('DFF', start_date, current_date)
            effective_rate = self._make_fred_request('EFFR', start_date, current_date)
            
            if not fed_funds.empty:
                current_rate = fed_funds['value'].iloc[-1] if len(fed_funds) > 0 else 2.0
                features['fed_funds_rate'] = current_rate
                
                # Fed policy stance
                if current_rate < 1.0:
                    features['fed_policy_stance'] = 'ACCOMMODATIVE'
                    features['fed_policy_numeric'] = -1
                elif current_rate > 4.0:
                    features['fed_policy_stance'] = 'RESTRICTIVE'
                    features['fed_policy_numeric'] = 1
                else:
                    features['fed_policy_stance'] = 'NEUTRAL'
                    features['fed_policy_numeric'] = 0
                
                # Rate change momentum
                if len(fed_funds) >= 90:  # 3 months
                    rate_3m_ago = fed_funds['value'].iloc[-90]
                    features['fed_rate_change_3m'] = current_rate - rate_3m_ago
                    
                    # Rate of change trend
                    if features['fed_rate_change_3m'] > 0.5:
                        features['fed_trend'] = 'TIGHTENING'
                    elif features['fed_rate_change_3m'] < -0.5:
                        features['fed_trend'] = 'EASING'
                    else:
                        features['fed_trend'] = 'STABLE'
                else:
                    features['fed_rate_change_3m'] = 0
                    features['fed_trend'] = 'STABLE'
                
                # Policy uncertainty (volatility of rate changes)
                if len(fed_funds) >= 30:
                    rate_changes = fed_funds['value'].diff().dropna()
                    if len(rate_changes) > 0:
                        features['fed_policy_uncertainty'] = abs(rate_changes.std())
                    else:
                        features['fed_policy_uncertainty'] = 0
                else:
                    features['fed_policy_uncertainty'] = 0
            
        except Exception as e:
            print(f"⚠️  Error getting Fed policy data: {e}")
        
        # Default values
        default_features = {
            'fed_funds_rate': 2.0,
            'fed_policy_stance': 'NEUTRAL',
            'fed_policy_numeric': 0,
            'fed_rate_change_3m': 0.0,
            'fed_trend': 'STABLE',
            'fed_policy_uncertainty': 0.1
        }
        
        for key, default_value in default_features.items():
            if key not in features:
                features[key] = default_value
        
        return features
    
    def get_economic_indicators(self, current_date: datetime) -> Dict:
        """
        Get key economic indicators
        
        Args:
            current_date: Current trading date
            
        Returns:
            Dictionary with economic features
        """
        features = {}
        
        try:
            start_date = current_date - timedelta(days=365)
            
            # Unemployment rate
            unemployment = self._make_fred_request('UNRATE', start_date, current_date)
            if not unemployment.empty:
                current_unemployment = unemployment['value'].iloc[-1] if len(unemployment) > 0 else 4.0
                features['unemployment_rate'] = current_unemployment
                
                # Unemployment trend
                if len(unemployment) >= 6:  # 6 months
                    unemployment_6m_ago = unemployment['value'].iloc[-6]
                    features['unemployment_change'] = current_unemployment - unemployment_6m_ago
                else:
                    features['unemployment_change'] = 0
            
            # Industrial production
            industrial_prod = self._make_fred_request('INDPRO', start_date, current_date)
            if not industrial_prod.empty and len(industrial_prod) >= 12:
                # Year-over-year industrial production growth
                current_ip = industrial_prod['value'].iloc[-1]
                ip_12m_ago = industrial_prod['value'].iloc[-12]
                features['industrial_production_yoy'] = (current_ip / ip_12m_ago - 1) * 100 if ip_12m_ago > 0 else 0
            else:
                features['industrial_production_yoy'] = 2.0  # Default moderate growth
            
            # Dollar strength (USD/EUR)
            usd_eur = self._make_fred_request('DEXUSEU', start_date, current_date)
            if not usd_eur.empty:
                current_usd_eur = usd_eur['value'].iloc[-1] if len(usd_eur) > 0 else 1.1
                
                # USD strength vs 6-month average
                if len(usd_eur) >= 120:  # 6 months of daily data
                    avg_6m = usd_eur['value'].tail(120).mean()
                    features['usd_strength'] = (current_usd_eur / avg_6m - 1) if avg_6m > 0 else 0
                else:
                    features['usd_strength'] = 0
            else:
                features['usd_strength'] = 0
            
            # Oil price momentum
            oil_price = self._make_fred_request('DCOILWTICO', start_date, current_date)
            if not oil_price.empty and len(oil_price) >= 30:
                current_oil = oil_price['value'].iloc[-1]
                oil_30d_ago = oil_price['value'].iloc[-30]
                features['oil_momentum'] = (current_oil / oil_30d_ago - 1) if oil_30d_ago > 0 else 0
            else:
                features['oil_momentum'] = 0
            
        except Exception as e:
            print(f"⚠️  Error getting economic indicators: {e}")
        
        # Default values
        default_features = {
            'unemployment_rate': 4.0,
            'unemployment_change': 0.0,
            'industrial_production_yoy': 2.0,
            'usd_strength': 0.0,
            'oil_momentum': 0.0
        }
        
        for key, default_value in default_features.items():
            if key not in features:
                features[key] = default_value
        
        return features
    
    def get_comprehensive_macro_signals(self, current_date: datetime) -> Dict:
        """
        Get all macro signals in one call
        
        Args:
            current_date: Current trading date
            
        Returns:
            Comprehensive dictionary with all macro features
        """
        all_features = {}
        
        try:
            # Get all signal types
            vix_signals = self.get_vix_term_structure_signals(current_date)
            yield_signals = self.get_yield_curve_signals(current_date)
            fed_signals = self.get_fed_policy_signals(current_date)
            econ_signals = self.get_economic_indicators(current_date)
            
            # Combine all features with FRED prefix
            all_features.update({f'fred_{k}': v for k, v in vix_signals.items()})
            all_features.update({f'fred_{k}': v for k, v in yield_signals.items()})
            all_features.update({f'fred_{k}': v for k, v in fed_signals.items()})
            all_features.update({f'fred_{k}': v for k, v in econ_signals.items()})
            
            # Create composite macro regime indicator
            macro_score = 0
            
            # Crisis indicators (negative for markets)
            if vix_signals.get('vix_crisis_probability', 0) > 0.5:
                macro_score -= 2
            if yield_signals.get('recession_probability', 0) > 0.5:
                macro_score -= 2
            if econ_signals.get('unemployment_change', 0) > 0.5:
                macro_score -= 1
            
            # Positive indicators
            if fed_signals.get('fed_policy_stance', '') == 'ACCOMMODATIVE':
                macro_score += 1
            if yield_signals.get('yield_curve_shape', '') == 'NORMAL':
                macro_score += 1
            if econ_signals.get('industrial_production_yoy', 0) > 2.0:
                macro_score += 1
            
            # Normalize to -1 to +1 scale
            all_features['fred_macro_regime_score'] = max(-1, min(1, macro_score / 3))
            
            # Regime classification
            if all_features['fred_macro_regime_score'] < -0.5:
                all_features['fred_macro_regime'] = 'CRISIS'
            elif all_features['fred_macro_regime_score'] > 0.5:
                all_features['fred_macro_regime'] = 'EXPANSIONARY'
            else:
                all_features['fred_macro_regime'] = 'NEUTRAL'
            
        except Exception as e:
            print(f"⚠️  Error getting comprehensive macro signals: {e}")
        
        return all_features
    
    def enhance_crisis_detection(self, current_date: datetime, current_vix: float) -> Dict:
        """
        Enhanced crisis detection using macro signals
        
        Args:
            current_date: Current trading date
            current_vix: Current VIX level
            
        Returns:
            Enhanced crisis detection signals
        """
        crisis_features = {}
        
        try:
            # Get macro signals
            macro_signals = self.get_comprehensive_macro_signals(current_date)
            
            # Enhanced crisis probability
            crisis_score = 0
            
            # VIX-based signals
            if current_vix > 30:
                crisis_score += 0.3
            elif current_vix > 25:
                crisis_score += 0.1
            
            # Macro-based signals
            crisis_score += macro_signals.get('fred_vix_crisis_probability', 0) * 0.3
            crisis_score += macro_signals.get('fred_recession_probability', 0) * 0.2
            
            # Fed policy signals
            if macro_signals.get('fred_fed_policy_stance', '') == 'RESTRICTIVE':
                crisis_score += 0.1
            
            # Yield curve signals
            if macro_signals.get('fred_yield_curve_shape', '') == 'INVERTED':
                crisis_score += 0.2
            
            crisis_features['enhanced_crisis_probability'] = min(1.0, crisis_score)
            
            # Crisis regime determination
            if crisis_features['enhanced_crisis_probability'] > 0.7:
                crisis_features['enhanced_market_regime'] = 'FULL_CRISIS'
            elif crisis_features['enhanced_crisis_probability'] > 0.4:
                crisis_features['enhanced_market_regime'] = 'PARTIAL_CRISIS'
            else:
                crisis_features['enhanced_market_regime'] = 'NORMAL'
            
            # Market stress level
            stress_components = [
                current_vix / 50,  # Normalize VIX
                macro_signals.get('fred_vix_crisis_probability', 0),
                macro_signals.get('fred_recession_probability', 0),
                macro_signals.get('fred_fed_policy_uncertainty', 0) * 10  # Scale up
            ]
            
            crisis_features['enhanced_market_stress'] = min(1.0, np.mean(stress_components))
            
        except Exception as e:
            print(f"⚠️  Error in enhanced crisis detection: {e}")
            # Fallback to basic VIX-based detection
            if current_vix > 30:
                crisis_features['enhanced_market_regime'] = 'PARTIAL_CRISIS'
                crisis_features['enhanced_crisis_probability'] = 0.6
                crisis_features['enhanced_market_stress'] = 0.6
            else:
                crisis_features['enhanced_market_regime'] = 'NORMAL'
                crisis_features['enhanced_crisis_probability'] = 0.2
                crisis_features['enhanced_market_stress'] = current_vix / 50
        
        return crisis_features
    
    def get_comprehensive_macro_signals(self, current_date: datetime) -> Dict:
        """
        Get all macro signals in one call
        
        Args:
            current_date: Current trading date
            
        Returns:
            Comprehensive dictionary with all macro features
        """
        all_features = {}
        
        try:
            # Get all signal types
            vix_signals = self.get_vix_term_structure_signals(current_date)
            yield_signals = self.get_yield_curve_signals(current_date)
            fed_signals = self.get_fed_policy_signals(current_date)
            econ_signals = self.get_economic_indicators(current_date)
            
            # Combine all features with FRED prefix
            all_features.update({f'fred_{k}': v for k, v in vix_signals.items()})
            all_features.update({f'fred_{k}': v for k, v in yield_signals.items()})
            all_features.update({f'fred_{k}': v for k, v in fed_signals.items()})
            all_features.update({f'fred_{k}': v for k, v in econ_signals.items()})
            
            # Create composite macro regime indicator
            macro_score = 0
            
            # Crisis indicators (negative for markets)
            if vix_signals.get('vix_crisis_probability', 0) > 0.5:
                macro_score -= 2
            if yield_signals.get('recession_probability', 0) > 0.5:
                macro_score -= 2
            if econ_signals.get('unemployment_change', 0) > 0.5:
                macro_score -= 1
            
            # Positive indicators
            if fed_signals.get('fed_policy_stance', '') == 'ACCOMMODATIVE':
                macro_score += 1
            if yield_signals.get('yield_curve_shape', '') == 'NORMAL':
                macro_score += 1
            if econ_signals.get('industrial_production_yoy', 0) > 2.0:
                macro_score += 1
            
            # Normalize to -1 to +1 scale
            all_features['fred_macro_regime_score'] = max(-1, min(1, macro_score / 3))
            
            # Regime classification
            if all_features['fred_macro_regime_score'] < -0.5:
                all_features['fred_macro_regime'] = 'CRISIS'
            elif all_features['fred_macro_regime_score'] > 0.5:
                all_features['fred_macro_regime'] = 'EXPANSIONARY'
            else:
                all_features['fred_macro_regime'] = 'NEUTRAL'
            
        except Exception as e:
            print(f"⚠️  Error getting comprehensive macro signals: {e}")
            # Return default values if everything fails
            all_features = {
                'fred_vix_term_structure_slope': 0.0,
                'fred_vix_percentile': 50,
                'fred_vix_momentum': 0.0,
                'fred_vix_regime': 'NEUTRAL',
                'fred_vix_regime_numeric': 0,
                'fred_vix_crisis_probability': 0.2,
                'fred_yield_curve_10_2': 0.5,
                'fred_yield_curve_shape': 'NORMAL',
                'fred_yield_curve_numeric': 1,
                'fred_yield_curve_momentum': 0.0,
                'fred_yield_curve_3m_10y': 1.0,
                'fred_yield_curve_steepness': 0.1,
                'fred_recession_probability': 0.2,
                'fred_fed_funds_rate': 2.0,
                'fred_fed_policy_stance': 'NEUTRAL',
                'fred_fed_policy_numeric': 0,
                'fred_fed_rate_change_3m': 0.0,
                'fred_fed_trend': 'STABLE',
                'fred_fed_policy_uncertainty': 0.1,
                'fred_unemployment_rate': 4.0,
                'fred_unemployment_change': 0.0,
                'fred_industrial_production_yoy': 2.0,
                'fred_usd_strength': 0.0,
                'fred_oil_momentum': 0.0,
                'fred_macro_regime_score': 0.0,
                'fred_macro_regime': 'NEUTRAL'
            }
        
        return all_features