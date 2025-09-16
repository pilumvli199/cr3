import os
import asyncio
import aiohttp
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Any
import json
from dataclasses import dataclass
import ta
from binance import Client
import requests

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class MarketData:
    symbol: str
    price: float
    volume: float
    change_24h: float
    klines: List
    volume_profile: Dict
    oi_data: Dict
    funding_rate: float
    long_short_ratio: float

class CryptoScanner:
    def __init__(self):
        # Environment variables
        self.openai_api_key = os.getenv('OPENAI_API_KEY')
        self.telegram_token = os.getenv('TELEGRAM_BOT_TOKEN')
        self.telegram_chat_id = os.getenv('TELEGRAM_CHAT_ID')
        self.binance_api_key = os.getenv('BINANCE_API_KEY', '')  # Can be empty for public data
        self.binance_secret = os.getenv('BINANCE_SECRET', '')   # Can be empty for public data
        
        # Binance client for public data
        self.client = Client(self.binance_api_key, self.binance_secret) if self.binance_api_key else None
        
        # Scanning configuration
        self.coins = ['BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'ADAUSDT', 'XRPUSDT', 
                     'SOLUSDT', 'DOTUSDT', 'MATICUSDT', 'AVAXUSDT', 'LINKUSDT', 'LTCUSDT']
        self.scan_interval = 30 * 60  # 30 minutes
        self.running = True
        
        # Performance tracking
        self.predictions = []

    async def get_fear_greed_index(self) -> float:
        """Get Fear & Greed Index from alternative.me API"""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get('https://api.alternative.me/fng/') as response:
                    data = await response.json()
                    return float(data['data'][0]['value'])
        except Exception as e:
            logger.error(f"Error fetching Fear & Greed Index: {e}")
            return 50.0

    def get_binance_klines(self, symbol: str, interval: str, limit: int = 100) -> List:
        """Get candlestick data from Binance"""
        try:
            url = "https://api.binance.com/api/v3/klines"
            params = {
                'symbol': symbol,
                'interval': interval,
                'limit': limit
            }
            response = requests.get(url, params=params)
            return response.json()
        except Exception as e:
            logger.error(f"Error fetching klines for {symbol}: {e}")
            return []

    def get_funding_rate(self, symbol: str) -> float:
        """Get funding rate from Binance Futures"""
        try:
            url = "https://fapi.binance.com/fapi/v1/premiumIndex"
            params = {'symbol': symbol}
            response = requests.get(url, params=params)
            data = response.json()
            return float(data['lastFundingRate']) * 100  # Convert to percentage
        except Exception as e:
            logger.error(f"Error fetching funding rate for {symbol}: {e}")
            return 0.0

    def get_open_interest_data(self, symbol: str) -> Dict:
        """Get Open Interest data"""
        try:
            # Open Interest
            oi_url = "https://fapi.binance.com/fapi/v1/openInterest"
            oi_response = requests.get(oi_url, params={'symbol': symbol})
            oi_data = oi_response.json()
            
            # Long/Short Ratio
            ratio_url = "https://fapi.binance.com/fapi/v1/globalLongShortAccountRatio"
            ratio_params = {
                'symbol': symbol,
                'period': '1d',
                'limit': 1
            }
            ratio_response = requests.get(ratio_url, params=ratio_params)
            ratio_data = ratio_response.json()
            
            return {
                'open_interest': float(oi_data['openInterest']),
                'long_short_ratio': float(ratio_data[0]['longShortRatio']) if ratio_data else 1.0
            }
        except Exception as e:
            logger.error(f"Error fetching OI data for {symbol}: {e}")
            return {'open_interest': 0.0, 'long_short_ratio': 1.0}

    def calculate_volume_profile(self, klines: List) -> Dict:
        """Calculate Volume Profile (POC, VAH, VAL)"""
        try:
            df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 
                                             'close_time', 'quote_volume', 'trades', 'taker_buy_base', 
                                             'taker_buy_quote', 'ignore'])
            
            df[['open', 'high', 'low', 'close', 'volume']] = df[['open', 'high', 'low', 'close', 'volume']].astype(float)
            
            # Create price levels and calculate volume at each level
            price_levels = {}
            for _, row in df.iterrows():
                # Simplified volume profile - distribute volume across OHLC
                prices = [row['open'], row['high'], row['low'], row['close']]
                vol_per_price = row['volume'] / 4
                
                for price in prices:
                    price_level = round(price, 2)
                    price_levels[price_level] = price_levels.get(price_level, 0) + vol_per_price
            
            # Find Point of Control (highest volume)
            poc = max(price_levels, key=price_levels.get)
            
            # Sort by volume to find Value Area
            sorted_levels = sorted(price_levels.items(), key=lambda x: x[1], reverse=True)
            total_volume = sum(price_levels.values())
            value_area_volume = total_volume * 0.68  # 68% of volume
            
            current_volume = 0
            value_area_prices = []
            for price, volume in sorted_levels:
                current_volume += volume
                value_area_prices.append(price)
                if current_volume >= value_area_volume:
                    break
            
            val = min(value_area_prices) if value_area_prices else poc
            vah = max(value_area_prices) if value_area_prices else poc
            
            return {
                'poc': poc,
                'val': val,
                'vah': vah,
                'volume_distribution': dict(list(sorted_levels)[:10])  # Top 10 levels
            }
        except Exception as e:
            logger.error(f"Error calculating volume profile: {e}")
            return {'poc': 0, 'val': 0, 'vah': 0, 'volume_distribution': {}}

    def get_multi_timeframe_data(self, symbol: str) -> Dict:
        """Get multi-timeframe data"""
        timeframes = {
            '15m': 50,
            '30m': 100,
            '1h': 50,
            '4h': 25,
            '1d': 10
        }
        
        mtf_data = {}
        for tf, limit in timeframes.items():
            klines = self.get_binance_klines(symbol, tf, limit)
            if klines:
                df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 
                                                 'close_time', 'quote_volume', 'trades', 'taker_buy_base', 
                                                 'taker_buy_quote', 'ignore'])
                df[['open', 'high', 'low', 'close', 'volume']] = df[['open', 'high', 'low', 'close', 'volume']].astype(float)
                
                # Calculate basic indicators
                df['rsi'] = ta.momentum.RSIIndicator(df['close']).rsi()
                df['macd'] = ta.trend.MACD(df['close']).macd()
                df['macd_signal'] = ta.trend.MACD(df['close']).macd_signal()
                
                # Trend analysis
                sma_20 = ta.trend.SMAIndicator(df['close'], window=20).sma()
                current_price = df['close'].iloc[-1]
                trend = 'bullish' if current_price > sma_20.iloc[-1] else 'bearish'
                
                mtf_data[tf] = {
                    'trend': trend,
                    'rsi': df['rsi'].iloc[-1],
                    'macd': df['macd'].iloc[-1],
                    'macd_signal': df['macd_signal'].iloc[-1],
                    'current_price': current_price,
                    'volume_avg': df['volume'].tail(20).mean()
                }
        
        return mtf_data

    def calculate_correlation_matrix(self, symbols: List[str]) -> Dict:
        """Calculate correlation between coins"""
        try:
            price_data = {}
            for symbol in symbols[:5]:  # Limit to 5 coins for correlation
                klines = self.get_binance_klines(symbol, '1h', 50)
                if klines:
                    prices = [float(k[4]) for k in klines]  # Close prices
                    price_data[symbol] = prices
            
            if len(price_data) >= 2:
                df = pd.DataFrame(price_data)
                correlation_matrix = df.corr().to_dict()
                return correlation_matrix
            return {}
        except Exception as e:
            logger.error(f"Error calculating correlation: {e}")
            return {}

    async def analyze_with_openai(self, market_data: MarketData, fear_greed: float, mtf_data: Dict, correlation: Dict) -> Dict:
        """Analyze market data using OpenAI"""
        try:
            # Prepare analysis prompt
            prompt = f"""
Multi-layer Crypto Analysis for {market_data.symbol}:

CURRENT MARKET:
- Price: ${market_data.price:.4f}
- 24h Change: {market_data.change_24h:.2f}%
- Volume: {market_data.volume:,.0f}
- Funding Rate: {market_data.funding_rate:.4f}%
- Long/Short Ratio: {market_data.long_short_ratio:.2f}

MULTI-TIMEFRAME:
- 15min trend: {mtf_data.get('15m', {}).get('trend', 'neutral')}
- 30min RSI: {mtf_data.get('30m', {}).get('rsi', 50):.1f}
- 1h trend: {mtf_data.get('1h', {}).get('trend', 'neutral')}
- 4h trend: {mtf_data.get('4h', {}).get('trend', 'neutral')}

VOLUME PROFILE:
- POC: ${market_data.volume_profile.get('poc', 0):.4f}
- Value Area: ${market_data.volume_profile.get('val', 0):.4f} - ${market_data.volume_profile.get('vah', 0):.4f}

MARKET SENTIMENT:
- Fear & Greed Index: {fear_greed:.0f}/100
- Open Interest: {market_data.oi_data.get('open_interest', 0):,.0f}

CORRELATION:
- Market correlation strength: {len([k for k, v in correlation.items() if abs(v.get(market_data.symbol, 0)) > 0.7])} coins highly correlated

Provide analysis in this format:
TREND: [bullish/bearish/neutral]
CONFIDENCE: [1-10]
KEY_LEVELS: Support: $X.XX, Resistance: $X.XX
RISK_LEVEL: [1-10]
REASONING: [2 lines max]
TIMEFRAME: [short/medium/long term outlook]
"""

            # Make API call to OpenAI
            headers = {
                'Authorization': f'Bearer {self.openai_api_key}',
                'Content-Type': 'application/json'
            }
            
            data = {
                'model': 'gpt-4o-mini',
                'messages': [
                    {'role': 'user', 'content': prompt}
                ],
                'max_tokens': 200,
                'temperature': 0.3
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.post('https://api.openai.com/v1/chat/completions', 
                                      headers=headers, json=data) as response:
                    result = await response.json()
                    
                    if 'choices' in result:
                        analysis_text = result['choices'][0]['message']['content']
                        return self.parse_analysis(analysis_text)
                    else:
                        logger.error(f"OpenAI API error: {result}")
                        return self.fallback_analysis(market_data)
                        
        except Exception as e:
            logger.error(f"Error in OpenAI analysis: {e}")
            return self.fallback_analysis(market_data)

    def parse_analysis(self, analysis_text: str) -> Dict:
        """Parse OpenAI analysis response"""
        try:
            lines = analysis_text.strip().split('\n')
            analysis = {}
            
            for line in lines:
                if 'TREND:' in line:
                    analysis['trend'] = line.split('TREND:')[1].strip()
                elif 'CONFIDENCE:' in line:
                    analysis['confidence'] = int(line.split('CONFIDENCE:')[1].strip())
                elif 'KEY_LEVELS:' in line:
                    analysis['key_levels'] = line.split('KEY_LEVELS:')[1].strip()
                elif 'RISK_LEVEL:' in line:
                    analysis['risk_level'] = int(line.split('RISK_LEVEL:')[1].strip())
                elif 'REASONING:' in line:
                    analysis['reasoning'] = line.split('REASONING:')[1].strip()
                elif 'TIMEFRAME:' in line:
                    analysis['timeframe'] = line.split('TIMEFRAME:')[1].strip()
            
            return analysis
        except Exception as e:
            logger.error(f"Error parsing analysis: {e}")
            return {
                'trend': 'neutral',
                'confidence': 5,
                'key_levels': 'Unable to determine',
                'risk_level': 5,
                'reasoning': 'Analysis parsing failed',
                'timeframe': 'unknown'
            }

    def fallback_analysis(self, market_data: MarketData) -> Dict:
        """Fallback technical analysis when OpenAI fails"""
        try:
            # Simple technical analysis
            klines = market_data.klines[-20:]  # Last 20 candles
            df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 
                                             'close_time', 'quote_volume', 'trades', 'taker_buy_base', 
                                             'taker_buy_quote', 'ignore'])
            df[['close', 'volume']] = df[['close', 'volume']].astype(float)
            
            # Calculate RSI
            rsi = ta.momentum.RSIIndicator(df['close']).rsi().iloc[-1]
            
            # Determine trend
            if market_data.change_24h > 3:
                trend = 'bullish'
                confidence = 7
            elif market_data.change_24h < -3:
                trend = 'bearish' 
                confidence = 7
            else:
                trend = 'neutral'
                confidence = 5
                
            return {
                'trend': trend,
                'confidence': confidence,
                'key_levels': f"RSI: {rsi:.1f}",
                'risk_level': 6 if abs(market_data.change_24h) > 5 else 4,
                'reasoning': f"24h change: {market_data.change_24h:.2f}%, RSI: {rsi:.1f}",
                'timeframe': 'short-term based on technical indicators'
            }
        except Exception as e:
            logger.error(f"Fallback analysis error: {e}")
            return {
                'trend': 'neutral',
                'confidence': 3,
                'key_levels': 'Unable to calculate',
                'risk_level': 5,
                'reasoning': 'Technical analysis failed',
                'timeframe': 'unknown'
            }

    async def send_telegram_alert(self, message: str):
        """Send alert to Telegram"""
        try:
            url = f"https://api.telegram.org/bot{self.telegram_token}/sendMessage"
            data = {
                'chat_id': self.telegram_chat_id,
                'text': message,
                'parse_mode': 'HTML'
            }
            
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=data) as response:
                    if response.status == 200:
                        logger.info("Telegram alert sent successfully")
                    else:
                        logger.error(f"Failed to send Telegram alert: {response.status}")
        except Exception as e:
            logger.error(f"Error sending Telegram alert: {e}")

    def format_alert_message(self, symbol: str, analysis: Dict, market_data: MarketData, fear_greed: float) -> str:
        """Format alert message for Telegram"""
        emoji_map = {
            'bullish': '🟢',
            'bearish': '🔴', 
            'neutral': '🟡'
        }
        
        trend_emoji = emoji_map.get(analysis.get('trend', 'neutral'), '🟡')
        confidence_stars = '⭐' * min(analysis.get('confidence', 5), 5)
        
        message = f"""
{trend_emoji} <b>{symbol}</b> Analysis

💰 <b>Price:</b> ${market_data.price:.4f}
📊 <b>24h Change:</b> {market_data.change_24h:+.2f}%
📈 <b>Trend:</b> {analysis.get('trend', 'neutral').upper()}
🎯 <b>Confidence:</b> {confidence_stars} ({analysis.get('confidence', 5)}/10)

🔑 <b>Key Levels:</b>
{analysis.get('key_levels', 'N/A')}

⚠️ <b>Risk Level:</b> {analysis.get('risk_level', 5)}/10
⏰ <b>Timeframe:</b> {analysis.get('timeframe', 'N/A')}

💡 <b>Analysis:</b>
{analysis.get('reasoning', 'No reasoning available')}

📊 <b>Market Data:</b>
• Volume: {market_data.volume:,.0f}
• Funding: {market_data.funding_rate:.4f}%
• L/S Ratio: {market_data.long_short_ratio:.2f}
• Fear & Greed: {fear_greed:.0f}/100

🕐 {datetime.now().strftime('%H:%M:%S')}
        """
        return message.strip()

    async def scan_single_coin(self, symbol: str, fear_greed: float, correlation: Dict) -> None:
        """Scan a single coin"""
        try:
            logger.info(f"Scanning {symbol}...")
            
            # Get market data
            ticker_url = f"https://api.binance.com/api/v3/ticker/24hr?symbol={symbol}"
            async with aiohttp.ClientSession() as session:
                async with session.get(ticker_url) as response:
                    ticker_data = await response.json()
            
            # Get candlestick data
            klines = self.get_binance_klines(symbol, '30m', 100)
            if not klines:
                logger.warning(f"No klines data for {symbol}")
                return
                
            # Get additional data
            volume_profile = self.calculate_volume_profile(klines)
            funding_rate = self.get_funding_rate(symbol)
            oi_data = self.get_open_interest_data(symbol)
            mtf_data = self.get_multi_timeframe_data(symbol)
            
            # Create MarketData object
            market_data = MarketData(
                symbol=symbol,
                price=float(ticker_data['lastPrice']),
                volume=float(ticker_data['volume']),
                change_24h=float(ticker_data['priceChangePercent']),
                klines=klines,
                volume_profile=volume_profile,
                oi_data=oi_data,
                funding_rate=funding_rate,
                long_short_ratio=oi_data.get('long_short_ratio', 1.0)
            )
            
            # Analyze with OpenAI
            analysis = await self.analyze_with_openai(market_data, fear_greed, mtf_data, correlation)
            
            # Send alert if significant
            if analysis.get('confidence', 0) >= 7 or abs(market_data.change_24h) >= 5:
                message = self.format_alert_message(symbol, analysis, market_data, fear_greed)
                await self.send_telegram_alert(message)
            
            # Log prediction for backtesting
            self.predictions.append({
                'timestamp': datetime.now(),
                'symbol': symbol,
                'prediction': analysis.get('trend', 'neutral'),
                'confidence': analysis.get('confidence', 5),
                'price': market_data.price
            })
            
            logger.info(f"✅ {symbol} scan completed - Trend: {analysis.get('trend', 'neutral')}, Confidence: {analysis.get('confidence', 5)}/10")
            
        except Exception as e:
            logger.error(f"Error scanning {symbol}: {e}")

    async def run_scan_cycle(self):
        """Run one complete scan cycle"""
        try:
            logger.info("🔍 Starting scan cycle...")
            
            # Get market sentiment data
            fear_greed = await self.get_fear_greed_index()
            logger.info(f"Fear & Greed Index: {fear_greed}")
            
            # Calculate correlation matrix
            correlation = self.calculate_correlation_matrix(self.coins)
            
            # Scan all coins
            tasks = []
            for coin in self.coins:
                task = self.scan_single_coin(coin, fear_greed, correlation)
                tasks.append(task)
            
            await asyncio.gather(*tasks)
            
            logger.info("✅ Scan cycle completed")
            
            # Send summary every 4 hours (8 cycles)
            if len(self.predictions) % (8 * len(self.coins)) == 0:
                await self.send_performance_summary()
                
        except Exception as e:
            logger.error(f"Error in scan cycle: {e}")

    async def send_performance_summary(self):
        """Send performance summary"""
        try:
            if not self.predictions:
                return
                
            recent_predictions = self.predictions[-100:]  # Last 100 predictions
            
            # Calculate basic stats
            total_predictions = len(recent_predictions)
            bullish_count = len([p for p in recent_predictions if p['prediction'] == 'bullish'])
            bearish_count = len([p for p in recent_predictions if p['prediction'] == 'bearish'])
            neutral_count = total_predictions - bullish_count - bearish_count
            
            summary = f"""
📊 <b>Scanner Performance Summary</b>

📈 <b>Last {total_predictions} Predictions:</b>
🟢 Bullish: {bullish_count} ({bullish_count/total_predictions*100:.1f}%)
🔴 Bearish: {bearish_count} ({bearish_count/total_predictions*100:.1f}%)
🟡 Neutral: {neutral_count} ({neutral_count/total_predictions*100:.1f}%)

⭐ <b>Average Confidence:</b> {sum([p['confidence'] for p in recent_predictions])/total_predictions:.1f}/10

🔍 <b>Most Active Coins:</b>
{', '.join(list(set([p['symbol'] for p in recent_predictions[-20:]])))}

🕐 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
            """
            
            await self.send_telegram_alert(summary.strip())
            
        except Exception as e:
            logger.error(f"Error sending performance summary: {e}")

    async def start_scanner(self):
        """Start the continuous scanner"""
        logger.info("🚀 Starting Crypto Market Scanner Bot...")
        
        # Send startup message
        startup_msg = f"""
🤖 <b>Crypto Scanner Bot Started!</b>

📊 Monitoring {len(self.coins)} coins
⏰ Scan interval: {self.scan_interval//60} minutes
🎯 Features: Multi-timeframe, Volume Profile, OI Analysis
🧠 AI-powered analysis with GPT-4o Mini

Happy Trading! 🚀
        """
        await self.send_telegram_alert(startup_msg.strip())
        
        while self.running:
            try:
                await self.run_scan_cycle()
                logger.info(f"💤 Sleeping for {self.scan_interval//60} minutes...")
                await asyncio.sleep(self.scan_interval)
                
            except KeyboardInterrupt:
                logger.info("🛑 Scanner stopped by user")
                self.running = False
                break
            except Exception as e:
                logger.error(f"Unexpected error in main loop: {e}")
                await asyncio.sleep(60)  # Sleep 1 minute on error

if __name__ == "__main__":
    # Validate environment variables
    required_env_vars = ['OPENAI_API_KEY', 'TELEGRAM_BOT_TOKEN', 'TELEGRAM_CHAT_ID']
    missing_vars = [var for var in required_env_vars if not os.getenv(var)]
    
    if missing_vars:
        logger.error(f"❌ Missing required environment variables: {', '.join(missing_vars)}")
        exit(1)
    
    # Start the scanner
    scanner = CryptoScanner()
    asyncio.run(scanner.start_scanner())
