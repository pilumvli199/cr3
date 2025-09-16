This package is a cleaned version for crypto-only deployment (NO Angel One / SmartAPI).
Files included:
- crypto_scanner_bot.py (unchanged)
- requirements_file.txt
- dockerfile.txt
- railway_config.json
- start.sh (run this to start)
- .env.example (no Angel One vars)

Make start.sh executable before deploy: chmod +x start.sh
Add required env vars in Railway dashboard (OPENAI_API_KEY, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID).
