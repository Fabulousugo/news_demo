# ============================================================================
# ============================================================================
# File: updated_requirements.txt
# ============================================================================

flask == 2.3
.3
requests == 2.31
.0
transformers == 4.35
.0
torch == 2.0
.1
scikit - learn == 1.3
.0
numpy == 1.24
.3
pandas == 2.0
.3
nltk == 3.8
.1
textblob == 0.17
.1
sentence - transformers == 2.2
.2
python - dotenv == 1.0
.0
feedparser == 6.0
.10
urllib3 == 1.26
.16

# ============================================================================
# File: updated_.env.template
# ============================================================================


# ============================================================================
# File: updated_app.py (UPDATE the import statement)
# ============================================================================


# ============================================================================
# File: api_setup_guide.md
# ============================================================================

"""
# 🔑 Free API Keys Setup Guide

## 1. NewsAPI (REQUIRED) - 100% Free
- Website: https://newsapi.org/
- Plan: Free (1,000 requests/day)
- Setup: 30 seconds
- Sources: CNN, Fox News, BBC, Reuters, 80+ more

**Steps:**
1. Go to newsapi.org
2. Click "Get API Key"
3. Enter email and create account
4. Copy your API key
5. Add to .env file: `NEWS_API_KEY=your_key_here`

## 2. Guardian API (OPTIONAL) - 100% Free
- Website: https://open-platform.theguardian.com/
- Plan: Free (Unlimited requests!)
- Setup: 60 seconds (optional)
- Sources: Guardian UK, Guardian US

**Steps:**
1. Go to open-platform.theguardian.com/access/
2. Fill out simple form
3. Get API key instantly
4. Add to .env file: `GUARDIAN_API_KEY=your_key_here`
5. **OR** just use 'test' - it works for development!

## 3. New York Times (OPTIONAL) - Free Tier
- Website: https://developer.nytimes.com/
- Plan: Free (1,000 requests/day)
- Setup: 2 minutes
- Sources: NYTimes articles

**Steps:**
1. Go to developer.nytimes.com
2. Create account
3. Create new app
4. Copy API key
5. Add to .env file: `NYTIMES_API_KEY=your_key_here`

## 4. RSS Feeds (AUTOMATIC) - Always Free
- No setup required!
- Sources: BBC, Reuters, CNN, Fox, NPR, AP, WSJ
- Backup method when APIs fail

## 🎯 Minimum Setup (5 minutes):
Just get NewsAPI key - the system will work great with RSS feeds as backup!

## 🚀 Full Setup (10 minutes):
Get NewsAPI + Guardian keys for maximum source diversity and reliability.

## 💡 Pro Tips:
- Guardian API is completely unlimited and free
- RSS feeds provide automatic backup
- System gracefully handles missing API keys
- Mix of APIs ensures diverse political coverage
"""