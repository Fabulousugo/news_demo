import requests
import time
import feedparser
from datetime import datetime, timedelta
from urllib.parse import quote_plus
import json
from config import Config


class EnhancedNewsCollector:
    def __init__(self):
        self.news_api_key = Config.NEWS_API_KEY
        self.guardian_api_key = Config.GUARDIAN_API_KEY
        self.nytimes_api_key = Config.NYTIMES_API_KEY

        # API endpoints
        self.news_api_url = "https://newsapi.org/v2"
        self.guardian_api_url = "https://content.guardianapis.com"
        self.nytimes_api_url = "https://api.nytimes.com/svc"

        # RSS feeds for backup and additional sources
        self.rss_feeds = {
            'bbc': 'http://feeds.bbci.co.uk/news/rss.xml',
            'reuters': 'http://feeds.reuters.com/reuters/topNews',
            'cnn': 'http://rss.cnn.com/rss/edition.rss',
            'fox': 'http://feeds.foxnews.com/foxnews/latest',
            'npr': 'https://feeds.npr.org/1001/rss.xml',
            'ap': 'https://feeds-prod-apnews.com/ap/business',
            'wall_street_journal': 'https://feeds.a.dj.com/rss/RSSWorldNews.xml'
        }

    def get_articles_by_topic(self, query, max_articles=25):
        """Collect articles from multiple sources about a topic"""
        print(f"🔍 Collecting articles about: {query}")
        all_articles = []

        # Collect from different APIs
        collectors = [
            ('NewsAPI', self._collect_from_newsapi),
            ('Guardian', self._collect_from_guardian),
            ('NYTimes', self._collect_from_nytimes),
            ('RSS Feeds', self._collect_from_rss)
        ]

        for source_name, collector_func in collectors:
            try:
                print(f"📡 Collecting from {source_name}...")
                articles = collector_func(query)
                print(f"✅ Found {len(articles)} articles from {source_name}")
                all_articles.extend(articles)
                time.sleep(0.5)  # Respect rate limits
            except Exception as e:
                print(f"⚠️ Error collecting from {source_name}: {e}")
                continue

        # Remove duplicates and limit results
        unique_articles = self._remove_duplicates(all_articles)
        limited_articles = unique_articles[:max_articles]

        print(f"🎯 Total unique articles collected: {len(limited_articles)}")
        return limited_articles

    def _collect_from_newsapi(self, query):
        """Collect from NewsAPI"""
        if not self.news_api_key or self.news_api_key == 'your_news_api_key_here':
            return []

        articles = []

        # Get articles from different political sources
        source_groups = {
            'left': ['cnn', 'msnbc', 'the-guardian-uk'],
            'center': ['reuters', 'bbc-news', 'associated-press'],
            'right': ['fox-news', 'wall-street-journal', 'new-york-post']
        }

        for political_lean, sources in source_groups.items():
            for source in sources:
                try:
                    url = f"{self.news_api_url}/everything"
                    params = {
                        'q': query,
                        'sources': source,
                        'apiKey': self.news_api_key,
                        'language': 'en',
                        'sortBy': 'relevancy',
                        'pageSize': 3,
                        'from': (datetime.now() - timedelta(days=7)).isoformat()
                    }

                    response = requests.get(url, params=params, timeout=10)
                    response.raise_for_status()
                    data = response.json()

                    for article in data.get('articles', []):
                        if article.get('title') and article.get('description'):
                            articles.append({
                                'title': article['title'],
                                'description': article['description'],
                                'content': article.get('content', ''),
                                'url': article['url'],
                                'source': article['source']['name'],
                                'published_at': article['publishedAt'],
                                'political_lean': political_lean,
                                'api_source': 'NewsAPI'
                            })

                    time.sleep(0.1)  # Rate limiting
                except Exception as e:
                    continue

        return articles

    def _collect_from_guardian(self, query):
        """Collect from Guardian API (completely free!)"""
        articles = []

        try:
            url = f"{self.guardian_api_url}/search"
            params = {
                'q': query,
                'api-key': self.guardian_api_key or 'test',  # Guardian allows 'test' for development
                'show-fields': 'headline,standfirst,body,thumbnail',
                'page-size': 10,
                'from-date': (datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d')
            }

            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            for item in data.get('response', {}).get('results', []):
                fields = item.get('fields', {})
                articles.append({
                    'title': fields.get('headline', item.get('webTitle', '')),
                    'description': fields.get('standfirst', fields.get('body', '')[:300] + '...'),
                    'content': fields.get('body', ''),
                    'url': item['webUrl'],
                    'source': 'The Guardian',
                    'published_at': item['webPublicationDate'],
                    'political_lean': 'left',  # Guardian is generally left-leaning
                    'api_source': 'Guardian'
                })

        except Exception as e:
            print(f"Guardian API error: {e}")

        return articles

    def _collect_from_nytimes(self, query):
        """Collect from New York Times API"""
        if not self.nytimes_api_key or self.nytimes_api_key == 'your_nytimes_api_key_here':
            return []

        articles = []

        try:
            url = f"{self.nytimes_api_url}/search/v2/articlesearch.json"
            params = {
                'q': query,
                'api-key': self.nytimes_api_key,
                'sort': 'relevance',
                'page': 0
            }

            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            for doc in data.get('response', {}).get('docs', [])[:5]:
                articles.append({
                    'title': doc.get('headline', {}).get('main', ''),
                    'description': doc.get('abstract', doc.get('lead_paragraph', '')),
                    'content': doc.get('lead_paragraph', ''),
                    'url': doc['web_url'],
                    'source': 'The New York Times',
                    'published_at': doc['pub_date'],
                    'political_lean': 'left',  # NYT is generally left-leaning
                    'api_source': 'NYTimes'
                })

        except Exception as e:
            print(f"NYTimes API error: {e}")

        return articles

    def _collect_from_rss(self, query):
        """Collect from RSS feeds as backup"""
        articles = []

        # RSS feed political mappings
        rss_politics = {
            'bbc': 'center',
            'reuters': 'center',
            'cnn': 'left',
            'fox': 'right',
            'npr': 'center',
            'ap': 'center',
            'wall_street_journal': 'right'
        }

        for feed_name, feed_url in self.rss_feeds.items():
            try:
                feed = feedparser.parse(feed_url)

                for entry in feed.entries[:3]:  # Limit to 3 per feed
                    # Simple keyword matching for relevance
                    title_content = (entry.get('title', '') + ' ' +
                                     entry.get('summary', '') + ' ' +
                                     entry.get('description', '')).lower()

                    if any(word in title_content for word in query.lower().split()):
                        articles.append({
                            'title': entry.get('title', ''),
                            'description': entry.get('summary', entry.get('description', ''))[:300],
                            'content': entry.get('summary', ''),
                            'url': entry.get('link', ''),
                            'source': feed_name.replace('_', ' ').title(),
                            'published_at': entry.get('published', ''),
                            'political_lean': rss_politics.get(feed_name, 'center'),
                            'api_source': 'RSS'
                        })

                time.sleep(0.2)  # Be respectful to RSS feeds

            except Exception as e:
                continue

        return articles

    def _remove_duplicates(self, articles):
        """Remove duplicate articles based on title similarity"""
        unique_articles = []
        seen_titles = set()

        for article in articles:
            title = article.get('title', '').lower().strip()

            # Simple duplicate detection based on title
            title_words = set(title.split())
            is_duplicate = False

            for seen_title in seen_titles:
                seen_words = set(seen_title.split())
                # If more than 70% of words overlap, consider it a duplicate
                if len(title_words & seen_words) / max(len(title_words), len(seen_words), 1) > 0.7:
                    is_duplicate = True
                    break

            if not is_duplicate and title:
                seen_titles.add(title)
                unique_articles.append(article)

        return unique_articles
