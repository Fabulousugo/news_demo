import requests
import time
import feedparser
import hashlib
import pickle
import os
from datetime import datetime, timedelta
from urllib.parse import quote_plus, urlparse
from typing import List, Dict, Optional
import logging
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from config import Config


class RobustNewsCollector:
    def __init__(self):
        self.setup_apis()
        self.setup_caching()
        self.setup_logging()
        self.setup_rss_feeds()

    def setup_apis(self):
        """Initialize API configurations"""
        self.apis = {
            'newsapi': {
                'key': Config.NEWS_API_KEY,
                'url': "https://newsapi.org/v2",
                'rate_limit': 1000,  # requests per day
                'delay': 0.1
            },
            'guardian': {
                'key': Config.GUARDIAN_API_KEY or 'test',
                'url': "https://content.guardianapis.com",
                'rate_limit': float('inf'),  # unlimited
                'delay': 0.2
            },
            'nytimes': {
                'key': Config.NYTIMES_API_KEY,
                'url': "https://api.nytimes.com/svc",
                'rate_limit': 1000,
                'delay': 0.1
            }
        }

    def setup_caching(self):
        """Setup intelligent caching system"""
        self.cache_dir = "cache"
        os.makedirs(self.cache_dir, exist_ok=True)
        self.cache_ttl = 3600  # 1 hour cache TTL

    def setup_logging(self):
        """Setup comprehensive logging"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)

    def setup_rss_feeds(self):
        """Enhanced RSS feed configuration"""
        self.rss_feeds = {
            'bbc': {
                'url': 'http://feeds.bbci.co.uk/news/rss.xml',
                'political_lean': 'center',
                'reliability': 0.9
            },
            'reuters': {
                'url': 'http://feeds.reuters.com/reuters/topNews',
                'political_lean': 'center',
                'reliability': 0.95
            },
            'cnn': {
                'url': 'http://rss.cnn.com/rss/edition.rss',
                'political_lean': 'left',
                'reliability': 0.8
            },
            'fox': {
                'url': 'http://feeds.foxnews.com/foxnews/latest',
                'political_lean': 'right',
                'reliability': 0.7
            },
            'npr': {
                'url': 'https://feeds.npr.org/1001/rss.xml',
                'political_lean': 'center',
                'reliability': 0.85
            },
            'wall_street_journal': {
                'url': 'https://feeds.a.dj.com/rss/RSSWorldNews.xml',
                'political_lean': 'right',
                'reliability': 0.9
            }
        }

    def get_articles_by_topic(self, query: str, max_articles: int = 25) -> List[Dict]:
        """Enhanced article collection with parallel processing and caching"""
        cache_key = self._generate_cache_key(query, max_articles)

        # Try cache first
        cached_result = self._get_from_cache(cache_key)
        if cached_result:
            self.logger.info(f"📂 Retrieved {len(cached_result)} articles from cache")
            return cached_result

        self.logger.info(f"🔍 Collecting articles for: '{query}' (max: {max_articles})")

        # Collect from all sources in parallel
        all_articles = self._collect_articles_parallel(query)

        # Process and enhance articles
        processed_articles = self._process_and_enhance_articles(all_articles, query)

        # Remove duplicates and limit results
        unique_articles = self._advanced_deduplication(processed_articles)
        final_articles = self._rank_and_limit_articles(unique_articles, max_articles)

        # Cache results
        self._save_to_cache(cache_key, final_articles)

        self.logger.info(f"🎯 Final collection: {len(final_articles)} unique articles")
        return final_articles

    def _collect_articles_parallel(self, query: str) -> List[Dict]:
        """Collect articles from all sources in parallel"""
        all_articles = []

        # Define collection tasks
        tasks = [
            ('NewsAPI', self._collect_from_newsapi_enhanced, query),
            ('Guardian', self._collect_from_guardian_enhanced, query),
            ('NYTimes', self._collect_from_nytimes_enhanced, query),
            ('RSS', self._collect_from_rss_enhanced, query)
        ]

        # Execute in parallel with timeout
        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_source = {
                executor.submit(task_func, task_query): source_name
                for source_name, task_func, task_query in tasks
            }

            for future in as_completed(future_to_source, timeout=30):
                source_name = future_to_source[future]
                try:
                    articles = future.result(timeout=10)
                    self.logger.info(f"✅ {source_name}: {len(articles)} articles")
                    all_articles.extend(articles)
                except Exception as e:
                    self.logger.error(f"❌ {source_name} failed: {str(e)}")
                    continue

        return all_articles

    def _collect_from_newsapi_enhanced(self, query: str) -> List[Dict]:
        """Enhanced NewsAPI collection with better error handling"""
        if not self._is_api_available('newsapi'):
            return []

        articles = []

        # Collect from categorized sources
        source_categories = {
            'left': Config.LEFT_SOURCES[:3],  # Limit to prevent rate limiting
            'center': Config.CENTER_SOURCES[:3],
            'right': Config.RIGHT_SOURCES[:3]
        }

        for political_lean, sources in source_categories.items():
            for source in sources:
                try:
                    source_articles = self._fetch_newsapi_source(query, source, political_lean)
                    articles.extend(source_articles)
                    time.sleep(self.apis['newsapi']['delay'])
                except Exception as e:
                    self.logger.warning(f"NewsAPI source {source} failed: {e}")
                    continue

        return articles

    def _fetch_newsapi_source(self, query: str, source: str, political_lean: str) -> List[Dict]:
        """Fetch articles from specific NewsAPI source"""
        url = f"{self.apis['newsapi']['url']}/everything"

        params = {
            'q': query,
            'sources': source,
            'apiKey': self.apis['newsapi']['key'],
            'language': 'en',
            'sortBy': 'relevancy',
            'pageSize': 5,  # Increased from 3
            'from': (datetime.now() - timedelta(days=7)).isoformat()
        }

        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        articles = []
        for article in data.get('articles', []):
            if self._is_valid_article(article):
                processed_article = self._create_article_object(
                    article, source, political_lean, 'NewsAPI'
                )
                articles.append(processed_article)

        return articles

    def _collect_from_guardian_enhanced(self, query: str) -> List[Dict]:
        """Enhanced Guardian API collection"""
        articles = []

        try:
            url = f"{self.apis['guardian']['url']}/search"
            params = {
                'q': query,
                'api-key': self.apis['guardian']['key'],
                'show-fields': 'headline,standfirst,body,thumbnail,byline',
                'show-tags': 'keyword,tone',
                'page-size': 15,  # Increased from 10
                'from-date': (datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d'),
                'order-by': 'relevance'
            }

            response = requests.get(url, params=params, timeout=15)
            response.raise_for_status()
            data = response.json()

            for item in data.get('response', {}).get('results', []):
                article = self._process_guardian_article(item)
                if article:
                    articles.append(article)

            self.logger.info(f"Guardian API: collected {len(articles)} articles")

        except Exception as e:
            self.logger.error(f"Guardian API error: {e}")

        return articles

    def _process_guardian_article(self, item: Dict) -> Optional[Dict]:
        """Process Guardian article with enhanced data extraction"""
        fields = item.get('fields', {})

        if not fields.get('headline'):
            return None

        # Extract enhanced metadata
        tags = item.get('tags', [])
        keywords = [tag.get('webTitle', '') for tag in tags if tag.get('type') == 'keyword']

        return {
            'title': fields.get('headline', item.get('webTitle', '')),
            'description': fields.get('standfirst', fields.get('body', '')[:300] + '...'),
            'content': fields.get('body', ''),
            'url': item['webUrl'],
            'source': 'The Guardian',
            'published_at': item['webPublicationDate'],
            'political_lean': 'left',
            'api_source': 'Guardian',
            'author': fields.get('byline', ''),
            'keywords': keywords,
            'section': item.get('sectionName', ''),
            'reliability_score': 0.85
        }

    def _collect_from_nytimes_enhanced(self, query: str) -> List[Dict]:
        """Enhanced NYTimes API collection"""
        if not self._is_api_available('nytimes'):
            return []

        articles = []

        try:
            url = f"{self.apis['nytimes']['url']}/search/v2/articlesearch.json"
            params = {
                'q': query,
                'api-key': self.apis['nytimes']['key'],
                'sort': 'relevance',
                'page': 0,
                'fl': 'headline,abstract,lead_paragraph,web_url,pub_date,byline,keywords'
            }

            response = requests.get(url, params=params, timeout=15)
            response.raise_for_status()
            data = response.json()

            for doc in data.get('response', {}).get('docs', [])[:8]:  # Increased from 5
                article = self._process_nytimes_article(doc)
                if article:
                    articles.append(article)

            self.logger.info(f"NYTimes API: collected {len(articles)} articles")

        except Exception as e:
            self.logger.error(f"NYTimes API error: {e}")

        return articles

    def _process_nytimes_article(self, doc: Dict) -> Optional[Dict]:
        """Process NYTimes article with enhanced data extraction"""
        headline = doc.get('headline', {})

        if not headline.get('main'):
            return None

        # Extract keywords
        keywords = [kw.get('value', '') for kw in doc.get('keywords', [])]

        return {
            'title': headline.get('main', ''),
            'description': doc.get('abstract', doc.get('lead_paragraph', '')),
            'content': doc.get('lead_paragraph', ''),
            'url': doc['web_url'],
            'source': 'The New York Times',
            'published_at': doc['pub_date'],
            'political_lean': 'left',
            'api_source': 'NYTimes',
            'author': doc.get('byline', {}).get('original', ''),
            'keywords': keywords,
            'section': doc.get('section_name', ''),
            'reliability_score': 0.9
        }

    def _collect_from_rss_enhanced(self, query: str) -> List[Dict]:
        """Enhanced RSS collection with parallel processing"""
        articles = []

        # Process RSS feeds in parallel
        with ThreadPoolExecutor(max_workers=len(self.rss_feeds)) as executor:
            future_to_feed = {
                executor.submit(self._process_rss_feed, feed_name, feed_info, query): feed_name
                for feed_name, feed_info in self.rss_feeds.items()
            }

            for future in as_completed(future_to_feed, timeout=20):
                feed_name = future_to_feed[future]
                try:
                    feed_articles = future.result(timeout=10)
                    articles.extend(feed_articles)
                except Exception as e:
                    self.logger.warning(f"RSS feed {feed_name} failed: {e}")
                    continue

        return articles

    def _process_rss_feed(self, feed_name: str, feed_info: Dict, query: str) -> List[Dict]:
        """Process individual RSS feed"""
        articles = []

        try:
            feed = feedparser.parse(feed_info['url'])

            for entry in feed.entries[:5]:  # Increased from 3
                if self._is_relevant_to_query(entry, query):
                    article = self._create_rss_article(entry, feed_name, feed_info)
                    if article:
                        articles.append(article)

        except Exception as e:
            self.logger.warning(f"RSS feed {feed_name} processing error: {e}")

        return articles

    def _is_relevant_to_query(self, entry: Dict, query: str) -> bool:
        """Enhanced relevance checking for RSS entries"""
        query_words = set(query.lower().split())

        # Check in title and summary
        title_content = (
                entry.get('title', '') + ' ' +
                entry.get('summary', '') + ' ' +
                entry.get('description', '')
        ).lower()

        # Calculate relevance score
        title_words = set(title_content.split())
        overlap = len(query_words & title_words)
        relevance_score = overlap / len(query_words) if query_words else 0

        return relevance_score >= 0.3  # At least 30% keyword overlap

    def _create_rss_article(self, entry: Dict, feed_name: str, feed_info: Dict) -> Optional[Dict]:
        """Create standardized article object from RSS entry"""
        title = entry.get('title', '')
        if not title:
            return None

        return {
            'title': title,
            'description': entry.get('summary', entry.get('description', ''))[:300],
            'content': entry.get('summary', ''),
            'url': entry.get('link', ''),
            'source': feed_name.replace('_', ' ').title(),
            'published_at': entry.get('published', ''),
            'political_lean': feed_info['political_lean'],
            'api_source': 'RSS',
            'reliability_score': feed_info['reliability']
        }

    def _process_and_enhance_articles(self, articles: List[Dict], query: str) -> List[Dict]:
        """Process and enhance collected articles"""
        enhanced_articles = []

        for article in articles:
            # Add relevance score
            article['relevance_score'] = self._calculate_relevance_score(article, query)

            # Add article quality metrics
            article['quality_metrics'] = self._calculate_quality_metrics(article)

            # Add timestamp for freshness scoring
            article['collection_timestamp'] = datetime.now().isoformat()

            # Validate and clean content
            if self._validate_article_content(article):
                enhanced_articles.append(article)

        return enhanced_articles

    def _calculate_relevance_score(self, article: Dict, query: str) -> float:
        """Calculate how relevant an article is to the query"""
        query_words = set(query.lower().split())

        # Check relevance in title (weighted more heavily)
        title_words = set(article.get('title', '').lower().split())
        title_overlap = len(query_words & title_words) / len(query_words) if query_words else 0

        # Check relevance in description
        desc_words = set(article.get('description', '').lower().split())
        desc_overlap = len(query_words & desc_words) / len(query_words) if query_words else 0

        # Weighted relevance score
        relevance_score = (title_overlap * 0.7) + (desc_overlap * 0.3)

        return min(relevance_score, 1.0)

    def _calculate_quality_metrics(self, article: Dict) -> Dict:
        """Calculate quality metrics for an article"""
        metrics = {}

        # Content completeness
        metrics['has_title'] = bool(article.get('title'))
        metrics['has_description'] = bool(article.get('description'))
        metrics['has_content'] = bool(article.get('content'))
        metrics['has_url'] = bool(article.get('url'))

        # Content length metrics
        metrics['title_length'] = len(article.get('title', ''))
        metrics['description_length'] = len(article.get('description', ''))

        # Overall quality score
        completeness_score = sum([
            metrics['has_title'], metrics['has_description'],
            metrics['has_content'], metrics['has_url']
        ]) / 4

        length_score = min(metrics['title_length'] / 100, 1.0) * 0.5 + \
                       min(metrics['description_length'] / 200, 1.0) * 0.5

        metrics['overall_quality'] = (completeness_score * 0.7) + (length_score * 0.3)

        return metrics

    def _advanced_deduplication(self, articles: List[Dict]) -> List[Dict]:
        """Advanced deduplication using multiple similarity measures"""
        if not articles:
            return []

        unique_articles = []
        seen_signatures = set()

        for article in articles:
            # Create multiple signatures for duplicate detection
            title_sig = self._create_text_signature(article.get('title', ''))
            content_sig = self._create_text_signature(article.get('description', ''))
            url_sig = self._create_url_signature(article.get('url', ''))

            # Combined signature
            combined_sig = f"{title_sig}_{content_sig}_{url_sig}"

            if combined_sig not in seen_signatures:
                seen_signatures.add(combined_sig)
                unique_articles.append(article)

        return unique_articles

    def _create_text_signature(self, text: str) -> str:
        """Create a signature for text-based deduplication"""
        if not text:
            return ""

        # Normalize text
        normalized = re.sub(r'[^\w\s]', '', text.lower())
        words = normalized.split()

        # Use first and last few words as signature
        if len(words) >= 6:
            signature_words = words[:3] + words[-3:]
        else:
            signature_words = words

        return '_'.join(signature_words)

    def _create_url_signature(self, url: str) -> str:
        """Create a signature for URL-based deduplication"""
        if not url:
            return ""

        try:
            parsed = urlparse(url)
            # Use domain + path (without query parameters)
            return f"{parsed.netloc}{parsed.path}"
        except:
            return url[:50]  # Fallback to first 50 characters

    def _rank_and_limit_articles(self, articles: List[Dict], max_articles: int) -> List[Dict]:
        """Rank articles by multiple criteria and limit results"""
        # Calculate composite score for ranking
        for article in articles:
            relevance = article.get('relevance_score', 0)
            quality = article.get('quality_metrics', {}).get('overall_quality', 0)
            reliability = article.get('reliability_score', 0.5)

            # Weighted composite score
            article['composite_score'] = (
                    relevance * 0.4 +
                    quality * 0.3 +
                    reliability * 0.3
            )

        # Sort by composite score and political diversity
        ranked_articles = self._ensure_political_diversity(articles, max_articles)

        return ranked_articles[:max_articles]

    def _ensure_political_diversity(self, articles: List[Dict], max_articles: int) -> List[Dict]:
        """Ensure political diversity in final article selection"""
        # Group by political lean
        by_lean = {'left': [], 'center': [], 'right': []}

        for article in articles:
            lean = article.get('political_lean', 'center')
            by_lean[lean].append(article)

        # Sort each group by composite score
        for lean in by_lean:
            by_lean[lean].sort(key=lambda x: x.get('composite_score', 0), reverse=True)

        # Balanced selection
        diverse_articles = []
        articles_per_lean = max_articles // 3
        remainder = max_articles % 3

        for i, lean in enumerate(['left', 'center', 'right']):
            count = articles_per_lean + (1 if i < remainder else 0)
            diverse_articles.extend(by_lean[lean][:count])

        return diverse_articles

    def _is_api_available(self, api_name: str) -> bool:
        """Check if API is properly configured"""
        api_config = self.apis.get(api_name, {})
        key = api_config.get('key')

        if not key or key in ['your_news_api_key_here', 'your_nytimes_api_key_here']:
            return False

        return True

    def _is_valid_article(self, article: Dict) -> bool:
        """Validate article has minimum required fields"""
        required_fields = ['title', 'description']
        return all(article.get(field) for field in required_fields)

    def _validate_article_content(self, article: Dict) -> bool:
        """Enhanced article content validation"""
        # Check for minimum content requirements
        if not article.get('title') or len(article['title']) < 10:
            return False

        if not article.get('description') or len(article['description']) < 20:
            return False

        # Check for spam indicators
        spam_indicators = ['click here', 'limited time', 'act now', '!!!']
        title_lower = article['title'].lower()

        if any(indicator in title_lower for indicator in spam_indicators):
            return False

        return True

    def _create_article_object(self, article: Dict, source: str,
                               political_lean: str, api_source: str) -> Dict:
        """Create standardized article object"""
        return {
            'title': article.get('title', ''),
            'description': article.get('description', ''),
            'content': article.get('content', ''),
            'url': article.get('url', ''),
            'source': article.get('source', {}).get('name', source),
            'published_at': article.get('publishedAt', ''),
            'political_lean': political_lean,
            'api_source': api_source,
            'reliability_score': 0.7  # Default reliability score
        }

    # Caching methods
    def _generate_cache_key(self, query: str, max_articles: int) -> str:
        """Generate cache key for query"""
        content = f"{query}_{max_articles}_{datetime.now().strftime('%Y%m%d%H')}"
        return hashlib.md5(content.encode()).hexdigest()

    def _get_from_cache(self, cache_key: str) -> Optional[List[Dict]]:
        """Retrieve articles from cache if valid"""
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.pkl")

        if not os.path.exists(cache_file):
            return None

        # Check if cache is still valid
        cache_age = time.time() - os.path.getmtime(cache_file)
        if cache_age > self.cache_ttl:
            os.remove(cache_file)
            return None

        try:
            with open(cache_file, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            self.logger.warning(f"Cache read error: {e}")
            return None

    def _save_to_cache(self, cache_key: str, articles: List[Dict]) -> None:
        """Save articles to cache"""
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.pkl")

        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(articles, f)
        except Exception as e:
            self.logger.warning(f"Cache write error: {e}")