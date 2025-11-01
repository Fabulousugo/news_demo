import traceback
import logging
from flask import Flask, render_template, request, jsonify
from enhanced_news_collector import RobustNewsCollector
from enhanced_bias_analyzer import EnhancedBiasAnalyzer
from advanced_topic_extractor import AdvancedTopicExtractor
from advanced_perspective_matcher import AdvancedPerspectiveMatcher
from performance_monitor import FlaskPerformanceIntegration, monitor_performance, track_api_call
import json
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)

app = Flask(__name__)

# Initialize performance monitoring
performance_integration = FlaskPerformanceIntegration(app)

# Initialize enhanced components
news_collector = RobustNewsCollector()
bias_analyzer = EnhancedBiasAnalyzer()
topic_extractor = AdvancedTopicExtractor()
perspective_matcher = AdvancedPerspectiveMatcher(bias_analyzer, topic_extractor)

logger = logging.getLogger(__name__)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
@monitor_performance('analyze_topic_endpoint')
def analyze_topic():
    """Enhanced topic analysis with comprehensive bias detection and perspective matching"""
    try:
        query = request.form.get('query', '').strip()
        max_articles = int(request.form.get('max_articles', 25))

        if not query:
            return jsonify({'error': 'Please enter a topic to analyze'})

        if len(query) < 3:
            return jsonify({'error': 'Query must be at least 3 characters long'})

        logger.info(f"🔍 Starting analysis for query: '{query}' (max articles: {max_articles})")

        # Step 1: Enhanced article collection with parallel processing
        logger.info("📰 Collecting articles from multiple sources...")
        articles = collect_articles_with_monitoring(query, max_articles)

        if not articles:
            return jsonify({
                'error': 'No articles found for this topic. Try a different search term or check your API keys.',
                'suggestions': [
                    'Try more general search terms',
                    'Check if your API keys are configured correctly',
                    'Ensure you have internet connectivity'
                ]
            })

        # Step 2: Enhanced bias analysis for each article
        logger.info("🤖 Performing comprehensive bias analysis...")
        articles = perform_enhanced_bias_analysis(articles)

        # Step 3: Advanced topic extraction and similarity calculation
        logger.info("🔗 Extracting topics and calculating advanced similarities...")
        articles = topic_extractor.extract_topics_and_similarity(articles)

        # Step 4: Intelligent perspective matching
        logger.info("🎭 Finding alternative perspectives...")
        target_idx = find_best_target_article(articles)
        target_article = articles[target_idx]

        alternatives = perspective_matcher.find_alternative_perspectives(
            articles, target_idx, max_alternatives=8
        )

        # Step 5: Generate comprehensive analysis results
        analysis_results = generate_comprehensive_results(
            query, target_article, alternatives, articles
        )

        logger.info(f"✅ Analysis complete: {len(alternatives)} alternative perspectives found")

        return render_template('enhanced_results.html', **analysis_results)

    except Exception as e:
        error_msg = f'Analysis failed: {str(e)}'
        logger.error(f"❌ {error_msg}\n{traceback.format_exc()}")

        return jsonify({
            'error': error_msg,
            'timestamp': datetime.now().isoformat(),
            'query': query if 'query' in locals() else 'Unknown'
        }), 500


@monitor_performance('collect_articles')
def collect_articles_with_monitoring(query: str, max_articles: int):
    """Collect articles with performance monitoring and API call tracking"""

    # Track API usage
    track_api_call('news_collection', 'multi_source')

    articles = news_collector.get_articles_by_topic(query, max_articles)

    # Log collection statistics
    api_sources = {}
    for article in articles:
        source = article.get('api_source', 'Unknown')
        api_sources[source] = api_sources.get(source, 0) + 1

    logger.info(f"📊 Collection stats: {api_sources}")

    return articles


@monitor_performance('bias_analysis')
def perform_enhanced_bias_analysis(articles):
    """Perform enhanced bias analysis on all articles"""

    processed_articles = []

    for i, article in enumerate(articles):
        try:
            # Enhanced bias analysis
            full_text = f"{article['title']} {article['description']} {article.get('content', '')}"

            if hasattr(bias_analyzer, 'analyze_bias_comprehensive'):
                bias_result = bias_analyzer.analyze_bias_comprehensive(full_text)
            else:
                bias_result = bias_analyzer.analyze_bias(full_text)

            # Merge bias analysis into article
            article.update(bias_result)

            # Add analysis metadata
            article['analysis_timestamp'] = datetime.now().isoformat()
            article['analysis_version'] = 'enhanced_v2'

            processed_articles.append(article)

        except Exception as e:
            logger.warning(f"Bias analysis failed for article {i}: {e}")
            # Keep article with basic bias info
            article.update({
                'political_lean': article.get('political_lean', 'center'),
                'confidence': 0.0,
                'sentiment': 0.0,
                'bias_strength': 'weak'
            })
            processed_articles.append(article)

    return processed_articles


@monitor_performance('find_target_article')
def find_best_target_article(articles):
    """Find the best target article for perspective matching"""

    if not articles:
        return 0

    # Score articles based on quality and bias confidence
    best_idx = 0
    best_score = 0

    for i, article in enumerate(articles):
        score = 0

        # Quality factors
        score += article.get('quality_metrics', {}).get('overall_quality', 0) * 0.3
        score += article.get('confidence', 0) * 0.3
        score += article.get('relevance_score', 0) * 0.2
        score += article.get('reliability_score', 0.5) * 0.2

        # Prefer articles with clear political lean (not center)
        if article.get('political_lean') in ['left', 'right']:
            score += 0.1

        if score > best_score:
            best_score = score
            best_idx = i

    return best_idx


@monitor_performance('generate_results')
def generate_comprehensive_results(query, target_article, alternatives, all_articles):
    """Generate comprehensive analysis results"""

    # Enhanced source information
    source_info = analyze_source_diversity(all_articles)

    # Perspective analysis
    perspective_summary = perspective_matcher.get_perspective_summary(alternatives)

    # Quality metrics
    quality_metrics = calculate_quality_metrics(all_articles, alternatives)

    # Analysis insights
    insights = generate_analysis_insights(target_article, alternatives, all_articles)

    return {
        'query': query,
        'target_article': target_article,
        'alternatives': alternatives,
        'all_articles': all_articles,
        'source_info': source_info,
        'perspective_summary': perspective_summary,
        'quality_metrics': quality_metrics,
        'insights': insights,
        'analysis_timestamp': datetime.now().isoformat(),
        'total_processing_time': f"{sum(t.get('duration', 0) for t in performance_integration.performance_monitor.function_timings.get('analyze_topic_endpoint', [])):.2f}s"
    }


def analyze_source_diversity(articles):
    """Analyze source diversity and coverage"""

    source_stats = {
        'total_articles': len(articles),
        'api_sources': {},
        'news_sources': {},
        'political_distribution': {'left': 0, 'center': 0, 'right': 0},
        'quality_distribution': {'high': 0, 'medium': 0, 'low': 0},
        'reliability_scores': []
    }

    for article in articles:
        # API source tracking
        api_source = article.get('api_source', 'Unknown')
        source_stats['api_sources'][api_source] = source_stats['api_sources'].get(api_source, 0) + 1

        # News source tracking
        news_source = article.get('source', 'Unknown')
        source_stats['news_sources'][news_source] = source_stats['news_sources'].get(news_source, 0) + 1

        # Political distribution
        lean = article.get('political_lean', 'center')
        source_stats['political_distribution'][lean] += 1

        # Quality distribution
        quality = article.get('quality_metrics', {}).get('overall_quality', 0)
        if quality >= 0.7:
            source_stats['quality_distribution']['high'] += 1
        elif quality >= 0.4:
            source_stats['quality_distribution']['medium'] += 1
        else:
            source_stats['quality_distribution']['low'] += 1

        # Reliability scores
        reliability = article.get('reliability_score', 0.5)
        source_stats['reliability_scores'].append(reliability)

    # Calculate average reliability
    if source_stats['reliability_scores']:
        source_stats['average_reliability'] = sum(source_stats['reliability_scores']) / len(
            source_stats['reliability_scores'])
    else:
        source_stats['average_reliability'] = 0.5

    return source_stats


def calculate_quality_metrics(all_articles, alternatives):
    """Calculate overall quality metrics for the analysis"""

    if not all_articles:
        return {}

    # Overall article quality
    quality_scores = [article.get('quality_metrics', {}).get('overall_quality', 0)
                      for article in all_articles]
    avg_quality = sum(quality_scores) / len(quality_scores)

    # Alternative perspective quality
    if alternatives:
        alt_quality_scores = [alt.get('scores', {}).get('quality', 0) for alt in alternatives]
        avg_alt_quality = sum(alt_quality_scores) / len(alt_quality_scores)
    else:
        avg_alt_quality = 0

    # Bias confidence
    confidence_scores = [article.get('confidence', 0) for article in all_articles]
    avg_confidence = sum(confidence_scores) / len(confidence_scores)

    return {
        'average_article_quality': round(avg_quality, 3),
        'average_alternative_quality': round(avg_alt_quality, 3),
        'average_bias_confidence': round(avg_confidence, 3),
        'total_articles_analyzed': len(all_articles),
        'alternatives_found': len(alternatives),
        'quality_rating': 'High' if avg_quality > 0.7 else 'Medium' if avg_quality > 0.4 else 'Low'
    }


def generate_analysis_insights(target_article, alternatives, all_articles):
    """Generate insights about the analysis results"""

    insights = []

    # Political balance insight
    political_counts = {'left': 0, 'center': 0, 'right': 0}
    for article in all_articles:
        lean = article.get('political_lean', 'center')
        political_counts[lean] += 1

    total = sum(political_counts.values())
    if total > 0:
        balance_ratios = {k: v / total for k, v in political_counts.items()}

        if max(balance_ratios.values()) > 0.6:
            dominant_lean = max(balance_ratios, key=balance_ratios.get)
            insights.append(
                f"Political bias detected: {dominant_lean} perspectives dominate ({balance_ratios[dominant_lean]:.1%} of articles)")
        else:
            insights.append("Good political balance: No single perspective dominates the coverage")

    # Alternative perspective insight
    if alternatives:
        alt_leans = [alt['article'].get('political_lean', 'center') for alt in alternatives]
        unique_leans = set(alt_leans)
        target_lean = target_article.get('political_lean', 'center')

        if len(unique_leans) > 1:
            insights.append(f"Diverse alternative perspectives found: {', '.join(unique_leans)} viewpoints available")
        else:
            insights.append(f"Limited perspective diversity: Only {list(unique_leans)[0]} alternatives found")

        # Quality of alternatives
        avg_alt_score = sum(alt.get('composite_score', 0) for alt in alternatives) / len(alternatives)
        if avg_alt_score > 0.7:
            insights.append("High-quality alternative perspectives available")
        elif avg_alt_score > 0.4:
            insights.append("Moderate-quality alternative perspectives available")
        else:
            insights.append("Alternative perspectives found but quality may be limited")
    else:
        insights.append("No alternative perspectives found - consider broadening search terms")

    # Source diversity insight
    unique_sources = set(article.get('source', '') for article in all_articles)
    if len(unique_sources) > 5:
        insights.append(f"Good source diversity: {len(unique_sources)} different news sources")
    else:
        insights.append(f"Limited source diversity: Only {len(unique_sources)} news sources")

    return insights


@app.route('/api/sources')
def get_available_sources():
    """API endpoint to show available sources and their status"""

    source_status = {
        'apis': {
            'NewsAPI': {
                'status': 'configured' if news_collector._is_api_available('newsapi') else 'needs_key',
                'description': 'Free: 1000 requests/day',
                'website': 'newsapi.org'
            },
            'Guardian': {
                'status': 'available',
                'description': 'Free: Unlimited requests',
                'website': 'open-platform.theguardian.com'
            },
            'NYTimes': {
                'status': 'configured' if news_collector._is_api_available('nytimes') else 'needs_key',
                'description': 'Free: 1000 requests/day',
                'website': 'developer.nytimes.com'
            },
            'RSS': {
                'status': 'available',
                'description': 'Multiple RSS feeds',
                'sources': list(news_collector.rss_feeds.keys())
            }
        },
        'political_coverage': {
            'left_sources': ['CNN', 'MSNBC', 'The Guardian', 'HuffPost', 'Vox'],
            'center_sources': ['Reuters', 'BBC News', 'Associated Press', 'NPR', 'USA Today'],
            'right_sources': ['Fox News', 'Wall Street Journal', 'New York Post', 'Daily Wire']
        },
        'system_status': {
            'cache_enabled': True,
            'performance_monitoring': True,
            'enhanced_bias_analysis': True,
            'advanced_similarity': topic_extractor.semantic_available
        }
    }

    return jsonify(source_status)


@app.route('/api/performance')
def performance_dashboard():
    """Enhanced performance dashboard with detailed metrics"""
    from performance_monitor import performance_monitor

    report = performance_monitor.get_performance_report()
    suggestions = performance_monitor.optimize_suggestions()

    return jsonify({
        'performance_report': report,
        'optimization_suggestions': suggestions,
        'system_health': {
            'status': 'healthy' if not report['system_performance']['performance_alerts'] else 'warning',
            'uptime': 'N/A',  # Could be enhanced to track actual uptime
            'version': 'enhanced_v2'
        }
    })


@app.route('/api/cache/stats')
def cache_statistics():
    """Cache performance statistics"""
    from performance_monitor import performance_monitor

    cache_stats = performance_monitor.cache_stats
    total_requests = cache_stats['hits'] + cache_stats['misses']
    hit_rate = cache_stats['hits'] / total_requests if total_requests > 0 else 0

    return jsonify({
        'cache_hit_rate': round(hit_rate, 3),
        'total_requests': total_requests,
        'hits': cache_stats['hits'],
        'misses': cache_stats['misses'],
        'efficiency': 'Good' if hit_rate > 0.5 else 'Needs Improvement'
    })


@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    logger.error(f"Internal server error: {error}")
    return jsonify({'error': 'Internal server error occurred'}), 500


if __name__ == '__main__':
    print("🚀 Enhanced Alternative News Sources Demo v2.0")
    print("=" * 60)
    print("🔧 Technical Enhancements:")
    print("  • Multi-method bias detection with confidence scoring")
    print("  • Advanced similarity analysis with ensemble methods")
    print("  • Intelligent perspective matching and ranking")
    print("  • Performance monitoring and optimization")
    print("  • Robust error handling and caching")
    print("  • Parallel data collection and processing")
    print("\n📡 API Sources Available:")
    print("  • NewsAPI (Free: 1000/day) - newsapi.org")
    print("  • Guardian API (Free: Unlimited) - open-platform.theguardian.com")
    print("  • NYTimes API (Free: 1000/day) - developer.nytimes.com")
    print("  • RSS Feeds (Multiple sources)")
    print("\n🔑 Setup Instructions:")
    print("1. NewsAPI: Get free key from newsapi.org (RECOMMENDED)")
    print("2. Guardian: Uses 'test' key by default (works for development)")
    print("3. NYTimes: Optional - get free key for more comprehensive coverage")
    print("4. Copy .env.template to .env and add your keys")
    print("\n📊 Enhanced Features:")
    print("  • Real-time performance monitoring at /api/performance")
    print("  • Cache statistics at /api/cache/stats")
    print("  • Source status at /api/sources")
    print("=" * 60)

    app.run(debug=True, port=5000, threaded=True)