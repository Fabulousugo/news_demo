#!/usr/bin/env python3
"""
Simplified startup script for Enhanced News Bias Analysis System
===============================================================

This script provides a simplified way to run the system with optional components
and better error handling for development environments.

Usage:
    python run_simple.py [--port 5000] [--debug] [--no-redis] [--no-ml]
"""

import os
import sys
import logging
from datetime import datetime

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Core Flask
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS

# Basic components (always available)
from enhanced_bias_analyzer import EnhancedBiasAnalyzer
from robust_news_collector import RobustNewsCollector
from advanced_topic_extractor import AdvancedTopicExtractor
from advanced_perspective_matcher import AdvancedPerspectiveMatcher


class SimpleNewsAnalysisApp:
    """Simplified application with graceful degradation"""

    def __init__(self, enable_redis=True, enable_ml=True):
        self.app = Flask(__name__)
        CORS(self.app)

        # Configure logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)

        # Initialize core components
        self.logger.info("🧠 Initializing core analysis components...")
        self.news_collector = RobustNewsCollector()
        self.bias_analyzer = EnhancedBiasAnalyzer()
        self.topic_extractor = AdvancedTopicExtractor()
        self.perspective_matcher = AdvancedPerspectiveMatcher(
            self.bias_analyzer, self.topic_extractor
        )

        # Optional components
        self.redis_available = False
        self.ml_available = False

        # Try to initialize optional components
        if enable_redis:
            self._try_init_redis()

        if enable_ml:
            self._try_init_ml()

        # Register routes
        self._register_routes()

        self.logger.info("✅ Simple application initialized successfully!")

    def _try_init_redis(self):
        """Try to initialize Redis components"""
        try:
            import redis
            from message_queue import get_task_manager

            redis_client = redis.from_url("redis://localhost:6379/0")
            redis_client.ping()

            self.task_manager = get_task_manager()
            self.redis_available = True
            self.logger.info("✅ Redis components initialized")

        except Exception as e:
            self.logger.warning(f"⚠️ Redis not available: {e}")
            self.redis_available = False

    def _try_init_ml(self):
        """Try to initialize ML components"""
        try:
            from ml_pipeline import get_ml_manager

            self.ml_manager = get_ml_manager()
            self.ml_available = True
            self.logger.info("✅ ML components initialized")

        except Exception as e:
            self.logger.warning(f"⚠️ ML components not available: {e}")
            self.ml_available = False

    def _register_routes(self):
        """Register application routes"""

        @self.app.route('/')
        def index():
            """Main page"""
            return render_template('simple_index.html',
                                   system_info=self._get_system_info())

        @self.app.route('/analyze', methods=['POST'])
        def analyze():
            """Simple analysis endpoint"""
            try:
                query = request.form.get('query', '').strip()
                max_articles = int(request.form.get('max_articles', 15))

                if not query:
                    return jsonify({'error': 'Please enter a topic to analyze'})

                if len(query) < 3:
                    return jsonify({'error': 'Query must be at least 3 characters long'})

                # Perform analysis
                results = self._perform_analysis(query, max_articles)

                if request.headers.get('Content-Type') == 'application/json':
                    return jsonify(results)
                else:
                    return render_template('simple_results.html', **results)

            except Exception as e:
                self.logger.error(f"Analysis failed: {e}")
                return jsonify({'error': f'Analysis failed: {str(e)}'}), 500

        @self.app.route('/health')
        def health():
            """Health check"""
            return jsonify({
                'status': 'healthy',
                'timestamp': datetime.now().isoformat(),
                'version': '2.0.0-simple',
                'components': {
                    'core_analysis': True,
                    'redis': self.redis_available,
                    'ml': self.ml_available
                }
            })

        @self.app.route('/api/analyze', methods=['POST'])
        def api_analyze():
            """API endpoint for analysis"""
            try:
                data = request.get_json()
                query = data.get('query', '').strip()
                max_articles = data.get('max_articles', 15)

                if not query:
                    return jsonify({'error': 'Query is required'}), 400

                results = self._perform_analysis(query, max_articles)
                return jsonify(results)

            except Exception as e:
                self.logger.error(f"API analysis failed: {e}")
                return jsonify({'error': str(e)}), 500

    def _perform_analysis(self, query: str, max_articles: int) -> dict:
        """Perform news analysis"""
        self.logger.info(f"🔍 Analyzing: {query}")

        # Step 1: Collect articles
        self.logger.info("📰 Collecting articles...")
        articles = self.news_collector.get_articles_by_topic(query, max_articles)

        if not articles:
            return {'error': 'No articles found for this topic'}

        # Step 2: Analyze bias
        self.logger.info("🤖 Analyzing bias...")
        for article in articles:
            full_text = f"{article['title']} {article['description']} {article.get('content', '')}"

            if self.ml_available:
                # Use ML if available
                try:
                    ml_result = self.ml_manager.predict_bias([full_text])[0]
                    bias_result = {
                        'political_lean': ml_result['political_lean'],
                        'confidence': ml_result['confidence'],
                        'sentiment': 0.0,  # Would be calculated separately
                        'model_used': ml_result.get('model_used', 'ml')
                    }
                except Exception as e:
                    self.logger.warning(f"ML prediction failed, using traditional method: {e}")
                    bias_result = self.bias_analyzer.analyze_bias(full_text)
            else:
                # Use traditional method
                if hasattr(self.bias_analyzer, 'analyze_bias_comprehensive'):
                    bias_result = self.bias_analyzer.analyze_bias_comprehensive(full_text)
                else:
                    bias_result = self.bias_analyzer.analyze_bias(full_text)

            article.update(bias_result)

        # Step 3: Topic analysis
        self.logger.info("🔗 Analyzing topics...")
        articles = self.topic_extractor.extract_topics_and_similarity(articles)

        # Step 4: Find alternative perspectives
        self.logger.info("🎭 Finding alternatives...")
        target_idx = self._find_best_target_article(articles)
        alternatives = self.perspective_matcher.find_alternative_perspectives(
            articles, target_idx, max_alternatives=5
        )

        # Generate results
        results = {
            'query': query,
            'target_article': articles[target_idx] if articles else None,
            'alternatives': alternatives,
            'all_articles': articles,
            'summary': {
                'total_articles': len(articles),
                'alternatives_found': len(alternatives),
                'political_distribution': self._get_political_distribution(articles),
                'analysis_method': 'ml' if self.ml_available else 'traditional'
            },
            'timestamp': datetime.now().isoformat()
        }

        self.logger.info(f"✅ Analysis complete: {len(alternatives)} alternatives found")
        return results

    def _find_best_target_article(self, articles):
        """Find best target article"""
        if not articles:
            return 0

        best_idx = 0
        best_score = 0

        for i, article in enumerate(articles):
            score = article.get('confidence', 0.5)
            if article.get('political_lean') in ['left', 'right']:
                score += 0.2  # Prefer articles with clear bias

            if score > best_score:
                best_score = score
                best_idx = i

        return best_idx

    def _get_political_distribution(self, articles):
        """Get political distribution of articles"""
        distribution = {'left': 0, 'center': 0, 'right': 0}
        for article in articles:
            lean = article.get('political_lean', 'center')
            if lean in distribution:
                distribution[lean] += 1
        return distribution

    def _get_system_info(self):
        """Get system information"""
        return {
            'version': '2.0.0-simple',
            'features': {
                'core_analysis': True,
                'redis_tasks': self.redis_available,
                'machine_learning': self.ml_available,
                'real_time': False,  # Not available in simple mode
                'websockets': False  # Not available in simple mode
            },
            'status': 'running'
        }

    def run(self, host='127.0.0.1', port=5000, debug=False):
        """Run the application"""
        print(f"\n🚀 Enhanced News Bias Analysis - Simple Mode")
        print(f"Version: 2.0.0-simple")
        print(f"🌐 Server: http://{host}:{port}")
        print(f"🔍 Health Check: http://{host}:{port}/health")
        print(f"📱 API: http://{host}:{port}/api/analyze")
        print("\nFeatures enabled:")
        print(f"  ✅ Core Analysis (bias detection, perspective matching)")
        print(f"  {'✅' if self.redis_available else '❌'} Redis Task Queue")
        print(f"  {'✅' if self.ml_available else '❌'} Machine Learning")
        print("\n" + "=" * 50)

        self.app.run(host=host, port=port, debug=debug)


def create_simple_templates():
    """Create simple HTML templates if they don't exist"""
    templates_dir = "templates"
    os.makedirs(templates_dir, exist_ok=True)

    # Simple index template
    index_template = """<!DOCTYPE html>
<html>
<head>
    <title>News Bias Analysis - Simple Mode</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; }
        .form-group { margin: 15px 0; }
        label { display: block; margin-bottom: 5px; }
        input, select { width: 100%; padding: 8px; margin-bottom: 10px; }
        button { background: #007bff; color: white; padding: 10px 20px; border: none; cursor: pointer; }
        button:hover { background: #0056b3; }
        .status { margin: 20px 0; padding: 10px; background: #f8f9fa; border-left: 4px solid #007bff; }
    </style>
</head>
<body>
    <h1>🗞️ Enhanced News Bias Analysis</h1>
    <p>Analyze news articles for political bias and find alternative perspectives.</p>

    <div class="status">
        <h3>System Status</h3>
        <p><strong>Version:</strong> {{ system_info.version }}</p>
        <p><strong>Core Analysis:</strong> ✅ Available</p>
        <p><strong>Redis Tasks:</strong> {{ '✅ Available' if system_info.features.redis_tasks else '❌ Not Available' }}</p>
        <p><strong>Machine Learning:</strong> {{ '✅ Available' if system_info.features.machine_learning else '❌ Not Available' }}</p>
    </div>

    <form action="/analyze" method="post">
        <div class="form-group">
            <label for="query">Search Topic:</label>
            <input type="text" id="query" name="query" placeholder="e.g., healthcare reform, climate change" required>
        </div>

        <div class="form-group">
            <label for="max_articles">Maximum Articles:</label>
            <select id="max_articles" name="max_articles">
                <option value="10">10 articles</option>
                <option value="15" selected>15 articles</option>
                <option value="20">20 articles</option>
                <option value="25">25 articles</option>
            </select>
        </div>

        <button type="submit">🔍 Analyze News</button>
    </form>

    <div style="margin-top: 30px;">
        <h3>📖 How it works:</h3>
        <ol>
            <li>Collect articles from multiple news sources</li>
            <li>Analyze each article for political bias</li>
            <li>Find articles with similar topics but different perspectives</li>
            <li>Rank alternative perspectives by relevance and quality</li>
        </ol>
    </div>
</body>
</html>"""

    # Simple results template
    results_template = """<!DOCTYPE html>
<html>
<head>
    <title>Analysis Results - News Bias Analysis</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 1000px; margin: 0 auto; padding: 20px; }
        .article { border: 1px solid #ddd; margin: 15px 0; padding: 15px; }
        .left { border-left: 4px solid #dc3545; }
        .center { border-left: 4px solid #28a745; }
        .right { border-left: 4px solid #007bff; }
        .summary { background: #f8f9fa; padding: 15px; margin: 20px 0; }
        .confidence { font-size: 0.9em; color: #666; }
        .back-link { margin: 20px 0; }
    </style>
</head>
<body>
    <div class="back-link">
        <a href="/">← Back to Search</a>
    </div>

    <h1>📊 Analysis Results</h1>
    <h2>Query: "{{ query }}"</h2>

    <div class="summary">
        <h3>📈 Summary</h3>
        <p><strong>Total Articles:</strong> {{ summary.total_articles }}</p>
        <p><strong>Alternative Perspectives:</strong> {{ summary.alternatives_found }}</p>
        <p><strong>Analysis Method:</strong> {{ summary.analysis_method.title() }}</p>
        <p><strong>Political Distribution:</strong> 
           Left: {{ summary.political_distribution.left }}, 
           Center: {{ summary.political_distribution.center }}, 
           Right: {{ summary.political_distribution.right }}
        </p>
    </div>

    {% if target_article %}
    <h3>🎯 Target Article</h3>
    <div class="article {{ target_article.political_lean }}">
        <h4>{{ target_article.title }}</h4>
        <p>{{ target_article.description }}</p>
        <div class="confidence">
            <strong>Source:</strong> {{ target_article.source }} | 
            <strong>Political Lean:</strong> {{ target_article.political_lean.title() }} 
            ({{ "%.1f"|format(target_article.confidence * 100) }}% confidence)
        </div>
    </div>
    {% endif %}

    {% if alternatives %}
    <h3>🔄 Alternative Perspectives</h3>
    {% for alt in alternatives %}
    <div class="article {{ alt.article.political_lean }}">
        <h4>{{ alt.article.title }}</h4>
        <p>{{ alt.article.description }}</p>
        <div class="confidence">
            <strong>Source:</strong> {{ alt.article.source }} | 
            <strong>Political Lean:</strong> {{ alt.article.political_lean.title() }} | 
            <strong>Similarity:</strong> {{ "%.1f"|format(alt.similarity * 100) }}%
        </div>
    </div>
    {% endfor %}
    {% else %}
    <p>No alternative perspectives found. Try a different search term.</p>
    {% endif %}

    <div class="back-link">
        <a href="/">← Back to Search</a>
    </div>
</body>
</html>"""

    # Write templates
    with open(os.path.join(templates_dir, "simple_index.html"), "w") as f:
        f.write(index_template)

    with open(os.path.join(templates_dir, "simple_results.html"), "w") as f:
        f.write(results_template)


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description='Enhanced News Bias Analysis - Simple Mode')
    parser.add_argument('--port', type=int, default=5000, help='Port number')
    parser.add_argument('--host', default='127.0.0.1', help='Host address')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--no-redis', action='store_true', help='Disable Redis components')
    parser.add_argument('--no-ml', action='store_true', help='Disable ML components')

    args = parser.parse_args()

    # Create templates
    create_simple_templates()

    # Create and run app
    app = SimpleNewsAnalysisApp(
        enable_redis=not args.no_redis,
        enable_ml=not args.no_ml
    )

    try:
        app.run(host=args.host, port=args.port, debug=args.debug)
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")


if __name__ == '__main__':
    main()