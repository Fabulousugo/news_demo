#!/usr/bin/env python3
"""
Enhanced News Bias Analysis System - Main Application
=====================================================

A comprehensive news analysis system with advanced bias detection,
real-time processing, and intelligent perspective matching.

Features:
- Multi-source news collection (NewsAPI, Guardian, NYTimes, RSS)
- Advanced bias detection using ensemble ML methods
- Real-time analysis with WebSocket updates
- Alternative perspective matching and ranking
- Comprehensive logging and monitoring
- Security and authentication
- Automated backup and recovery
- Async task processing
- Docker deployment ready

Author: Enhanced News Bias Analysis Team
Version: 2.0.0
"""
# Add this at the very top of your main_application.py, before other imports

import os
import sys
import locale
# Add this to your main application class or as a utility function

import gc
import psutil
import os
import sys
import logging
import signal
from datetime import datetime
from pathlib import Path

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Core Flask and extensions
from flask import Flask, render_template, request, jsonify, redirect, url_for
from flask_cors import CORS

# System components
from config_manager import get_config_manager, init_config
from logging_system import setup_logging
from database_manager import get_database_manager
from security_framework import SecurityService, create_auth_blueprint
from performance_monitor import FlaskPerformanceIntegration
from backup_recovery import init_backup_system
from realtime_processing import init_realtime_system
from ml_pipeline import init_ml_pipeline
from message_queue import init_task_system
from api_docs import create_api_documentation, register_error_handlers

# Analysis components
from robust_news_collector import RobustNewsCollector
from enhanced_bias_analyzer import EnhancedBiasAnalyzer
from advanced_topic_extractor import AdvancedTopicExtractor
from advanced_perspective_matcher import AdvancedPerspectiveMatcher




# Fix Unicode encoding on Windows
if os.name == 'nt':  # Windows
    # Set environment variables for proper UTF-8 handling
    os.environ['PYTHONIOENCODING'] = 'utf-8'

    # Try to set console to UTF-8
    try:
        # For Windows 10 and later
        os.system('chcp 65001 >nul 2>&1')
    except:
        pass

# Configure logging with proper encoding
import logging

# Remove any existing handlers
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

# Configure logging with UTF-8 encoding
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('app.log', encoding='utf-8', mode='a')
    ]
)

class EnhancedNewsAnalysisApp:
    """Main application class for Enhanced News Bias Analysis System"""

    def __init__(self, config_file: str = None, environment: str = None):
        self.config_file = config_file
        self.environment = environment or os.getenv('FLASK_ENV', 'development')

        # Initialize Flask app
        self.app = Flask(__name__)

        # System components
        self.config_manager = None
        self.db_manager = None
        self.security_service = None
        self.backup_manager = None
        self.task_manager = None
        self.socketio = None

        # Analysis components
        self.news_collector = None
        self.bias_analyzer = None
        self.topic_extractor = None
        self.perspective_matcher = None

        # Initialize system
        self._initialize_system()

    def _initialize_system(self):
        """Initialize all system components"""
        print("🚀 Enhanced News Bias Analysis System v2.0")
        print("=" * 60)

        try:
            # 1. Configuration Management
            print("📝 Initializing configuration...")
            self.config_manager = init_config(self.app, self.config_file)

            # 2. Logging System
            print("📊 Setting up logging...")
            setup_logging(self.app, self.config_manager)

            # 3. CORS Configuration
            CORS(self.app, origins=self.config_manager.security.cors_origins)

            # 4. Database
            print("🗄️  Initializing database...")
            self.db_manager = get_database_manager()

            # 5. Security & Authentication
            print("🔐 Setting up security...")
            self.security_service = SecurityService(self.app)

            # 6. Performance Monitoring
            print("📈 Initializing performance monitoring...")
            FlaskPerformanceIntegration(self.app)

            # 7. Initialize Analysis Components
            print("🧠 Initializing analysis components...")
            self._initialize_analysis_components()

            # 8. Machine Learning Pipeline
            print("🤖 Setting up ML pipeline...")
            init_ml_pipeline(self.app)

            # 9. Real-time Processing
            print("⚡ Initializing real-time processing...")
            self.socketio = init_realtime_system(
                self.app, self.news_collector, self.bias_analyzer,
                self.topic_extractor, self.perspective_matcher
            )

            # 10. Task Queue System
            print("📋 Setting up task processing...")
            self.task_manager = init_task_system(self.app, num_workers=2)

            # 11. Backup System
            print("💾 Initializing backup system...")
            self.backup_manager = init_backup_system(self.app, self.config_manager)

            # 12. API Documentation
            print("📚 Setting up API documentation...")
            create_api_documentation(self.app)
            register_error_handlers(self.app)

            # 13. Register Routes and Blueprints
            print("🛣️  Registering routes...")
            self._register_routes()
            self._register_blueprints()

            # 14. Setup Signal Handlers
            self._setup_signal_handlers()

            print("✅ System initialization complete!")

        except Exception as e:
            print(f"❌ System initialization failed: {e}")
            raise

    def _initialize_analysis_components(self):
        """Initialize core analysis components"""
        self.news_collector = RobustNewsCollector()
        self.bias_analyzer = EnhancedBiasAnalyzer()
        self.topic_extractor = AdvancedTopicExtractor()
        self.perspective_matcher = AdvancedPerspectiveMatcher(
            self.bias_analyzer, self.topic_extractor
        )

        # Store in app context
        self.app.news_collector = self.news_collector
        self.app.bias_analyzer = self.bias_analyzer
        self.app.topic_extractor = self.topic_extractor
        self.app.perspective_matcher = self.perspective_matcher

    def _register_routes(self):
        """Register main application routes"""

        @self.app.route('/')
        def index():
            """Main application page"""
            return render_template('index.html',
                                   system_info=self._get_system_info())

        @self.app.route('/analyze', methods=['POST'])
        def analyze_topic():
            """Enhanced topic analysis endpoint"""
            try:
                query = request.form.get('query', '').strip()
                max_articles = int(request.form.get('max_articles', 25))
                use_realtime = request.form.get('realtime', 'false').lower() == 'true'

                if not query:
                    return jsonify({'error': 'Please enter a topic to analyze'})

                # Validation
                if len(query) < 3:
                    return jsonify({'error': 'Query must be at least 3 characters long'})

                if len(query) > 200:
                    return jsonify({'error': 'Query must be less than 200 characters'})

                if max_articles < 5 or max_articles > 100:
                    return jsonify({'error': 'Number of articles must be between 5 and 100'})

                # Create session ID for tracking
                import uuid
                session_id = str(uuid.uuid4())

                if use_realtime:
                    # Submit as async task for real-time processing
                    task_id = self.task_manager.submit_task(
                        'analyze_news_realtime',
                        {
                            'query': query,
                            'max_articles': max_articles,
                            'session_id': session_id
                        }
                    )

                    return jsonify({
                        'session_id': session_id,
                        'task_id': task_id,
                        'realtime': True,
                        'websocket_room': f"analysis_{session_id}"
                    })
                else:
                    # Traditional synchronous analysis
                    return self._perform_synchronous_analysis(query, max_articles, session_id)

            except Exception as e:
                self.app.logger.error(f"Analysis error: {e}")
                return jsonify({'error': f'Analysis failed: {str(e)}'}), 500

        @self.app.route('/status/<task_id>')
        def get_task_status(task_id):
            """Get task status"""
            status = self.task_manager.get_task_status(task_id)
            if status:
                return jsonify(status)
            else:
                return jsonify({'error': 'Task not found'}), 404

        @self.app.route('/result/<task_id>')
        def get_task_result(task_id):
            """Get task result"""
            result = self.task_manager.get_task_result(task_id)
            if result:
                return jsonify(result)
            else:
                return jsonify({'error': 'Result not found'}), 404

        @self.app.route('/health')
        def health_check():
            """System health check"""
            return jsonify(self._get_health_status())

        @self.app.route('/system/info')
        def system_info():
            """System information"""
            return jsonify(self._get_system_info())

        @self.app.route('/admin')
        def admin_dashboard():
            """Admin dashboard"""
            # This would require admin authentication in production
            return render_template('admin.html',
                                   system_stats=self._get_admin_stats())

    def _register_blueprints(self):
        """Register Flask blueprints"""
        # Authentication blueprint
        auth_bp = create_auth_blueprint()
        self.app.register_blueprint(auth_bp)

        # API v2 blueprint is registered by create_api_documentation

    def _perform_synchronous_analysis(self, query: str, max_articles: int, session_id: str):
        """Perform traditional synchronous analysis"""
        try:
            # Step 1: Collect articles
            self.app.logger.info(f"🔍 Collecting articles for: {query}")
            articles = self.news_collector.get_articles_by_topic(query, max_articles)

            if not articles:
                return jsonify({'error': 'No articles found for this topic.'})

            # Step 2: Analyze bias
            self.app.logger.info("🤖 Analyzing bias...")
            for article in articles:
                full_text = f"{article['title']} {article['description']} {article.get('content', '')}"
                bias_result = self.bias_analyzer.analyze_bias_comprehensive(full_text)
                article.update(bias_result)

            # Step 3: Extract topics and similarities
            self.app.logger.info("🔗 Extracting topics...")
            articles = self.topic_extractor.extract_topics_and_similarity(articles)

            # Step 4: Find alternative perspectives
            self.app.logger.info("🎭 Finding alternative perspectives...")
            target_idx = self._find_best_target_article(articles)
            alternatives = self.perspective_matcher.find_alternative_perspectives(
                articles, target_idx, max_alternatives=8
            )

            # Step 5: Generate results
            results = self._generate_analysis_results(
                query, articles[target_idx], alternatives, articles, session_id
            )

            # Save to database
            self._save_analysis_session(results)

            return render_template('results.html', **results)

        except Exception as e:
            self.app.logger.error(f"Synchronous analysis failed: {e}")
            raise

    def _find_best_target_article(self, articles):
        """Find the best target article for analysis"""
        if not articles:
            return 0

        best_idx = 0
        best_score = 0

        for i, article in enumerate(articles):
            score = 0
            score += article.get('confidence', 0) * 0.4
            score += article.get('quality_metrics', {}).get('overall_quality', 0) * 0.3
            score += article.get('reliability_score', 0.5) * 0.3

            if article.get('political_lean') in ['left', 'right']:
                score += 0.1

            if score > best_score:
                best_score = score
                best_idx = i

        return best_idx

    def _generate_analysis_results(self, query: str, target_article: dict,
                                   alternatives: list, all_articles: list,
                                   session_id: str) -> dict:
        """Generate comprehensive analysis results"""

        # Calculate statistics
        source_info = self._analyze_source_diversity(all_articles)
        quality_metrics = self._calculate_quality_metrics(all_articles, alternatives)
        insights = self._generate_insights(target_article, alternatives, all_articles)

        return {
            'query': query,
            'session_id': session_id,
            'target_article': target_article,
            'alternatives': alternatives,
            'all_articles': all_articles,
            'source_info': source_info,
            'quality_metrics': quality_metrics,
            'insights': insights,
            'analysis_timestamp': datetime.now().isoformat(),
            'system_version': '2.0.0'
        }

    def _analyze_source_diversity(self, articles: list) -> dict:
        """Analyze source diversity and political balance"""
        source_info = {
            'total_articles': len(articles),
            'unique_sources': len(set(article.get('source', '') for article in articles)),
            'api_sources': {},
            'political_distribution': {'left': 0, 'center': 0, 'right': 0},
            'average_reliability': 0
        }

        # Count by API source
        for article in articles:
            api_source = article.get('api_source', 'Unknown')
            source_info['api_sources'][api_source] = source_info['api_sources'].get(api_source, 0) + 1

            # Political distribution
            lean = article.get('political_lean', 'center')
            if lean in source_info['political_distribution']:
                source_info['political_distribution'][lean] += 1

        # Average reliability
        reliabilities = [article.get('reliability_score', 0.5) for article in articles]
        source_info['average_reliability'] = sum(reliabilities) / len(reliabilities) if reliabilities else 0.5

        return source_info

    def _calculate_quality_metrics(self, articles: list, alternatives: list) -> dict:
        """Calculate quality metrics for the analysis"""
        quality_scores = [
            article.get('quality_metrics', {}).get('overall_quality', 0)
            for article in articles
        ]

        return {
            'average_article_quality': sum(quality_scores) / len(quality_scores) if quality_scores else 0,
            'total_articles_analyzed': len(articles),
            'alternatives_found': len(alternatives),
            'quality_rating': 'High' if sum(quality_scores) / len(quality_scores) > 0.7 else 'Medium'
        }

    def _generate_insights(self, target_article: dict, alternatives: list, articles: list) -> list:
        """Generate analysis insights"""
        insights = []

        # Political balance insight
        political_counts = {'left': 0, 'center': 0, 'right': 0}
        for article in articles:
            lean = article.get('political_lean', 'center')
            political_counts[lean] += 1

        total = sum(political_counts.values())
        if total > 0:
            dominant_lean = max(political_counts, key=political_counts.get)
            if political_counts[dominant_lean] / total > 0.6:
                insights.append(f"Political bias detected: {dominant_lean} perspectives dominate coverage")
            else:
                insights.append("Good political balance across different perspectives")

        # Alternative perspective quality
        if alternatives:
            avg_quality = sum(alt.get('composite_score', 0) for alt in alternatives) / len(alternatives)
            if avg_quality > 0.7:
                insights.append("High-quality alternative perspectives available")
            else:
                insights.append("Alternative perspectives found but quality varies")

        return insights

    def _save_analysis_session(self, results: dict):
        """Save analysis session to database"""
        try:
            session_id = self.db_manager.create_analysis_session(
                results['query'],
                {
                    'total_articles': len(results['all_articles']),
                    'alternatives_found': len(results['alternatives']),
                    'system_version': results['system_version']
                }
            )

            # Save articles and alternatives
            target_article_id = self.db_manager.save_article(results['target_article'])

            self.db_manager.update_analysis_session(session_id, {
                'target_article_id': target_article_id,
                'total_articles': len(results['all_articles']),
                'alternatives_found': len(results['alternatives'])
            })

            self.db_manager.save_alternative_perspectives(
                session_id, target_article_id, results['alternatives']
            )

        except Exception as e:
            self.app.logger.error(f"Failed to save analysis session: {e}")

    def _get_system_info(self) -> dict:
        """Get system information"""
        return {
            'version': '2.0.0',
            'environment': self.environment,
            'features': {
                'real_time_analysis': True,
                'machine_learning': True,
                'multi_source_collection': True,
                'websocket_support': True,
                'async_processing': True,
                'automated_backup': True,
                'api_documentation': True,
                'security_framework': True
            },
            'data_sources': {
                'newsapi': self.news_collector._is_api_available('newsapi'),
                'guardian': True,
                'nytimes': self.news_collector._is_api_available('nytimes'),
                'rss_feeds': True
            },
            'uptime': 'N/A',  # Would track actual uptime
            'last_restart': datetime.now().isoformat()
        }

    def _get_health_status(self) -> dict:
        """Get system health status"""
        try:
            # Check database
            db_healthy = bool(self.db_manager.get_database_stats())

            # Check Redis (task queue)
            redis_healthy = True
            try:
                self.task_manager.redis_client.ping()
            except:
                redis_healthy = False

            # Check API configurations
            api_status = self.config_manager.validate_api_keys()

            overall_status = "healthy" if all([db_healthy, redis_healthy]) else "degraded"

            return {
                'status': overall_status,
                'timestamp': datetime.now().isoformat(),
                'components': {
                    'database': 'healthy' if db_healthy else 'unhealthy',
                    'redis': 'healthy' if redis_healthy else 'unhealthy',
                    'apis': api_status,
                    'task_system': 'healthy' if self.task_manager else 'unhealthy'
                },
                'version': '2.0.0'
            }

        except Exception as e:
            return {
                'status': 'error',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }

    def _get_admin_stats(self) -> dict:
        """Get admin dashboard statistics"""
        try:
            return {
                'database_stats': self.db_manager.get_database_stats(),
                'performance_stats': self.app.performance_monitor.get_performance_report(),
                'task_system_stats': self.task_manager.get_system_stats(),
                'backup_status': self.backup_manager.get_backup_status(),
                'security_status': self.config_manager.get_health_status()
            }
        except Exception as e:
            self.app.logger.error(f"Failed to get admin stats: {e}")
            return {'error': str(e)}

    def _setup_signal_handlers(self):
        """Setup signal handlers for graceful shutdown"""

        def signal_handler(sig, frame):
            self.app.logger.info(f"Received signal {sig}, shutting down gracefully...")
            self.shutdown()
            sys.exit(0)

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

    def shutdown(self):
        """Graceful shutdown of all components"""
        print("\n🛑 Shutting down Enhanced News Bias Analysis System...")

        try:
            # Stop workers
            if self.task_manager:
                self.task_manager.stop_workers()
                self.task_manager.stop_scheduler()

            # Close database connections
            if self.db_manager:
                # Database cleanup if needed
                pass

            print("✅ Shutdown complete")

        except Exception as e:
            print(f"❌ Error during shutdown: {e}")

    def run(self, host: str = '0.0.0.0', port: int = 5000, debug: bool = None):
        """Run the application"""
        if debug is None:
            debug = self.environment == 'development'

        print(f"\n🌐 Starting server on http://{host}:{port}")
        print(f"📄 API Documentation: http://{host}:{port}/docs/")
        print(f"🔍 Health Check: http://{host}:{port}/health")
        print(f"📊 Admin Dashboard: http://{host}:{port}/admin")

        if self.socketio:
            # Run with SocketIO support
            self.socketio.run(
                self.app,
                host=host,
                port=port,
                debug=debug,
                use_reloader=False  # Disable reloader to prevent duplicate workers
            )
        else:
            # Run standard Flask app
            self.app.run(
                host=host,
                port=port,
                debug=debug,
                use_reloader=False
            )


def create_app(config_file: str = None, environment: str = None) -> Flask:
    """Application factory function"""
    app_instance = EnhancedNewsAnalysisApp(config_file, environment)
    return app_instance.app





def cleanup_memory():
    """Clean up memory after heavy operations"""
    gc.collect()

    # If using PyTorch
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def check_memory_usage():
    """Check current memory usage"""
    memory = psutil.virtual_memory()
    return {
        'percent': memory.percent,
        'available_gb': memory.available / (1024 ** 3),
        'used_gb': memory.used / (1024 ** 3)
    }


# Add this to your analysis functions after processing
def _perform_synchronous_analysis(self, query: str, max_articles: int, session_id: str):
    """Perform traditional synchronous analysis"""
    try:
        # Your existing analysis code...

        # Add memory cleanup after each major step
        cleanup_memory()

        # Step 1: Collect articles
        articles = self.news_collector.get_articles_by_topic(query, max_articles)
        cleanup_memory()

        # Step 2: Analyze bias
        for article in articles:
            # Analysis code...
            pass
        cleanup_memory()

        # Continue with other steps...

    except Exception as e:
        cleanup_memory()  # Clean up even on error
        raise


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description='Enhanced News Bias Analysis System')
    parser.add_argument('--config', '-c', help='Configuration file path')
    parser.add_argument('--env', '-e', help='Environment (development/production/testing)')
    parser.add_argument('--host', default='0.0.0.0', help='Host address')
    parser.add_argument('--port', type=int, default=5000, help='Port number')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--workers', type=int, default=2, help='Number of task workers')

    args = parser.parse_args()

    # Create and run application
    app_instance = EnhancedNewsAnalysisApp(
        config_file=args.config,
        environment=args.env
    )

    try:
        app_instance.run(
            host=args.host,
            port=args.port,
            debug=args.debug
        )
    except KeyboardInterrupt:
        app_instance.shutdown()


if __name__ == '__main__':
    main()