import asyncio
import json
import logging
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Callable, Any
from dataclasses import dataclass, asdict
from collections import defaultdict, deque
import threading
import queue
from urllib import request

import redis
from flask import Flask
from flask_socketio import SocketIO, emit, join_room, leave_room, rooms
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed


@dataclass
class StreamUpdate:
    """Data structure for real-time updates"""
    update_type: str  # new_article, bias_update, analysis_complete
    data: Dict[str, Any]
    timestamp: datetime
    session_id: Optional[str] = None
    user_id: Optional[str] = None


@dataclass
class AnalysisProgress:
    """Track analysis progress for real-time updates"""
    session_id: str
    total_steps: int
    completed_steps: int
    current_step: str
    start_time: datetime
    estimated_completion: Optional[datetime] = None
    errors: List[str] = None


class WebSocketManager:
    """Manage WebSocket connections and real-time updates"""

    def __init__(self, app: Optional[Flask] = None, redis_client=None):
        self.app = app
        self.socketio = None
        self.redis_client = redis_client
        self.logger = logging.getLogger(__name__)

        # Connection management
        self.active_connections = {}
        self.room_subscriptions = defaultdict(set)

        # Message queues
        self.broadcast_queue = queue.Queue()
        self.user_queues = defaultdict(queue.Queue)

        if app:
            self.init_app(app)

    def init_app(self, app: Flask):
        """Initialize WebSocket support for Flask app"""
        self.app = app

        # Initialize SocketIO
        self.socketio = SocketIO(
            app,
            cors_allowed_origins="*",
            async_mode='threading',
            logger=True,
            engineio_logger=True
        )

        # Register event handlers
        self._register_socket_events()

        # Start background tasks
        self._start_background_tasks()

        self.logger.info("WebSocket manager initialized")

    def _register_socket_events(self):
        """Register SocketIO event handlers"""

        @self.socketio.on('connect')
        def handle_connect(auth):
            """Handle client connection"""
            client_id = request.sid

            # Authenticate if auth data provided
            user_id = None
            if auth and 'token' in auth:
                user_id = self._authenticate_websocket(auth['token'])

            self.active_connections[client_id] = {
                'user_id': user_id,
                'connected_at': datetime.now(),
                'last_activity': datetime.now(),
                'subscriptions': set()
            }

            self.logger.info(f"WebSocket client connected: {client_id}")

            # Send welcome message
            emit('connected', {
                'client_id': client_id,
                'server_time': datetime.now().isoformat(),
                'features': ['real_time_analysis', 'progress_updates', 'article_stream']
            })

        @self.socketio.on('disconnect')
        def handle_disconnect():
            """Handle client disconnection"""
            client_id = request.sid

            if client_id in self.active_connections:
                # Clean up subscriptions
                for room in self.active_connections[client_id]['subscriptions']:
                    self.room_subscriptions[room].discard(client_id)

                del self.active_connections[client_id]

            self.logger.info(f"WebSocket client disconnected: {client_id}")

        @self.socketio.on('subscribe')
        def handle_subscribe(data):
            """Handle subscription to updates"""
            client_id = request.sid
            room = data.get('room')

            if not room:
                emit('error', {'message': 'Room name required'})
                return

            # Join room
            join_room(room)

            # Update tracking
            self.active_connections[client_id]['subscriptions'].add(room)
            self.room_subscriptions[room].add(client_id)

            emit('subscribed', {'room': room})
            self.logger.info(f"Client {client_id} subscribed to {room}")

        @self.socketio.on('unsubscribe')
        def handle_unsubscribe(data):
            """Handle unsubscription from updates"""
            client_id = request.sid
            room = data.get('room')

            if room:
                leave_room(room)
                self.active_connections[client_id]['subscriptions'].discard(room)
                self.room_subscriptions[room].discard(client_id)

                emit('unsubscribed', {'room': room})

        @self.socketio.on('ping')
        def handle_ping(data):
            """Handle ping for keepalive"""
            client_id = request.sid
            if client_id in self.active_connections:
                self.active_connections[client_id]['last_activity'] = datetime.now()

            emit('pong', {'timestamp': datetime.now().isoformat()})

    def _authenticate_websocket(self, token: str) -> Optional[str]:
        """Authenticate WebSocket connection"""
        try:
            # This would integrate with your auth system
            # For demo, just return a user ID
            return "demo_user"
        except Exception as e:
            self.logger.warning(f"WebSocket authentication failed: {e}")
            return None

    def _start_background_tasks(self):
        """Start background tasks for message processing"""

        def process_broadcast_queue():
            """Process broadcast message queue"""
            while True:
                try:
                    if not self.broadcast_queue.empty():
                        message = self.broadcast_queue.get(timeout=1)
                        self._send_broadcast(message)
                except queue.Empty:
                    continue
                except Exception as e:
                    self.logger.error(f"Broadcast processing error: {e}")
                time.sleep(0.1)

        def cleanup_connections():
            """Clean up inactive connections"""
            while True:
                try:
                    cutoff_time = datetime.now() - timedelta(minutes=30)
                    inactive_clients = []

                    for client_id, info in self.active_connections.items():
                        if info['last_activity'] < cutoff_time:
                            inactive_clients.append(client_id)

                    for client_id in inactive_clients:
                        self._disconnect_client(client_id)

                except Exception as e:
                    self.logger.error(f"Connection cleanup error: {e}")

                time.sleep(300)  # Run every 5 minutes

        # Start background threads
        threading.Thread(target=process_broadcast_queue, daemon=True).start()
        threading.Thread(target=cleanup_connections, daemon=True).start()

    def _send_broadcast(self, message: Dict[str, Any]):
        """Send broadcast message to all connected clients"""
        if self.socketio:
            self.socketio.emit('broadcast', message)

    def _disconnect_client(self, client_id: str):
        """Disconnect inactive client"""
        if client_id in self.active_connections:
            del self.active_connections[client_id]

            # Clean up room subscriptions
            for room_clients in self.room_subscriptions.values():
                room_clients.discard(client_id)

    def send_analysis_progress(self, progress: AnalysisProgress):
        """Send analysis progress update"""
        room = f"analysis_{progress.session_id}"

        progress_data = {
            'type': 'analysis_progress',
            'session_id': progress.session_id,
            'progress': {
                'total_steps': progress.total_steps,
                'completed_steps': progress.completed_steps,
                'current_step': progress.current_step,
                'percentage': (progress.completed_steps / progress.total_steps) * 100,
                'estimated_completion': progress.estimated_completion.isoformat() if progress.estimated_completion else None,
                'errors': progress.errors or []
            },
            'timestamp': datetime.now().isoformat()
        }

        if self.socketio:
            self.socketio.emit('analysis_progress', progress_data, room=room)

    def send_new_article(self, article: Dict[str, Any], session_id: str):
        """Send new article update"""
        room = f"analysis_{session_id}"

        article_data = {
            'type': 'new_article',
            'article': article,
            'timestamp': datetime.now().isoformat()
        }

        if self.socketio:
            self.socketio.emit('new_article', article_data, room=room)

    def send_analysis_complete(self, session_id: str, results: Dict[str, Any]):
        """Send analysis completion notification"""
        room = f"analysis_{session_id}"

        completion_data = {
            'type': 'analysis_complete',
            'session_id': session_id,
            'results': results,
            'timestamp': datetime.now().isoformat()
        }

        if self.socketio:
            self.socketio.emit('analysis_complete', completion_data, room=room)

    def get_connection_stats(self) -> Dict[str, Any]:
        """Get WebSocket connection statistics"""
        now = datetime.now()

        stats = {
            'total_connections': len(self.active_connections),
            'authenticated_connections': sum(
                1 for conn in self.active_connections.values()
                if conn['user_id'] is not None
            ),
            'rooms': {
                room: len(clients)
                for room, clients in self.room_subscriptions.items()
            },
            'uptime_minutes': 0,  # Would track actual uptime
            'messages_sent': 0,  # Would track message counts
            'last_update': now.isoformat()
        }

        return stats


class RealTimeNewsStream:
    """Real-time news article streaming"""

    def __init__(self, websocket_manager: WebSocketManager, news_collector):
        self.websocket_manager = websocket_manager
        self.news_collector = news_collector
        self.logger = logging.getLogger(__name__)

        # Streaming configuration
        self.streaming_queries = set()
        self.article_cache = deque(maxlen=1000)
        self.seen_articles = set()

        # Start streaming
        self._start_streaming()

    def _start_streaming(self):
        """Start real-time article streaming"""

        def stream_articles():
            """Background article streaming"""
            while True:
                try:
                    for query in list(self.streaming_queries):
                        self._fetch_and_stream_articles(query)

                    time.sleep(300)  # Check every 5 minutes

                except Exception as e:
                    self.logger.error(f"Article streaming error: {e}")
                    time.sleep(60)  # Wait before retrying

        threading.Thread(target=stream_articles, daemon=True).start()

    def add_streaming_query(self, query: str):
        """Add query to streaming list"""
        self.streaming_queries.add(query)
        self.logger.info(f"Added streaming query: {query}")

    def remove_streaming_query(self, query: str):
        """Remove query from streaming list"""
        self.streaming_queries.discard(query)
        self.logger.info(f"Removed streaming query: {query}")

    def _fetch_and_stream_articles(self, query: str):
        """Fetch and stream new articles for query"""
        try:
            # Fetch recent articles
            articles = self.news_collector.get_articles_by_topic(query, max_articles=10)

            new_articles = []
            for article in articles:
                article_hash = self._get_article_hash(article)

                if article_hash not in self.seen_articles:
                    self.seen_articles.add(article_hash)
                    new_articles.append(article)

                    # Add to cache
                    self.article_cache.append({
                        'article': article,
                        'query': query,
                        'timestamp': datetime.now()
                    })

            # Stream new articles
            for article in new_articles:
                self._stream_article(article, query)

        except Exception as e:
            self.logger.error(f"Failed to fetch articles for {query}: {e}")

    def _get_article_hash(self, article: Dict[str, Any]) -> str:
        """Generate hash for article deduplication"""
        import hashlib

        # Use URL and title for unique identification
        content = f"{article.get('url', '')}{article.get('title', '')}"
        return hashlib.md5(content.encode()).hexdigest()

    def _stream_article(self, article: Dict[str, Any], query: str):
        """Stream article to subscribed clients"""
        if self.websocket_manager.socketio:
            self.websocket_manager.socketio.emit('live_article', {
                'article': article,
                'query': query,
                'timestamp': datetime.now().isoformat()
            }, room=f"stream_{query}")


class ProgressTracker:
    """Track and broadcast analysis progress"""

    def __init__(self, websocket_manager: WebSocketManager):
        self.websocket_manager = websocket_manager
        self.active_sessions = {}
        self.logger = logging.getLogger(__name__)

    def start_session(self, session_id: str, total_steps: int) -> AnalysisProgress:
        """Start tracking progress for a session"""
        progress = AnalysisProgress(
            session_id=session_id,
            total_steps=total_steps,
            completed_steps=0,
            current_step="Initializing",
            start_time=datetime.now(),
            errors=[]
        )

        self.active_sessions[session_id] = progress
        self.websocket_manager.send_analysis_progress(progress)

        return progress

    def update_progress(self, session_id: str, step_name: str, increment: int = 1):
        """Update progress for a session"""
        if session_id not in self.active_sessions:
            return

        progress = self.active_sessions[session_id]
        progress.completed_steps += increment
        progress.current_step = step_name

        # Calculate estimated completion
        if progress.completed_steps > 0:
            elapsed_time = datetime.now() - progress.start_time
            time_per_step = elapsed_time / progress.completed_steps
            remaining_steps = progress.total_steps - progress.completed_steps
            progress.estimated_completion = datetime.now() + (time_per_step * remaining_steps)

        self.websocket_manager.send_analysis_progress(progress)

    def add_error(self, session_id: str, error_message: str):
        """Add error to session progress"""
        if session_id not in self.active_sessions:
            return

        progress = self.active_sessions[session_id]
        progress.errors.append({
            'message': error_message,
            'timestamp': datetime.now().isoformat()
        })

        self.websocket_manager.send_analysis_progress(progress)

    def complete_session(self, session_id: str, results: Dict[str, Any]):
        """Mark session as complete"""
        if session_id in self.active_sessions:
            progress = self.active_sessions[session_id]
            progress.completed_steps = progress.total_steps
            progress.current_step = "Complete"

            self.websocket_manager.send_analysis_progress(progress)
            self.websocket_manager.send_analysis_complete(session_id, results)

            # Clean up
            del self.active_sessions[session_id]

    def get_session_progress(self, session_id: str) -> Optional[AnalysisProgress]:
        """Get current progress for a session"""
        return self.active_sessions.get(session_id)


class LiveAnalysisEngine:
    """Engine for live news analysis with real-time updates"""

    def __init__(self, websocket_manager: WebSocketManager,
                 news_collector, bias_analyzer, topic_extractor, perspective_matcher):
        self.websocket_manager = websocket_manager
        self.news_collector = news_collector
        self.bias_analyzer = bias_analyzer
        self.topic_extractor = topic_extractor
        self.perspective_matcher = perspective_matcher

        self.progress_tracker = ProgressTracker(websocket_manager)
        self.logger = logging.getLogger(__name__)

    async def analyze_with_updates(self, query: str, session_id: str,
                                   max_articles: int = 25) -> Dict[str, Any]:
        """Perform analysis with real-time progress updates"""

        # Start progress tracking
        total_steps = 6  # Collection, bias analysis, topic extraction, perspective matching, finalization
        progress = self.progress_tracker.start_session(session_id, total_steps)

        try:
            # Step 1: Article Collection
            self.progress_tracker.update_progress(session_id, "Collecting articles from multiple sources")
            articles = await self._collect_articles_async(query, max_articles, session_id)

            if not articles:
                raise Exception("No articles found")

            # Step 2: Bias Analysis
            self.progress_tracker.update_progress(session_id, "Analyzing political bias")
            articles = await self._analyze_bias_async(articles, session_id)

            # Step 3: Topic Extraction
            self.progress_tracker.update_progress(session_id, "Extracting topics and calculating similarities")
            articles = self.topic_extractor.extract_topics_and_similarity(articles)

            # Step 4: Perspective Matching
            self.progress_tracker.update_progress(session_id, "Finding alternative perspectives")
            target_idx = self._find_best_target_article(articles)
            alternatives = self.perspective_matcher.find_alternative_perspectives(
                articles, target_idx, max_alternatives=8
            )

            # Step 5: Finalization
            self.progress_tracker.update_progress(session_id, "Finalizing results")
            results = self._compile_results(query, articles[target_idx], alternatives, articles)

            # Step 6: Complete
            self.progress_tracker.update_progress(session_id, "Analysis complete")
            self.progress_tracker.complete_session(session_id, results)

            return results

        except Exception as e:
            self.progress_tracker.add_error(session_id, str(e))
            self.logger.error(f"Live analysis failed for session {session_id}: {e}")
            raise

    async def _collect_articles_async(self, query: str, max_articles: int,
                                      session_id: str) -> List[Dict[str, Any]]:
        """Collect articles asynchronously with progress updates"""

        # Use thread pool for parallel collection
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = []

            # Submit collection tasks
            collectors = [
                ('NewsAPI', self.news_collector._collect_from_newsapi_enhanced),
                ('Guardian', self.news_collector._collect_from_guardian_enhanced),
                ('NYTimes', self.news_collector._collect_from_nytimes_enhanced),
                ('RSS', self.news_collector._collect_from_rss_enhanced)
            ]

            for source_name, collector_func in collectors:
                future = executor.submit(collector_func, query)
                futures.append((source_name, future))

            # Collect results as they complete
            all_articles = []
            for source_name, future in futures:
                try:
                    articles = future.result(timeout=30)
                    all_articles.extend(articles)

                    # Send update for each source completion
                    self.websocket_manager.socketio.emit('source_complete', {
                        'source': source_name,
                        'articles_count': len(articles),
                        'session_id': session_id
                    }, room=f"analysis_{session_id}")

                except Exception as e:
                    self.logger.warning(f"Collection from {source_name} failed: {e}")

        # Remove duplicates and limit results
        unique_articles = self.news_collector._advanced_deduplication(all_articles)
        final_articles = self.news_collector._rank_and_limit_articles(unique_articles, max_articles)

        return final_articles

    async def _analyze_bias_async(self, articles: List[Dict[str, Any]],
                                  session_id: str) -> List[Dict[str, Any]]:
        """Analyze bias asynchronously with progress updates"""

        processed_articles = []
        total_articles = len(articles)

        for i, article in enumerate(articles):
            try:
                # Perform bias analysis
                full_text = f"{article['title']} {article['description']} {article.get('content', '')}"
                bias_result = self.bias_analyzer.analyze_bias_comprehensive(full_text)

                # Update article
                article.update(bias_result)
                processed_articles.append(article)

                # Send individual article update
                self.websocket_manager.send_new_article(article, session_id)

                # Send batch progress update every 5 articles
                if (i + 1) % 5 == 0 or i == total_articles - 1:
                    progress_msg = f"Analyzed {i + 1}/{total_articles} articles"
                    self.websocket_manager.socketio.emit('batch_progress', {
                        'message': progress_msg,
                        'processed': i + 1,
                        'total': total_articles,
                        'session_id': session_id
                    }, room=f"analysis_{session_id}")

            except Exception as e:
                self.logger.warning(f"Bias analysis failed for article {i}: {e}")
                processed_articles.append(article)  # Add without bias analysis

        return processed_articles

    def _find_best_target_article(self, articles: List[Dict[str, Any]]) -> int:
        """Find best target article for perspective matching"""
        if not articles:
            return 0

        best_idx = 0
        best_score = 0

        for i, article in enumerate(articles):
            score = 0

            # Quality factors
            score += article.get('quality_metrics', {}).get('overall_quality', 0) * 0.3
            score += article.get('confidence', 0) * 0.3
            score += article.get('relevance_score', 0) * 0.2
            score += article.get('reliability_score', 0.5) * 0.2

            # Prefer articles with clear political lean
            if article.get('political_lean') in ['left', 'right']:
                score += 0.1

            if score > best_score:
                best_score = score
                best_idx = i

        return best_idx

    def _compile_results(self, query: str, target_article: Dict[str, Any],
                         alternatives: List[Dict[str, Any]],
                         all_articles: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compile final analysis results"""

        return {
            'query': query,
            'target_article': target_article,
            'alternatives': alternatives,
            'all_articles': all_articles,
            'analysis_timestamp': datetime.now().isoformat(),
            'summary': {
                'total_articles': len(all_articles),
                'alternatives_found': len(alternatives),
                'political_distribution': self._calculate_political_distribution(all_articles),
                'average_quality': self._calculate_average_quality(all_articles)
            }
        }

    def _calculate_political_distribution(self, articles: List[Dict[str, Any]]) -> Dict[str, int]:
        """Calculate political distribution of articles"""
        distribution = {'left': 0, 'center': 0, 'right': 0}

        for article in articles:
            lean = article.get('political_lean', 'center')
            if lean in distribution:
                distribution[lean] += 1

        return distribution

    def _calculate_average_quality(self, articles: List[Dict[str, Any]]) -> float:
        """Calculate average quality score of articles"""
        if not articles:
            return 0.0

        total_quality = sum(
            article.get('quality_metrics', {}).get('overall_quality', 0)
            for article in articles
        )

        return total_quality / len(articles)


# Global instances
_websocket_manager = None
_realtime_stream = None
_live_analysis_engine = None


def get_websocket_manager() -> WebSocketManager:
    """Get global WebSocket manager instance"""
    global _websocket_manager
    if _websocket_manager is None:
        _websocket_manager = WebSocketManager()
    return _websocket_manager


def init_realtime_system(app, news_collector, bias_analyzer, topic_extractor, perspective_matcher):
    """Initialize real-time processing system"""
    global _realtime_stream, _live_analysis_engine

    # Initialize WebSocket manager
    websocket_manager = get_websocket_manager()
    websocket_manager.init_app(app)

    # Initialize real-time stream
    _realtime_stream = RealTimeNewsStream(websocket_manager, news_collector)

    # Initialize live analysis engine
    _live_analysis_engine = LiveAnalysisEngine(
        websocket_manager, news_collector, bias_analyzer,
        topic_extractor, perspective_matcher
    )

    # Store in app context
    app.websocket_manager = websocket_manager
    app.realtime_stream = _realtime_stream
    app.live_analysis_engine = _live_analysis_engine

    return websocket_manager.socketio