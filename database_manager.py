import sqlite3
import json
import hashlib
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
import logging
from contextlib import contextmanager
import threading
from dataclasses import dataclass


@dataclass
class Article:
    """Data class for article representation"""
    id: Optional[int] = None
    title: str = ""
    description: str = ""
    content: str = ""
    url: str = ""
    source: str = ""
    api_source: str = ""
    political_lean: str = "center"
    confidence: float = 0.0
    sentiment: float = 0.0
    bias_strength: str = "weak"
    reliability_score: float = 0.5
    published_at: str = ""
    created_at: Optional[str] = None
    query_hash: Optional[str] = None


@dataclass
class AnalysisSession:
    """Data class for analysis session tracking"""
    id: Optional[int] = None
    query: str = ""
    query_hash: str = ""
    total_articles: int = 0
    alternatives_found: int = 0
    target_article_id: Optional[int] = None
    processing_time: float = 0.0
    created_at: Optional[str] = None


class DatabaseManager:
    """Advanced database manager for news analysis system"""

    def __init__(self, db_path: str = "news_analysis.db"):
        self.db_path = db_path
        self.logger = logging.getLogger(__name__)
        self.lock = threading.Lock()
        self._initialize_database()

    def _initialize_database(self):
        """Initialize database with all required tables"""
        with self._get_connection() as conn:
            self._create_tables(conn)
            self._create_indexes(conn)

    @contextmanager
    def _get_connection(self):
        """Thread-safe database connection context manager"""
        with self.lock:
            conn = sqlite3.connect(self.db_path, timeout=30)
            conn.row_factory = sqlite3.Row  # Enable dict-like access
            try:
                yield conn
            finally:
                conn.close()

    def _create_tables(self, conn: sqlite3.Connection):
        """Create all database tables"""

        # Articles table
        conn.execute("""
                     CREATE TABLE IF NOT EXISTS articles
                     (
                         id
                         INTEGER
                         PRIMARY
                         KEY
                         AUTOINCREMENT,
                         title
                         TEXT
                         NOT
                         NULL,
                         description
                         TEXT,
                         content
                         TEXT,
                         url
                         TEXT
                         UNIQUE,
                         source
                         TEXT,
                         api_source
                         TEXT,
                         political_lean
                         TEXT
                         DEFAULT
                         'center',
                         confidence
                         REAL
                         DEFAULT
                         0.0,
                         sentiment
                         REAL
                         DEFAULT
                         0.0,
                         bias_strength
                         TEXT
                         DEFAULT
                         'weak',
                         reliability_score
                         REAL
                         DEFAULT
                         0.5,
                         published_at
                         TEXT,
                         created_at
                         TEXT
                         DEFAULT
                         CURRENT_TIMESTAMP,
                         query_hash
                         TEXT,
                         metadata
                         JSON
                     )
                     """)

        # Analysis sessions table
        conn.execute("""
                     CREATE TABLE IF NOT EXISTS analysis_sessions
                     (
                         id
                         INTEGER
                         PRIMARY
                         KEY
                         AUTOINCREMENT,
                         query
                         TEXT
                         NOT
                         NULL,
                         query_hash
                         TEXT
                         NOT
                         NULL,
                         total_articles
                         INTEGER
                         DEFAULT
                         0,
                         alternatives_found
                         INTEGER
                         DEFAULT
                         0,
                         target_article_id
                         INTEGER,
                         processing_time
                         REAL
                         DEFAULT
                         0.0,
                         created_at
                         TEXT
                         DEFAULT
                         CURRENT_TIMESTAMP,
                         session_data
                         JSON,
                         FOREIGN
                         KEY
                     (
                         target_article_id
                     ) REFERENCES articles
                     (
                         id
                     )
                         )
                     """)

        # Article similarities table
        conn.execute("""
                     CREATE TABLE IF NOT EXISTS article_similarities
                     (
                         id
                         INTEGER
                         PRIMARY
                         KEY
                         AUTOINCREMENT,
                         article1_id
                         INTEGER,
                         article2_id
                         INTEGER,
                         similarity_score
                         REAL,
                         similarity_method
                         TEXT,
                         created_at
                         TEXT
                         DEFAULT
                         CURRENT_TIMESTAMP,
                         FOREIGN
                         KEY
                     (
                         article1_id
                     ) REFERENCES articles
                     (
                         id
                     ),
                         FOREIGN KEY
                     (
                         article2_id
                     ) REFERENCES articles
                     (
                         id
                     ),
                         UNIQUE
                     (
                         article1_id,
                         article2_id,
                         similarity_method
                     )
                         )
                     """)

        # Alternative perspectives table
        conn.execute("""
                     CREATE TABLE IF NOT EXISTS alternative_perspectives
                     (
                         id
                         INTEGER
                         PRIMARY
                         KEY
                         AUTOINCREMENT,
                         session_id
                         INTEGER,
                         target_article_id
                         INTEGER,
                         alternative_article_id
                         INTEGER,
                         similarity_score
                         REAL,
                         perspective_difference
                         REAL,
                         composite_score
                         REAL,
                         rank_position
                         INTEGER,
                         created_at
                         TEXT
                         DEFAULT
                         CURRENT_TIMESTAMP,
                         FOREIGN
                         KEY
                     (
                         session_id
                     ) REFERENCES analysis_sessions
                     (
                         id
                     ),
                         FOREIGN KEY
                     (
                         target_article_id
                     ) REFERENCES articles
                     (
                         id
                     ),
                         FOREIGN KEY
                     (
                         alternative_article_id
                     ) REFERENCES articles
                     (
                         id
                     )
                         )
                     """)

        # Performance metrics table
        conn.execute("""
                     CREATE TABLE IF NOT EXISTS performance_metrics
                     (
                         id
                         INTEGER
                         PRIMARY
                         KEY
                         AUTOINCREMENT,
                         metric_name
                         TEXT
                         NOT
                         NULL,
                         metric_value
                         REAL,
                         metric_unit
                         TEXT,
                         session_id
                         INTEGER,
                         created_at
                         TEXT
                         DEFAULT
                         CURRENT_TIMESTAMP,
                         metadata
                         JSON,
                         FOREIGN
                         KEY
                     (
                         session_id
                     ) REFERENCES analysis_sessions
                     (
                         id
                     )
                         )
                     """)

        # Cache table for API responses
        conn.execute("""
                     CREATE TABLE IF NOT EXISTS api_cache
                     (
                         id
                         INTEGER
                         PRIMARY
                         KEY
                         AUTOINCREMENT,
                         cache_key
                         TEXT
                         UNIQUE
                         NOT
                         NULL,
                         cache_data
                         JSON
                         NOT
                         NULL,
                         expires_at
                         TEXT
                         NOT
                         NULL,
                         created_at
                         TEXT
                         DEFAULT
                         CURRENT_TIMESTAMP
                     )
                     """)

        conn.commit()
        self.logger.info("Database tables initialized successfully")

    def _create_indexes(self, conn: sqlite3.Connection):
        """Create database indexes for performance"""
        indexes = [
            "CREATE INDEX IF NOT EXISTS idx_articles_url ON articles(url)",
            "CREATE INDEX IF NOT EXISTS idx_articles_query_hash ON articles(query_hash)",
            "CREATE INDEX IF NOT EXISTS idx_articles_political_lean ON articles(political_lean)",
            "CREATE INDEX IF NOT EXISTS idx_articles_created_at ON articles(created_at)",
            "CREATE INDEX IF NOT EXISTS idx_sessions_query_hash ON analysis_sessions(query_hash)",
            "CREATE INDEX IF NOT EXISTS idx_sessions_created_at ON analysis_sessions(created_at)",
            "CREATE INDEX IF NOT EXISTS idx_similarities_article1 ON article_similarities(article1_id)",
            "CREATE INDEX IF NOT EXISTS idx_similarities_article2 ON article_similarities(article2_id)",
            "CREATE INDEX IF NOT EXISTS idx_cache_key ON api_cache(cache_key)",
            "CREATE INDEX IF NOT EXISTS idx_cache_expires ON api_cache(expires_at)"
        ]

        for index_sql in indexes:
            conn.execute(index_sql)

        conn.commit()
        self.logger.info("Database indexes created successfully")

    def save_article(self, article_data: Dict) -> int:
        """Save article to database and return article ID"""
        with self._get_connection() as conn:
            # Check if article already exists
            existing = conn.execute(
                "SELECT id FROM articles WHERE url = ?",
                (article_data.get('url', ''),)
            ).fetchone()

            if existing:
                # Update existing article
                article_id = existing['id']
                self._update_article(conn, article_id, article_data)
                return article_id
            else:
                # Insert new article
                return self._insert_article(conn, article_data)

    def _insert_article(self, conn: sqlite3.Connection, article_data: Dict) -> int:
        """Insert new article into database"""
        metadata = {
            'key_indicators': article_data.get('key_indicators', []),
            'method_breakdown': article_data.get('method_breakdown', {}),
            'topics': article_data.get('topics', {}),
            'quality_metrics': article_data.get('quality_metrics', {}),
            'similarities': {}  # Store separately in similarities table
        }

        cursor = conn.execute("""
                              INSERT INTO articles (title, description, content, url, source, api_source,
                                                    political_lean, confidence, sentiment, bias_strength,
                                                    reliability_score, published_at, query_hash, metadata)
                              VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                              """, (
                                  article_data.get('title', ''),
                                  article_data.get('description', ''),
                                  article_data.get('content', ''),
                                  article_data.get('url', ''),
                                  article_data.get('source', ''),
                                  article_data.get('api_source', ''),
                                  article_data.get('political_lean', 'center'),
                                  article_data.get('confidence', 0.0),
                                  article_data.get('sentiment', 0.0),
                                  article_data.get('bias_strength', 'weak'),
                                  article_data.get('reliability_score', 0.5),
                                  article_data.get('published_at', ''),
                                  article_data.get('query_hash', ''),
                                  json.dumps(metadata)
                              ))

        conn.commit()
        article_id = cursor.lastrowid

        # Save similarities if available
        if 'similarities' in article_data:
            self._save_similarities(conn, article_id, article_data['similarities'])

        return article_id

    def _update_article(self, conn: sqlite3.Connection, article_id: int, article_data: Dict):
        """Update existing article with new analysis data"""
        metadata = {
            'key_indicators': article_data.get('key_indicators', []),
            'method_breakdown': article_data.get('method_breakdown', {}),
            'topics': article_data.get('topics', {}),
            'quality_metrics': article_data.get('quality_metrics', {})
        }

        conn.execute("""
                     UPDATE articles
                     SET political_lean    = ?,
                         confidence        = ?,
                         sentiment         = ?,
                         bias_strength     = ?,
                         reliability_score = ?,
                         metadata          = ?
                     WHERE id = ?
                     """, (
                         article_data.get('political_lean', 'center'),
                         article_data.get('confidence', 0.0),
                         article_data.get('sentiment', 0.0),
                         article_data.get('bias_strength', 'weak'),
                         article_data.get('reliability_score', 0.5),
                         json.dumps(metadata),
                         article_id
                     ))

        conn.commit()

    def _save_similarities(self, conn: sqlite3.Connection, article_id: int, similarities: Dict):
        """Save article similarities to database"""
        for method, sim_dict in similarities.items():
            for other_idx, similarity_score in sim_dict.items():
                # Note: other_idx would need to be converted to article_id
                # This is simplified - in practice you'd need to track article indices
                conn.execute("""
                    INSERT OR REPLACE INTO article_similarities 
                    (article1_id, article2_id, similarity_score, similarity_method)
                    VALUES (?, ?, ?, ?)
                """, (article_id, int(other_idx), similarity_score, method))

        conn.commit()

    def create_analysis_session(self, query: str, session_data: Dict = None) -> int:
        """Create new analysis session and return session ID"""
        query_hash = hashlib.md5(query.encode()).hexdigest()

        with self._get_connection() as conn:
            cursor = conn.execute("""
                                  INSERT INTO analysis_sessions (query, query_hash, session_data)
                                  VALUES (?, ?, ?)
                                  """, (query, query_hash, json.dumps(session_data or {})))

            conn.commit()
            return cursor.lastrowid

    def update_analysis_session(self, session_id: int, updates: Dict):
        """Update analysis session with results"""
        with self._get_connection() as conn:
            # Build dynamic update query
            set_clauses = []
            values = []

            for field, value in updates.items():
                if field in ['total_articles', 'alternatives_found', 'target_article_id', 'processing_time']:
                    set_clauses.append(f"{field} = ?")
                    values.append(value)
                elif field == 'session_data':
                    set_clauses.append("session_data = ?")
                    values.append(json.dumps(value))

            if set_clauses:
                values.append(session_id)
                query = f"UPDATE analysis_sessions SET {', '.join(set_clauses)} WHERE id = ?"
                conn.execute(query, values)
                conn.commit()

    def save_alternative_perspectives(self, session_id: int, target_article_id: int,
                                      alternatives: List[Dict]):
        """Save alternative perspectives for a session"""
        with self._get_connection() as conn:
            for rank, alt in enumerate(alternatives, 1):
                alt_article_id = self.save_article(alt['article'])

                conn.execute("""
                             INSERT INTO alternative_perspectives (session_id, target_article_id,
                                                                   alternative_article_id,
                                                                   similarity_score, perspective_difference,
                                                                   composite_score, rank_position)
                             VALUES (?, ?, ?, ?, ?, ?, ?)
                             """, (
                                 session_id, target_article_id, alt_article_id,
                                 alt.get('similarity', 0.0),
                                 alt.get('perspective_difference', 0.0),
                                 alt.get('composite_score', 0.0),
                                 rank
                             ))

            conn.commit()

    def get_articles_by_query_hash(self, query_hash: str,
                                   max_age_hours: int = 24) -> List[Dict]:
        """Retrieve cached articles for a query hash"""
        cutoff_time = (datetime.now() - timedelta(hours=max_age_hours)).isoformat()

        with self._get_connection() as conn:
            rows = conn.execute("""
                                SELECT *
                                FROM articles
                                WHERE query_hash = ?
                                  AND created_at > ?
                                ORDER BY created_at DESC
                                """, (query_hash, cutoff_time)).fetchall()

            articles = []
            for row in rows:
                article = dict(row)
                if article['metadata']:
                    metadata = json.loads(article['metadata'])
                    article.update(metadata)
                articles.append(article)

            return articles

    def get_analysis_sessions(self, limit: int = 50) -> List[Dict]:
        """Get recent analysis sessions with statistics"""
        with self._get_connection() as conn:
            rows = conn.execute("""
                                SELECT s.*, a.title as target_title, a.political_lean as target_lean
                                FROM analysis_sessions s
                                         LEFT JOIN articles a ON s.target_article_id = a.id
                                ORDER BY s.created_at DESC LIMIT ?
                                """, (limit,)).fetchall()

            sessions = []
            for row in rows:
                session = dict(row)
                if session['session_data']:
                    session_data = json.loads(session['session_data'])
                    session.update(session_data)
                sessions.append(session)

            return sessions

    def get_performance_statistics(self, hours: int = 24) -> Dict:
        """Get performance statistics for the last N hours"""
        cutoff_time = (datetime.now() - timedelta(hours=hours)).isoformat()

        with self._get_connection() as conn:
            # Session statistics
            session_stats = conn.execute("""
                                         SELECT COUNT(*)                as total_sessions,
                                                AVG(total_articles)     as avg_articles_per_session,
                                                AVG(alternatives_found) as avg_alternatives_per_session,
                                                AVG(processing_time)    as avg_processing_time,
                                                MAX(processing_time)    as max_processing_time
                                         FROM analysis_sessions
                                         WHERE created_at > ?
                                         """, (cutoff_time,)).fetchone()

            # Article statistics
            article_stats = conn.execute("""
                                         SELECT COUNT(*)               as total_articles,
                                                COUNT(DISTINCT source) as unique_sources,
                                                political_lean,
                                                COUNT(*) as count
                                         FROM articles
                                         WHERE created_at > ?
                                         GROUP BY political_lean
                                         """, (cutoff_time,)).fetchall()

            # Political distribution
            political_distribution = {row['political_lean']: row['count']
                                      for row in article_stats}

            return {
                'session_statistics': dict(session_stats) if session_stats else {},
                'article_statistics': {
                    'total_articles': sum(political_distribution.values()),
                    'political_distribution': political_distribution
                },
                'time_period': f"Last {hours} hours"
            }

    def save_performance_metric(self, session_id: int, metric_name: str,
                                metric_value: float, metric_unit: str = "",
                                metadata: Dict = None):
        """Save performance metric for a session"""
        with self._get_connection() as conn:
            conn.execute("""
                         INSERT INTO performance_metrics
                             (session_id, metric_name, metric_value, metric_unit, metadata)
                         VALUES (?, ?, ?, ?, ?)
                         """, (session_id, metric_name, metric_value, metric_unit,
                               json.dumps(metadata or {})))
            conn.commit()

    def cleanup_old_data(self, days: int = 30):
        """Clean up old data to manage database size"""
        cutoff_time = (datetime.now() - timedelta(days=days)).isoformat()

        with self._get_connection() as conn:
            # Clean up old cache entries
            conn.execute("DELETE FROM api_cache WHERE expires_at < ?", (datetime.now().isoformat(),))

            # Clean up old sessions and related data
            old_sessions = conn.execute("""
                                        SELECT id
                                        FROM analysis_sessions
                                        WHERE created_at < ?
                                        """, (cutoff_time,)).fetchall()

            session_ids = [row['id'] for row in old_sessions]

            if session_ids:
                placeholders = ','.join(['?'] * len(session_ids))

                # Delete related data
                conn.execute(f"DELETE FROM alternative_perspectives WHERE session_id IN ({placeholders})", session_ids)
                conn.execute(f"DELETE FROM performance_metrics WHERE session_id IN ({placeholders})", session_ids)
                conn.execute(f"DELETE FROM analysis_sessions WHERE id IN ({placeholders})", session_ids)

            # Clean up orphaned articles (not referenced by any session)
            conn.execute("""
                         DELETE
                         FROM articles
                         WHERE id NOT IN (SELECT DISTINCT target_article_id
                                          FROM analysis_sessions
                                          WHERE target_article_id IS NOT NULL
                                          UNION
                                          SELECT DISTINCT alternative_article_id
                                          FROM alternative_perspectives)
                           AND created_at < ?
                         """, (cutoff_time,))

            conn.commit()

        self.logger.info(f"Cleaned up data older than {days} days")

    def export_data(self, output_file: str, format: str = 'json'):
        """Export database data for analysis or backup"""
        with self._get_connection() as conn:
            # Export all tables
            data = {}

            tables = ['articles', 'analysis_sessions', 'alternative_perspectives',
                      'article_similarities', 'performance_metrics']

            for table in tables:
                rows = conn.execute(f"SELECT * FROM {table}").fetchall()
                data[table] = [dict(row) for row in rows]

        if format.lower() == 'json':
            with open(output_file, 'w') as f:
                json.dump(data, f, indent=2, default=str)
        else:
            raise ValueError(f"Unsupported export format: {format}")

        self.logger.info(f"Data exported to {output_file}")

    def get_database_stats(self) -> Dict:
        """Get database size and table statistics"""
        with self._get_connection() as conn:
            # Table row counts
            stats = {}
            tables = ['articles', 'analysis_sessions', 'alternative_perspectives',
                      'article_similarities', 'performance_metrics', 'api_cache']

            for table in tables:
                count = conn.execute(f"SELECT COUNT(*) as count FROM {table}").fetchone()
                stats[f"{table}_count"] = count['count']

            # Database file size
            import os
            if os.path.exists(self.db_path):
                stats['database_size_mb'] = round(os.path.getsize(self.db_path) / (1024 * 1024), 2)
            else:
                stats['database_size_mb'] = 0

            # Recent activity
            recent_sessions = conn.execute("""
                                           SELECT COUNT(*) as count
                                           FROM analysis_sessions
                                           WHERE created_at > ?
                                           """, ((datetime.now() - timedelta(hours=24)).isoformat(),)).fetchone()

            stats['sessions_last_24h'] = recent_sessions['count']

            return stats


# Singleton database manager instance
_db_manager = None


def get_database_manager(db_path: str = "news_analysis.db") -> DatabaseManager:
    """Get singleton database manager instance"""
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager(db_path)
    return _db_manager