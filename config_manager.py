import os
import json
import logging
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
from pathlib import Path
import yaml
from datetime import datetime


@dataclass
class APIConfig:
    """Configuration for external APIs"""
    newsapi_key: str = ""
    guardian_key: str = "test"
    nytimes_key: str = ""
    rate_limits: Dict[str, int] = field(default_factory=lambda: {
        'newsapi': 1000,
        'guardian': float('inf'),
        'nytimes': 1000
    })
    timeouts: Dict[str, int] = field(default_factory=lambda: {
        'newsapi': 10,
        'guardian': 15,
        'nytimes': 15,
        'rss': 20
    })


@dataclass
class DatabaseConfig:
    """Database configuration"""
    url: str = "sqlite:///data/news_analysis.db"
    pool_size: int = 10
    max_overflow: int = 20
    pool_timeout: int = 30
    pool_recycle: int = 3600
    echo: bool = False


@dataclass
class CacheConfig:
    """Caching configuration"""
    redis_url: str = "redis://localhost:6379/0"
    default_ttl: int = 3600
    max_memory: str = "256mb"
    eviction_policy: str = "allkeys-lru"
    enabled: bool = True


@dataclass
class SecurityConfig:
    """Security configuration"""
    secret_key: str = "dev-key-change-in-production"
    jwt_secret: str = "jwt-secret-change-in-production"
    jwt_expiration: int = 3600
    rate_limit_per_minute: int = 60
    cors_origins: List[str] = field(default_factory=lambda: ["*"])
    allowed_hosts: List[str] = field(default_factory=lambda: ["localhost", "127.0.0.1"])


@dataclass
class PerformanceConfig:
    """Performance and monitoring configuration"""
    workers: int = 4
    max_requests: int = 1000
    max_requests_jitter: int = 100
    timeout: int = 120
    keepalive: int = 5
    monitoring_enabled: bool = True
    metrics_retention_days: int = 30


@dataclass
class LoggingConfig:
    """Logging configuration"""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file_path: str = "logs/app.log"
    max_file_size: int = 10485760  # 10MB
    backup_count: int = 5
    console_output: bool = True


class ConfigurationManager:
    """Advanced configuration management system"""

    def __init__(self, config_file: Optional[str] = None, environment: str = "development"):
        self.environment = environment
        self.config_file = config_file
        self.logger = logging.getLogger(__name__)

        # Configuration objects
        self.api = APIConfig()
        self.database = DatabaseConfig()
        self.cache = CacheConfig()
        self.security = SecurityConfig()
        self.performance = PerformanceConfig()
        self.logging_config = LoggingConfig()

        # Load configuration
        self._load_configuration()
        self._validate_configuration()
        self._setup_logging()

    def _load_configuration(self):
        """Load configuration from multiple sources in priority order"""
        # 1. Load default configuration
        self._load_defaults()

        # 2. Load from configuration file (YAML/JSON)
        if self.config_file and os.path.exists(self.config_file):
            self._load_from_file(self.config_file)

        # 3. Load environment-specific configuration
        env_config_file = f"config/{self.environment}.yml"
        if os.path.exists(env_config_file):
            self._load_from_file(env_config_file)

        # 4. Load from environment variables (highest priority)
        self._load_from_environment()

        self.logger.info(f"Configuration loaded for environment: {self.environment}")

    def _load_defaults(self):
        """Load default configuration values"""
        if self.environment == "production":
            self.logging_config.level = "WARNING"
            self.database.echo = False
            self.security.cors_origins = []
        elif self.environment == "development":
            self.logging_config.level = "DEBUG"
            self.database.echo = True
            self.performance.workers = 1
        elif self.environment == "testing":
            self.logging_config.level = "ERROR"
            self.database.url = "sqlite:///:memory:"
            self.cache.enabled = False

    def _load_from_file(self, file_path: str):
        """Load configuration from YAML or JSON file"""
        try:
            with open(file_path, 'r') as f:
                if file_path.endswith('.yml') or file_path.endswith('.yaml'):
                    config_data = yaml.safe_load(f)
                else:
                    config_data = json.load(f)

            self._apply_config_data(config_data)
            self.logger.info(f"Configuration loaded from: {file_path}")

        except Exception as e:
            self.logger.warning(f"Failed to load configuration from {file_path}: {e}")

    def _load_from_environment(self):
        """Load configuration from environment variables"""
        # API Configuration
        self.api.newsapi_key = os.getenv('NEWS_API_KEY', self.api.newsapi_key)
        self.api.guardian_key = os.getenv('GUARDIAN_API_KEY', self.api.guardian_key)
        self.api.nytimes_key = os.getenv('NYTIMES_API_KEY', self.api.nytimes_key)

        # Database Configuration
        self.database.url = os.getenv('DATABASE_URL', self.database.url)

        # Cache Configuration
        self.cache.redis_url = os.getenv('REDIS_URL', self.cache.redis_url)
        self.cache.enabled = os.getenv('CACHE_ENABLED', str(self.cache.enabled)).lower() == 'true'

        # Security Configuration
        self.security.secret_key = os.getenv('SECRET_KEY', self.security.secret_key)
        self.security.jwt_secret = os.getenv('JWT_SECRET', self.security.jwt_secret)

        # Performance Configuration
        self.performance.workers = int(os.getenv('WORKERS', self.performance.workers))
        self.performance.timeout = int(os.getenv('TIMEOUT', self.performance.timeout))

        # Logging Configuration
        self.logging_config.level = os.getenv('LOG_LEVEL', self.logging_config.level)
        self.logging_config.file_path = os.getenv('LOG_FILE', self.logging_config.file_path)

        # CORS origins from environment
        cors_origins = os.getenv('CORS_ORIGINS')
        if cors_origins:
            self.security.cors_origins = [origin.strip() for origin in cors_origins.split(',')]

    def _apply_config_data(self, config_data: Dict[str, Any]):
        """Apply configuration data from dictionary"""
        # API Configuration
        if 'api' in config_data:
            api_config = config_data['api']
            for key, value in api_config.items():
                if hasattr(self.api, key):
                    setattr(self.api, key, value)

        # Database Configuration
        if 'database' in config_data:
            db_config = config_data['database']
            for key, value in db_config.items():
                if hasattr(self.database, key):
                    setattr(self.database, key, value)

        # Cache Configuration
        if 'cache' in config_data:
            cache_config = config_data['cache']
            for key, value in cache_config.items():
                if hasattr(self.cache, key):
                    setattr(self.cache, key, value)

        # Security Configuration
        if 'security' in config_data:
            security_config = config_data['security']
            for key, value in security_config.items():
                if hasattr(self.security, key):
                    setattr(self.security, key, value)

        # Performance Configuration
        if 'performance' in config_data:
            perf_config = config_data['performance']
            for key, value in perf_config.items():
                if hasattr(self.performance, key):
                    setattr(self.performance, key, value)

        # Logging Configuration
        if 'logging' in config_data:
            log_config = config_data['logging']
            for key, value in log_config.items():
                if hasattr(self.logging_config, key):
                    setattr(self.logging_config, key, value)

    def _validate_configuration(self):
        """Validate configuration values"""
        issues = []

        # Validate API keys for production
        if self.environment == "production":
            if not self.api.newsapi_key or self.api.newsapi_key == "your_news_api_key_here":
                issues.append("NewsAPI key is not configured for production")

            if self.security.secret_key == "dev-key-change-in-production":
                issues.append("Secret key must be changed for production")

            if self.security.jwt_secret == "jwt-secret-change-in-production":
                issues.append("JWT secret must be changed for production")

        # Validate database URL
        if not self.database.url:
            issues.append("Database URL is required")

        # Validate performance settings
        if self.performance.workers < 1:
            issues.append("Number of workers must be at least 1")

        if self.performance.timeout < 10:
            issues.append("Timeout should be at least 10 seconds")

        # Log validation issues
        if issues:
            for issue in issues:
                self.logger.warning(f"Configuration issue: {issue}")

            if self.environment == "production":
                raise ValueError(f"Critical configuration issues for production: {issues}")

    def _setup_logging(self):
        """Setup logging based on configuration"""
        # Create logs directory
        log_dir = os.path.dirname(self.logging_config.file_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        # Configure root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(getattr(logging, self.logging_config.level.upper()))

        # Clear existing handlers
        root_logger.handlers.clear()

        # Create formatter
        formatter = logging.Formatter(self.logging_config.format)

        # File handler with rotation
        if self.logging_config.file_path:
            from logging.handlers import RotatingFileHandler
            file_handler = RotatingFileHandler(
                self.logging_config.file_path,
                maxBytes=self.logging_config.max_file_size,
                backupCount=self.logging_config.backup_count
            )
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)

        # Console handler
        if self.logging_config.console_output:
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)
            root_logger.addHandler(console_handler)

    def get_flask_config(self) -> Dict[str, Any]:
        """Get Flask-specific configuration"""
        return {
            'SECRET_KEY': self.security.secret_key,
            'SQLALCHEMY_DATABASE_URI': self.database.url,
            'SQLALCHEMY_TRACK_MODIFICATIONS': False,
            'SQLALCHEMY_ENGINE_OPTIONS': {
                'pool_size': self.database.pool_size,
                'max_overflow': self.database.max_overflow,
                'pool_timeout': self.database.pool_timeout,
                'pool_recycle': self.database.pool_recycle,
                'echo': self.database.echo
            },
            'REDIS_URL': self.cache.redis_url,
            'CACHE_ENABLED': self.cache.enabled,
            'CACHE_DEFAULT_TIMEOUT': self.cache.default_ttl,
            'CORS_ORIGINS': self.security.cors_origins,
            'RATE_LIMIT_PER_MINUTE': self.security.rate_limit_per_minute,
            'JWT_SECRET_KEY': self.security.jwt_secret,
            'JWT_ACCESS_TOKEN_EXPIRES': self.security.jwt_expiration
        }

    def get_gunicorn_config(self) -> Dict[str, Any]:
        """Get Gunicorn-specific configuration"""
        return {
            'bind': '0.0.0.0:5000',
            'workers': self.performance.workers,
            'worker_class': 'sync',
            'timeout': self.performance.timeout,
            'keepalive': self.performance.keepalive,
            'max_requests': self.performance.max_requests,
            'max_requests_jitter': self.performance.max_requests_jitter,
            'preload_app': True,
            'accesslog': '-' if self.logging_config.console_output else None,
            'errorlog': '-' if self.logging_config.console_output else None,
            'loglevel': self.logging_config.level.lower()
        }

    def export_config(self, file_path: str, format: str = 'yaml'):
        """Export current configuration to file"""
        config_dict = {
            'environment': self.environment,
            'api': {
                'newsapi_key': '***' if self.api.newsapi_key else '',
                'guardian_key': self.api.guardian_key,
                'nytimes_key': '***' if self.api.nytimes_key else '',
                'rate_limits': self.api.rate_limits,
                'timeouts': self.api.timeouts
            },
            'database': {
                'url': self.database.url,
                'pool_size': self.database.pool_size,
                'max_overflow': self.database.max_overflow,
                'pool_timeout': self.database.pool_timeout,
                'pool_recycle': self.database.pool_recycle,
                'echo': self.database.echo
            },
            'cache': {
                'redis_url': self.cache.redis_url,
                'default_ttl': self.cache.default_ttl,
                'max_memory': self.cache.max_memory,
                'eviction_policy': self.cache.eviction_policy,
                'enabled': self.cache.enabled
            },
            'security': {
                'secret_key': '***',
                'jwt_secret': '***',
                'jwt_expiration': self.security.jwt_expiration,
                'rate_limit_per_minute': self.security.rate_limit_per_minute,
                'cors_origins': self.security.cors_origins,
                'allowed_hosts': self.security.allowed_hosts
            },
            'performance': {
                'workers': self.performance.workers,
                'max_requests': self.performance.max_requests,
                'max_requests_jitter': self.performance.max_requests_jitter,
                'timeout': self.performance.timeout,
                'keepalive': self.performance.keepalive,
                'monitoring_enabled': self.performance.monitoring_enabled,
                'metrics_retention_days': self.performance.metrics_retention_days
            },
            'logging': {
                'level': self.logging_config.level,
                'format': self.logging_config.format,
                'file_path': self.logging_config.file_path,
                'max_file_size': self.logging_config.max_file_size,
                'backup_count': self.logging_config.backup_count,
                'console_output': self.logging_config.console_output
            },
            'exported_at': datetime.now().isoformat()
        }

        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        if format.lower() == 'yaml':
            with open(file_path, 'w') as f:
                yaml.dump(config_dict, f, default_flow_style=False, indent=2)
        elif format.lower() == 'json':
            with open(file_path, 'w') as f:
                json.dump(config_dict, f, indent=2)
        else:
            raise ValueError(f"Unsupported export format: {format}")

        self.logger.info(f"Configuration exported to: {file_path}")

    def get_health_status(self) -> Dict[str, Any]:
        """Get configuration health status"""
        status = {
            'environment': self.environment,
            'api_keys_configured': {
                'newsapi': bool(self.api.newsapi_key and self.api.newsapi_key != "your_news_api_key_here"),
                'guardian': bool(self.api.guardian_key),
                'nytimes': bool(self.api.nytimes_key and self.api.nytimes_key != "your_nytimes_api_key_here")
            },
            'database_configured': bool(self.database.url),
            'cache_enabled': self.cache.enabled,
            'security_configured': {
                'secret_key_set': self.security.secret_key != "dev-key-change-in-production",
                'jwt_secret_set': self.security.jwt_secret != "jwt-secret-change-in-production"
            },
            'performance': {
                'workers': self.performance.workers,
                'timeout': self.performance.timeout,
                'monitoring_enabled': self.performance.monitoring_enabled
            }
        }

        return status

    def validate_api_keys(self) -> Dict[str, bool]:
        """Validate API keys by attempting test requests"""
        results = {}

        # Test NewsAPI
        if self.api.newsapi_key and self.api.newsapi_key != "your_news_api_key_here":
            try:
                import requests
                response = requests.get(
                    f"https://newsapi.org/v2/top-headlines?country=us&apiKey={self.api.newsapi_key}",
                    timeout=10
                )
                results['newsapi'] = response.status_code == 200
            except Exception:
                results['newsapi'] = False
        else:
            results['newsapi'] = False

        # Test Guardian API
        try:
            import requests
            response = requests.get(
                f"https://content.guardianapis.com/search?api-key={self.api.guardian_key}&page-size=1",
                timeout=10
            )
            results['guardian'] = response.status_code == 200
        except Exception:
            results['guardian'] = False

        # Test NYTimes API
        if self.api.nytimes_key and self.api.nytimes_key != "your_nytimes_api_key_here":
            try:
                import requests
                response = requests.get(
                    f"https://api.nytimes.com/svc/search/v2/articlesearch.json?q=test&api-key={self.api.nytimes_key}",
                    timeout=10
                )
                results['nytimes'] = response.status_code == 200
            except Exception:
                results['nytimes'] = False
        else:
            results['nytimes'] = False

        return results


# Global configuration manager
_config_manager = None


def get_config_manager(config_file: Optional[str] = None,
                       environment: Optional[str] = None) -> ConfigurationManager:
    """Get global configuration manager instance"""
    global _config_manager

    if _config_manager is None:
        env = environment or os.getenv('FLASK_ENV', 'development')
        _config_manager = ConfigurationManager(config_file, env)

    return _config_manager


def init_config(app, config_file: Optional[str] = None):
    """Initialize Flask app with configuration"""
    config_manager = get_config_manager(config_file)

    # Apply Flask configuration
    flask_config = config_manager.get_flask_config()
    for key, value in flask_config.items():
        app.config[key] = value

    # Store config manager in app
    app.config_manager = config_manager

    return config_manager