import logging
import logging.handlers
import json
import traceback
import sys
import threading
import uuid
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List
from functools import wraps
from contextlib import contextmanager
import os
from pathlib import Path
from flask import request, g, current_app
import uuid


class StructuredFormatter(logging.Formatter):
    """Custom formatter for structured logging with JSON output"""

    def __init__(self, include_extra: bool = True):
        super().__init__()
        self.include_extra = include_extra

    def format(self, record: logging.LogRecord) -> str:
        """Format log record as structured JSON"""

        # Base log structure
        log_entry = {
            'timestamp': datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno,
            'thread': threading.current_thread().name,
            'process': os.getpid()
        }

        # Add exception information if present
        if record.exc_info:
            log_entry['exception'] = {
                'type': record.exc_info[0].__name__ if record.exc_info[0] else None,
                'message': str(record.exc_info[1]) if record.exc_info[1] else None,
                'traceback': self.formatException(record.exc_info)
            }

        # Add extra fields if enabled
        if self.include_extra:
            extra_fields = {}
            for key, value in record.__dict__.items():
                if key not in {'name', 'msg', 'args', 'levelname', 'levelno', 'pathname',
                               'filename', 'module', 'lineno', 'funcName', 'created', 'msecs',
                               'relativeCreated', 'thread', 'threadName', 'processName', 'process',
                               'exc_info', 'exc_text', 'stack_info', 'message'}:
                    try:
                        # Ensure the value is JSON serializable
                        json.dumps(value)
                        extra_fields[key] = value
                    except (TypeError, ValueError):
                        extra_fields[key] = str(value)

            if extra_fields:
                log_entry['extra'] = extra_fields

        # Add request context if available (Flask)
        try:
            from flask import g, request, has_request_context
            if has_request_context() and hasattr(g, 'request_id'):
                log_entry['request_id'] = g.request_id

            if has_request_context() and request and hasattr(request, 'remote_addr'):
                log_entry['request'] = {
                    'method': request.method,
                    'url': request.url,
                    'remote_addr': request.remote_addr,
                    'user_agent': request.headers.get('User-Agent', '')
                }
        except (ImportError, RuntimeError):
            # Flask not available or outside application context
            pass

        return json.dumps(log_entry, ensure_ascii=False)


class PerformanceLogger:
    """Logger for performance metrics and timing"""

    def __init__(self, name: str = 'performance'):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.INFO)

    def log_timing(self, operation: str, duration: float,
                   metadata: Optional[Dict[str, Any]] = None):
        """Log timing information for operations"""
        self.logger.info(
            f"Performance: {operation}",
            extra={
                'operation': operation,
                'duration_ms': round(duration * 1000, 2),
                'duration_seconds': round(duration, 4),
                'metadata': metadata or {}
            }
        )

    def log_resource_usage(self, operation: str, cpu_percent: float,
                           memory_mb: float, metadata: Optional[Dict[str, Any]] = None):
        """Log resource usage for operations"""
        self.logger.info(
            f"Resource Usage: {operation}",
            extra={
                'operation': operation,
                'cpu_percent': cpu_percent,
                'memory_mb': memory_mb,
                'metadata': metadata or {}
            }
        )


class SecurityLogger:
    """Logger for security events and audit trail"""

    def __init__(self, name: str = 'security'):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.INFO)

    def log_authentication(self, user_id: str, success: bool, ip_address: str,
                           metadata: Optional[Dict[str, Any]] = None):
        """Log authentication attempts"""
        level = logging.INFO if success else logging.WARNING
        message = f"Authentication {'successful' if success else 'failed'} for user {user_id}"

        self.logger.log(
            level, message,
            extra={
                'event_type': 'authentication',
                'user_id': user_id,
                'success': success,
                'ip_address': ip_address,
                'metadata': metadata or {}
            }
        )

    def log_rate_limit_exceeded(self, ip_address: str, endpoint: str,
                                metadata: Optional[Dict[str, Any]] = None):
        """Log rate limit violations"""
        self.logger.warning(
            f"Rate limit exceeded for {ip_address} on {endpoint}",
            extra={
                'event_type': 'rate_limit_exceeded',
                'ip_address': ip_address,
                'endpoint': endpoint,
                'metadata': metadata or {}
            }
        )

    def log_suspicious_activity(self, activity_type: str, details: str,
                                ip_address: str, metadata: Optional[Dict[str, Any]] = None):
        """Log suspicious activities"""
        self.logger.warning(
            f"Suspicious activity: {activity_type} - {details}",
            extra={
                'event_type': 'suspicious_activity',
                'activity_type': activity_type,
                'details': details,
                'ip_address': ip_address,
                'metadata': metadata or {}
            }
        )


class ErrorHandler:
    """Centralized error handling and logging"""

    def __init__(self, app=None):
        self.app = app
        self.logger = logging.getLogger('error_handler')
        self.error_counts = {}
        self.error_lock = threading.Lock()

        if app:
            self.init_app(app)

    def init_app(self, app):
        """Initialize error handling for Flask app"""
        app.config.setdefault('ERROR_EMAIL_ENABLED', False)
        app.config.setdefault('ERROR_EMAIL_RECIPIENTS', [])
        app.config.setdefault('ERROR_WEBHOOK_URL', None)

        # Register error handlers
        self._register_error_handlers(app)

        # Set up email notifications if configured
        if app.config.get('ERROR_EMAIL_ENABLED'):
            self._setup_email_handler(app)

    def _register_error_handlers(self, app):
        """Register Flask error handlers"""

        @app.errorhandler(400)
        def handle_bad_request(error):
            return self._handle_error(error, 'Bad Request')

        @app.errorhandler(401)
        def handle_unauthorized(error):
            return self._handle_error(error, 'Unauthorized')

        @app.errorhandler(403)
        def handle_forbidden(error):
            return self._handle_error(error, 'Forbidden')

        @app.errorhandler(404)
        def handle_not_found(error):
            return self._handle_error(error, 'Not Found')

        @app.errorhandler(405)
        def handle_method_not_allowed(error):
            return self._handle_error(error, 'Method Not Allowed')

        @app.errorhandler(429)
        def handle_rate_limit(error):
            return self._handle_error(error, 'Rate Limit Exceeded')

        @app.errorhandler(500)
        def handle_internal_error(error):
            return self._handle_error(error, 'Internal Server Error')

        @app.errorhandler(Exception)
        def handle_unexpected_error(error):
            return self._handle_error(error, 'Unexpected Error')

    def _handle_error(self, error, error_type: str):
        """Handle and log errors with appropriate response"""
        from flask import jsonify

        error_id = str(uuid.uuid4())
        status_code = getattr(error, 'code', 500)

        # Track error frequency
        with self.error_lock:
            error_key = f"{error_type}_{status_code}"
            self.error_counts[error_key] = self.error_counts.get(error_key, 0) + 1

        # Prepare error details
        error_details = {
            'error_id': error_id,
            'type': error_type,
            'status_code': status_code,
            'message': str(error),
            'timestamp': datetime.now(timezone.utc).isoformat()
        }

        # Add request context
        if request:
            error_details['request'] = {
                'method': request.method,
                'url': request.url,
                'remote_addr': request.remote_addr,
                'user_agent': request.headers.get('User-Agent', ''),
                'request_id': getattr(g, 'request_id', None)
            }

        # Log the error
        if status_code >= 500:
            self.logger.error(
                f"Error {error_id}: {error_type}",
                extra=error_details,
                exc_info=True
            )

            # Send notifications for critical errors
            self._send_error_notification(error_details)
        else:
            self.logger.warning(
                f"Client Error {error_id}: {error_type}",
                extra=error_details
            )

        # Return appropriate response
        if status_code >= 500:
            response_data = {
                'error': 'Internal server error occurred',
                'error_id': error_id,
                'timestamp': error_details['timestamp']
            }
        else:
            response_data = {
                'error': str(error),
                'error_id': error_id,
                'timestamp': error_details['timestamp']
            }

        return jsonify(response_data), status_code

    def _send_error_notification(self, error_details: Dict[str, Any]):
        """Send error notifications via email or webhook"""
        # This would be implemented to send notifications
        # For now, just log that a notification should be sent
        self.logger.info(
            f"Critical error notification should be sent",
            extra={'error_details': error_details}
        )

    def _setup_email_handler(self, app):
        """Setup email handler for critical errors"""
        if not app.config.get('ERROR_EMAIL_RECIPIENTS'):
            return

        mail_handler = logging.handlers.SMTPHandler(
            mailhost=app.config.get('MAIL_SERVER', 'localhost'),
            fromaddr=app.config.get('MAIL_FROM', 'error@localhost'),
            toaddrs=app.config['ERROR_EMAIL_RECIPIENTS'],
            subject='Critical Error in News Bias Analysis System'
        )
        mail_handler.setLevel(logging.ERROR)
        mail_handler.setFormatter(StructuredFormatter())

        self.logger.addHandler(mail_handler)


class LoggingMiddleware:
    """Middleware for request/response logging"""

    def __init__(self, app=None):
        self.app = app
        self.logger = logging.getLogger('middleware')

        if app:
            self.init_app(app)

    def init_app(self, app):
        """Initialize logging middleware"""
        app.before_request(self._before_request)
        app.after_request(self._after_request)
        app.teardown_request(self._teardown_request)

    def _before_request(self):
        """Log request start and set up request context"""
        try:
            from flask import g, request
            g.request_start_time = datetime.now(timezone.utc)
            g.request_id = str(uuid.uuid4())

            # Log request start
            self.logger.info(
                f"Request started: {request.method} {request.path}",
                extra={
                    'event_type': 'request_start',
                    'method': request.method,
                    'path': request.path,
                    'query_string': request.query_string.decode(),
                    'remote_addr': request.remote_addr,
                    'user_agent': request.headers.get('User-Agent', ''),
                    'content_length': request.content_length,
                    'request_id': g.request_id
                }
            )
        except (ImportError, RuntimeError):
            # Flask not available or outside application context
            pass

    def _after_request(self, response):
        """Log request completion"""
        try:
            from flask import g, request
            duration = (datetime.now(timezone.utc) - g.request_start_time).total_seconds()

            self.logger.info(
                f"Request completed: {request.method} {request.path} - {response.status_code}",
                extra={
                    'event_type': 'request_completed',
                    'method': request.method,
                    'path': request.path,
                    'status_code': response.status_code,
                    'duration_seconds': round(duration, 4),
                    'response_size': response.content_length,
                    'request_id': g.request_id
                }
            )
        except (ImportError, RuntimeError, AttributeError):
            # Flask not available or outside application context
            pass

        return response

    def _teardown_request(self, exception):
        """Log request teardown and any exceptions"""
        if exception:
            try:
                from flask import g, request
                self.logger.error(
                    f"Request exception: {request.method} {request.path}",
                    extra={
                        'event_type': 'request_exception',
                        'method': request.method,
                        'path': request.path,
                        'exception': str(exception),
                        'request_id': getattr(g, 'request_id', 'unknown')
                    },
                    exc_info=True
                )
            except (ImportError, RuntimeError):
                # Flask not available or outside application context
                self.logger.error(f"Request exception: {str(exception)}", exc_info=True)


def setup_logging(app, config_manager):
    """Setup comprehensive logging system"""

    # Create logs directory
    log_dir = Path(config_manager.logging_config.file_path).parent
    log_dir.mkdir(exist_ok=True)

    # Setup root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, config_manager.logging_config.level.upper()))

    # Clear existing handlers
    root_logger.handlers.clear()

    # Create formatters
    structured_formatter = StructuredFormatter()
    simple_formatter = logging.Formatter(config_manager.logging_config.format)

    # File handler for all logs (structured JSON)
    file_handler = logging.handlers.RotatingFileHandler(
        config_manager.logging_config.file_path,
        maxBytes=config_manager.logging_config.max_file_size,
        backupCount=config_manager.logging_config.backup_count
    )
    file_handler.setFormatter(structured_formatter)
    root_logger.addHandler(file_handler)

    # Console handler for development (simple format)
    if config_manager.logging_config.console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(simple_formatter)
        root_logger.addHandler(console_handler)

    # Separate file handlers for different log types

    # Error log (errors and above)
    error_handler = logging.handlers.RotatingFileHandler(
        str(log_dir / 'errors.log'),
        maxBytes=config_manager.logging_config.max_file_size,
        backupCount=config_manager.logging_config.backup_count
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(structured_formatter)
    root_logger.addHandler(error_handler)

    # Performance log
    perf_logger = logging.getLogger('performance')
    perf_handler = logging.handlers.RotatingFileHandler(
        str(log_dir / 'performance.log'),
        maxBytes=config_manager.logging_config.max_file_size,
        backupCount=config_manager.logging_config.backup_count
    )
    perf_handler.setFormatter(structured_formatter)
    perf_logger.addHandler(perf_handler)
    perf_logger.propagate = False

    # Security log
    security_logger = logging.getLogger('security')
    security_handler = logging.handlers.RotatingFileHandler(
        str(log_dir / 'security.log'),
        maxBytes=config_manager.logging_config.max_file_size,
        backupCount=config_manager.logging_config.backup_count
    )
    security_handler.setFormatter(structured_formatter)
    security_logger.addHandler(security_handler)
    security_logger.propagate = False

    # API access log
    api_logger = logging.getLogger('api_access')
    api_handler = logging.handlers.RotatingFileHandler(
        str(log_dir / 'api_access.log'),
        maxBytes=config_manager.logging_config.max_file_size,
        backupCount=config_manager.logging_config.backup_count
    )
    api_handler.setFormatter(structured_formatter)
    api_logger.addHandler(api_handler)
    api_logger.propagate = False

    # Initialize middleware and error handlers
    LoggingMiddleware(app)
    ErrorHandler(app)

    # Set third-party library log levels
    logging.getLogger('requests').setLevel(logging.WARNING)
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('werkzeug').setLevel(logging.WARNING)

    app.logger.info("Logging system initialized successfully")


def get_performance_logger() -> PerformanceLogger:
    """Get performance logger instance"""
    return PerformanceLogger()


def get_security_logger() -> SecurityLogger:
    """Get security logger instance"""
    return SecurityLogger()


@contextmanager
def log_performance(operation: str, logger: Optional[PerformanceLogger] = None,
                    metadata: Optional[Dict[str, Any]] = None):
    """Context manager for logging operation performance"""
    if logger is None:
        logger = get_performance_logger()

    start_time = datetime.now(timezone.utc)
    try:
        yield logger
    finally:
        duration = (datetime.now(timezone.utc) - start_time).total_seconds()
        logger.log_timing(operation, duration, metadata)


def log_function_performance(operation_name: Optional[str] = None):
    """Decorator for logging function performance"""

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            op_name = operation_name or f"{func.__module__}.{func.__name__}"

            with log_performance(op_name):
                return func(*args, **kwargs)

        return wrapper

    return decorator


def log_api_access(endpoint: str, method: str, status_code: int,
                   duration: float, user_id: Optional[str] = None):
    """Log API access for monitoring and analytics"""
    api_logger = logging.getLogger('api_access')

    api_logger.info(
        f"API Access: {method} {endpoint} - {status_code}",
        extra={
            'event_type': 'api_access',
            'endpoint': endpoint,
            'method': method,
            'status_code': status_code,
            'duration_ms': round(duration * 1000, 2),
            'user_id': user_id,
            'ip_address': request.remote_addr if request else None,
            'user_agent': request.headers.get('User-Agent', '') if request else None
        }
    )


class LogAnalyzer:
    """Analyze logs for patterns and insights"""

    def __init__(self, log_file_path: str):
        self.log_file_path = log_file_path

    def analyze_errors(self, hours: int = 24) -> Dict[str, Any]:
        """Analyze error patterns in the last N hours"""
        # Implementation would parse log files and analyze error patterns
        # This is a simplified version

        return {
            'total_errors': 0,
            'error_types': {},
            'top_error_endpoints': [],
            'error_rate_trend': []
        }

    def analyze_performance(self, hours: int = 24) -> Dict[str, Any]:
        """Analyze performance metrics from logs"""
        return {
            'avg_response_time': 0,
            'slowest_endpoints': [],
            'performance_trend': []
        }

    def analyze_security_events(self, hours: int = 24) -> Dict[str, Any]:
        """Analyze security events from logs"""
        return {
            'total_security_events': 0,
            'authentication_failures': 0,
            'rate_limit_violations': 0,
            'suspicious_activities': []
        }