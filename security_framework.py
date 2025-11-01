import json

import jwt
import hashlib
import secrets
import time
from datetime import datetime, timedelta, timezone
from functools import wraps
from typing import Dict, Any, Optional, List, Callable
from flask import request, jsonify, current_app, g
from werkzeug.security import generate_password_hash, check_password_hash
import redis
import logging
from dataclasses import dataclass
from enum import Enum
import re


class UserRole(Enum):
    """User roles for authorization"""
    ADMIN = "admin"
    RESEARCHER = "researcher"
    USER = "user"
    READONLY = "readonly"


@dataclass
class User:
    """User data structure"""
    id: str
    username: str
    email: str
    role: UserRole
    is_active: bool = True
    created_at: Optional[datetime] = None
    last_login: Optional[datetime] = None
    api_key: Optional[str] = None


class SecurityConfig:
    """Security configuration and constants"""

    # JWT settings
    JWT_ALGORITHM = 'HS256'
    JWT_EXPIRATION_HOURS = 24
    REFRESH_TOKEN_EXPIRATION_DAYS = 30

    # Rate limiting
    DEFAULT_RATE_LIMIT = "100/hour"
    STRICT_RATE_LIMIT = "10/minute"

    # Password requirements
    MIN_PASSWORD_LENGTH = 8
    REQUIRE_UPPERCASE = True
    REQUIRE_LOWERCASE = True
    REQUIRE_NUMBERS = True
    REQUIRE_SPECIAL_CHARS = True

    # API key settings
    API_KEY_LENGTH = 32
    API_KEY_PREFIX = "nba_"  # News Bias Analysis

    # Security headers
    SECURITY_HEADERS = {
        'X-Content-Type-Options': 'nosniff',
        'X-Frame-Options': 'DENY',
        'X-XSS-Protection': '1; mode=block',
        'Strict-Transport-Security': 'max-age=31536000; includeSubDomains',
        'Content-Security-Policy': "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'",
        'Referrer-Policy': 'strict-origin-when-cross-origin'
    }


class TokenManager:
    """JWT token management"""

    def __init__(self, secret_key: str, algorithm: str = SecurityConfig.JWT_ALGORITHM):
        self.secret_key = secret_key
        self.algorithm = algorithm
        self.logger = logging.getLogger(__name__)

    def generate_access_token(self, user: User) -> str:
        """Generate JWT access token"""
        payload = {
            'user_id': user.id,
            'username': user.username,
            'role': user.role.value,
            'iat': datetime.now(timezone.utc),
            'exp': datetime.now(timezone.utc) + timedelta(hours=SecurityConfig.JWT_EXPIRATION_HOURS)
        }

        token = jwt.encode(payload, self.secret_key, algorithm=self.algorithm)

        self.logger.info(f"Access token generated for user {user.username}")
        return token

    def generate_refresh_token(self, user: User) -> str:
        """Generate refresh token"""
        payload = {
            'user_id': user.id,
            'type': 'refresh',
            'iat': datetime.now(timezone.utc),
            'exp': datetime.now(timezone.utc) + timedelta(days=SecurityConfig.REFRESH_TOKEN_EXPIRATION_DAYS)
        }

        token = jwt.encode(payload, self.secret_key, algorithm=self.algorithm)
        return token

    def decode_token(self, token: str) -> Dict[str, Any]:
        """Decode and validate JWT token"""
        try:
            payload = jwt.decode(token, self.secret_key, algorithms=[self.algorithm])
            return payload
        except jwt.ExpiredSignatureError:
            raise SecurityException("Token has expired")
        except jwt.InvalidTokenError:
            raise SecurityException("Invalid token")

    def refresh_access_token(self, refresh_token: str, user_service) -> str:
        """Generate new access token using refresh token"""
        try:
            payload = self.decode_token(refresh_token)

            if payload.get('type') != 'refresh':
                raise SecurityException("Invalid refresh token")

            user = user_service.get_user_by_id(payload['user_id'])
            if not user or not user.is_active:
                raise SecurityException("User not found or inactive")

            return self.generate_access_token(user)

        except Exception as e:
            self.logger.warning(f"Token refresh failed: {e}")
            raise SecurityException("Token refresh failed")


class APIKeyManager:
    """API key management"""

    def __init__(self, redis_client=None):
        self.redis_client = redis_client
        self.logger = logging.getLogger(__name__)

    def generate_api_key(self, user: User) -> str:
        """Generate API key for user"""
        # Generate random key
        random_part = secrets.token_urlsafe(SecurityConfig.API_KEY_LENGTH)
        api_key = f"{SecurityConfig.API_KEY_PREFIX}{random_part}"

        # Store in Redis if available
        if self.redis_client:
            key_data = {
                'user_id': user.id,
                'username': user.username,
                'role': user.role.value,
                'created_at': datetime.now(timezone.utc).isoformat(),
                'is_active': True
            }
            self.redis_client.setex(
                f"api_key:{api_key}",
                timedelta(days=365).total_seconds(),  # 1 year expiration
                json.dumps(key_data)
            )

        self.logger.info(f"API key generated for user {user.username}")
        return api_key

    def validate_api_key(self, api_key: str) -> Optional[Dict[str, Any]]:
        """Validate API key and return user info"""
        if not api_key.startswith(SecurityConfig.API_KEY_PREFIX):
            return None

        if self.redis_client:
            key_data = self.redis_client.get(f"api_key:{api_key}")
            if key_data:
                return json.loads(key_data)

        return None

    def revoke_api_key(self, api_key: str) -> bool:
        """Revoke API key"""
        if self.redis_client:
            result = self.redis_client.delete(f"api_key:{api_key}")
            self.logger.info(f"API key revoked: {api_key[:10]}...")
            return bool(result)
        return False


class RateLimiter:
    """Rate limiting implementation"""

    def __init__(self, redis_client=None):
        self.redis_client = redis_client
        self.logger = logging.getLogger(__name__)

    def is_rate_limited(self, identifier: str, limit: str) -> bool:
        """Check if identifier is rate limited"""
        if not self.redis_client:
            return False  # No rate limiting without Redis

        # Parse limit (e.g., "100/hour", "10/minute")
        try:
            count, period = limit.split('/')
            count = int(count)

            if period == 'minute':
                window = 60
            elif period == 'hour':
                window = 3600
            elif period == 'day':
                window = 86400
            else:
                window = 3600  # Default to hour

        except ValueError:
            self.logger.warning(f"Invalid rate limit format: {limit}")
            return False

        # Sliding window rate limiting
        now = time.time()
        window_start = now - window

        # Clean old entries and count current requests
        pipe = self.redis_client.pipeline()
        pipe.zremrangebyscore(f"rate_limit:{identifier}", 0, window_start)
        pipe.zcard(f"rate_limit:{identifier}")
        pipe.zadd(f"rate_limit:{identifier}", {str(now): now})
        pipe.expire(f"rate_limit:{identifier}", window)

        results = pipe.execute()
        current_count = results[1]

        if current_count >= count:
            self.logger.warning(f"Rate limit exceeded for {identifier}: {current_count}/{count}")
            return True

        return False


class PasswordValidator:
    """Password strength validation"""

    @staticmethod
    def validate_password(password: str) -> tuple[bool, List[str]]:
        """Validate password strength"""
        errors = []

        if len(password) < SecurityConfig.MIN_PASSWORD_LENGTH:
            errors.append(f"Password must be at least {SecurityConfig.MIN_PASSWORD_LENGTH} characters long")

        if SecurityConfig.REQUIRE_UPPERCASE and not re.search(r'[A-Z]', password):
            errors.append("Password must contain at least one uppercase letter")

        if SecurityConfig.REQUIRE_LOWERCASE and not re.search(r'[a-z]', password):
            errors.append("Password must contain at least one lowercase letter")

        if SecurityConfig.REQUIRE_NUMBERS and not re.search(r'\d', password):
            errors.append("Password must contain at least one number")

        if SecurityConfig.REQUIRE_SPECIAL_CHARS and not re.search(r'[!@#$%^&*(),.?":{}|<>]', password):
            errors.append("Password must contain at least one special character")

        # Check for common weak passwords
        weak_patterns = [
            r'password',
            r'123456',
            r'qwerty',
            r'admin',
            r'letmein'
        ]

        for pattern in weak_patterns:
            if re.search(pattern, password.lower()):
                errors.append("Password contains common weak patterns")
                break

        return len(errors) == 0, errors


class SecurityException(Exception):
    """Custom security exception"""
    pass


class SecurityService:
    """Main security service"""

    def __init__(self, app=None):
        self.app = app
        self.token_manager = None
        self.api_key_manager = None
        self.rate_limiter = None
        self.redis_client = None
        self.logger = logging.getLogger(__name__)

        if app:
            self.init_app(app)

    def init_app(self, app):
        """Initialize security service with Flask app"""
        # Initialize Redis connection
        try:
            import redis
            redis_url = app.config.get('REDIS_URL', 'redis://localhost:6379/0')
            self.redis_client = redis.from_url(redis_url, decode_responses=True)
            self.redis_client.ping()  # Test connection
        except Exception as e:
            self.logger.warning(f"Redis connection failed: {e}")
            self.redis_client = None

        # Initialize managers
        secret_key = app.config.get('SECRET_KEY')
        self.token_manager = TokenManager(secret_key)
        self.api_key_manager = APIKeyManager(self.redis_client)
        self.rate_limiter = RateLimiter(self.redis_client)

        # Register security middleware
        app.before_request(self._before_request)
        app.after_request(self._after_request)

        # Store in app context
        app.security_service = self

    def _before_request(self):
        """Security middleware before request"""
        # Add security headers
        g.security_headers = SecurityConfig.SECURITY_HEADERS

        # Get client identifier for rate limiting
        client_ip = request.remote_addr
        user_agent = request.headers.get('User-Agent', '')
        client_id = hashlib.md5(f"{client_ip}{user_agent}".encode()).hexdigest()

        # Apply rate limiting
        endpoint = request.endpoint or 'unknown'
        rate_limit = self._get_rate_limit_for_endpoint(endpoint)

        if self.rate_limiter.is_rate_limited(client_id, rate_limit):
            return jsonify({
                'error': 'Rate limit exceeded',
                'message': 'Too many requests. Please try again later.'
            }), 429

    def _after_request(self, response):
        """Security middleware after request"""
        # Add security headers
        for header, value in g.get('security_headers', {}).items():
            response.headers[header] = value

        return response

    def _get_rate_limit_for_endpoint(self, endpoint: str) -> str:
        """Get rate limit for specific endpoint"""
        # Stricter limits for sensitive endpoints
        strict_endpoints = ['auth.login', 'auth.register', 'api.analyze']

        if endpoint in strict_endpoints:
            return SecurityConfig.STRICT_RATE_LIMIT

        return SecurityConfig.DEFAULT_RATE_LIMIT

    def authenticate_user(self, username: str, password: str) -> Optional[User]:
        """Authenticate user with username/password"""
        # This would typically query a database
        # For demo purposes, we'll use a simple check

        # Log authentication attempt
        from logging_system import get_security_logger
        security_logger = get_security_logger()

        try:
            # In a real implementation, you would:
            # 1. Query user from database
            # 2. Check password hash
            # 3. Verify account is active

            # Demo implementation
            if username == "admin" and password == "admin123":
                user = User(
                    id="1",
                    username=username,
                    email="admin@example.com",
                    role=UserRole.ADMIN,
                    is_active=True,
                    last_login=datetime.now(timezone.utc)
                )

                security_logger.log_authentication(
                    user.id, True, request.remote_addr
                )

                return user

            security_logger.log_authentication(
                username, False, request.remote_addr
            )
            return None

        except Exception as e:
            self.logger.error(f"Authentication error: {e}")
            return None


def require_auth(roles: Optional[List[UserRole]] = None):
    """Decorator to require authentication"""

    def decorator(f: Callable):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            # Check for JWT token
            auth_header = request.headers.get('Authorization')
            api_key = request.headers.get('X-API-Key')

            user_info = None

            # Try JWT authentication
            if auth_header and auth_header.startswith('Bearer '):
                token = auth_header.split(' ')[1]
                try:
                    security_service = current_app.security_service
                    payload = security_service.token_manager.decode_token(token)
                    user_info = {
                        'user_id': payload['user_id'],
                        'username': payload['username'],
                        'role': UserRole(payload['role'])
                    }
                except SecurityException as e:
                    return jsonify({'error': 'Authentication failed', 'message': str(e)}), 401

            # Try API key authentication
            elif api_key:
                security_service = current_app.security_service
                key_data = security_service.api_key_manager.validate_api_key(api_key)
                if key_data and key_data.get('is_active'):
                    user_info = {
                        'user_id': key_data['user_id'],
                        'username': key_data['username'],
                        'role': UserRole(key_data['role'])
                    }
                else:
                    return jsonify({'error': 'Invalid API key'}), 401

            if not user_info:
                return jsonify({'error': 'Authentication required'}), 401

            # Check role authorization
            if roles and user_info['role'] not in roles:
                return jsonify({'error': 'Insufficient permissions'}), 403

            # Store user info in request context
            g.current_user = user_info

            return f(*args, **kwargs)

        return decorated_function

    return decorator


def require_api_key(f: Callable):
    """Decorator to require API key authentication"""

    @wraps(f)
    def decorated_function(*args, **kwargs):
        api_key = request.headers.get('X-API-Key')

        if not api_key:
            return jsonify({'error': 'API key required'}), 401

        security_service = current_app.security_service
        key_data = security_service.api_key_manager.validate_api_key(api_key)

        if not key_data or not key_data.get('is_active'):
            return jsonify({'error': 'Invalid API key'}), 401

        # Store user info in request context
        g.current_user = {
            'user_id': key_data['user_id'],
            'username': key_data['username'],
            'role': UserRole(key_data['role'])
        }

        return f(*args, **kwargs)

    return decorated_function


def admin_required(f: Callable):
    """Decorator to require admin role"""
    return require_auth([UserRole.ADMIN])(f)


def researcher_or_admin_required(f: Callable):
    """Decorator to require researcher or admin role"""
    return require_auth([UserRole.RESEARCHER, UserRole.ADMIN])(f)


class InputSanitizer:
    """Input sanitization and validation"""

    @staticmethod
    def sanitize_string(input_str: str, max_length: int = 1000) -> str:
        """Sanitize string input"""
        if not isinstance(input_str, str):
            return ""

        # Remove null bytes and control characters
        sanitized = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', input_str)

        # Limit length
        sanitized = sanitized[:max_length]

        # Strip whitespace
        sanitized = sanitized.strip()

        return sanitized

    @staticmethod
    def validate_email(email: str) -> bool:
        """Validate email format"""
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        return bool(re.match(pattern, email))

    @staticmethod
    def validate_query(query: str) -> tuple[bool, str]:
        """Validate search query"""
        if not query:
            return False, "Query cannot be empty"

        query = InputSanitizer.sanitize_string(query, 200)

        if len(query) < 3:
            return False, "Query must be at least 3 characters long"

        if len(query) > 200:
            return False, "Query must be less than 200 characters"

        # Check for potential injection patterns
        dangerous_patterns = [
            r'<script',
            r'javascript:',
            r'onload=',
            r'onerror=',
            r'eval\(',
            r'exec\('
        ]

        for pattern in dangerous_patterns:
            if re.search(pattern, query.lower()):
                return False, "Query contains potentially dangerous content"

        return True, query


def create_auth_blueprint():
    """Create authentication blueprint"""
    from flask import Blueprint

    auth_bp = Blueprint('auth', __name__, url_prefix='/auth')

    @auth_bp.route('/login', methods=['POST'])
    def login():
        """User login endpoint"""
        data = request.get_json()

        if not data or not data.get('username') or not data.get('password'):
            return jsonify({'error': 'Username and password required'}), 400

        username = InputSanitizer.sanitize_string(data['username'])
        password = data['password']

        security_service = current_app.security_service
        user = security_service.authenticate_user(username, password)

        if not user:
            return jsonify({'error': 'Invalid credentials'}), 401

        # Generate tokens
        access_token = security_service.token_manager.generate_access_token(user)
        refresh_token = security_service.token_manager.generate_refresh_token(user)

        return jsonify({
            'access_token': access_token,
            'refresh_token': refresh_token,
            'user': {
                'id': user.id,
                'username': user.username,
                'role': user.role.value
            }
        })

    @auth_bp.route('/refresh', methods=['POST'])
    def refresh():
        """Refresh access token"""
        data = request.get_json()

        if not data or not data.get('refresh_token'):
            return jsonify({'error': 'Refresh token required'}), 400

        try:
            security_service = current_app.security_service
            # Note: This would need a user service implementation
            # access_token = security_service.token_manager.refresh_access_token(
            #     data['refresh_token'], user_service
            # )

            return jsonify({'access_token': 'new_token_here'})

        except SecurityException as e:
            return jsonify({'error': str(e)}), 401

    @auth_bp.route('/api-key', methods=['POST'])
    @require_auth()
    def generate_api_key():
        """Generate API key for authenticated user"""
        security_service = current_app.security_service

        # Create user object from current user info
        current_user_info = g.current_user
        user = User(
            id=current_user_info['user_id'],
            username=current_user_info['username'],
            email="",  # Would be fetched from database
            role=current_user_info['role']
        )

        api_key = security_service.api_key_manager.generate_api_key(user)

        return jsonify({'api_key': api_key})

    return auth_bp