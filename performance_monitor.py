import time
import logging
import psutil
import threading
from functools import wraps
from collections import defaultdict, deque
from typing import Dict, List, Optional, Callable
import json
from datetime import datetime, timedelta


class PerformanceMonitor:
    def __init__(self):
        self.metrics = defaultdict(list)
        self.function_timings = defaultdict(deque)
        self.system_metrics = deque(maxlen=100)  # Last 100 measurements
        self.api_call_counts = defaultdict(int)
        self.error_counts = defaultdict(int)
        self.cache_stats = {'hits': 0, 'misses': 0}

        # Performance thresholds
        self.thresholds = {
            'response_time': 5.0,  # seconds
            'memory_usage': 85,  # percentage
            'cpu_usage': 80,  # percentage
            'api_calls_per_minute': 100
        }

        # Start system monitoring thread
        self._start_monitoring()

    def _start_monitoring(self):
        """Start background system monitoring"""

        def monitor_system():
            while True:
                try:
                    cpu_percent = psutil.cpu_percent(interval=1)
                    memory = psutil.virtual_memory()

                    self.system_metrics.append({
                        'timestamp': datetime.now(),
                        'cpu_percent': cpu_percent,
                        'memory_percent': memory.percent,
                        'memory_available': memory.available,
                        'memory_used': memory.used
                    })

                    # Check for performance issues
                    self._check_performance_alerts(cpu_percent, memory.percent)

                    time.sleep(10)  # Monitor every 10 seconds
                except Exception as e:
                    logging.error(f"System monitoring error: {e}")
                    time.sleep(30)

        monitor_thread = threading.Thread(target=monitor_system, daemon=True)
        monitor_thread.start()

    def _check_performance_alerts(self, cpu_percent: float, memory_percent: float):
        """Check for performance alerts and log warnings"""
        if cpu_percent > self.thresholds['cpu_usage']:
            logging.warning(f"High CPU usage: {cpu_percent:.1f}%")

        if memory_percent > self.thresholds['memory_usage']:
            logging.warning(f"High memory usage: {memory_percent:.1f}%")

    def timing_decorator(self, func_name: Optional[str] = None):
        """Decorator to measure function execution time"""

        def decorator(func: Callable):
            @wraps(func)
            def wrapper(*args, **kwargs):
                name = func_name or f"{func.__module__}.{func.__name__}"
                start_time = time.time()

                try:
                    result = func(*args, **kwargs)
                    execution_time = time.time() - start_time

                    # Store timing data
                    self.function_timings[name].append({
                        'timestamp': datetime.now(),
                        'duration': execution_time,
                        'success': True
                    })

                    # Keep only last 50 measurements per function
                    if len(self.function_timings[name]) > 50:
                        self.function_timings[name].popleft()

                    # Log slow functions
                    if execution_time > self.thresholds['response_time']:
                        logging.warning(f"Slow function {name}: {execution_time:.2f}s")

                    return result

                except Exception as e:
                    execution_time = time.time() - start_time
                    self.function_timings[name].append({
                        'timestamp': datetime.now(),
                        'duration': execution_time,
                        'success': False,
                        'error': str(e)
                    })

                    self.error_counts[name] += 1
                    logging.error(f"Function {name} failed after {execution_time:.2f}s: {e}")
                    raise

            return wrapper

        return decorator

    def track_api_call(self, api_name: str, endpoint: str = ""):
        """Track API call for rate limiting and monitoring"""
        key = f"{api_name}_{endpoint}" if endpoint else api_name
        self.api_call_counts[key] += 1

        # Check rate limits
        current_time = datetime.now()
        minute_ago = current_time - timedelta(minutes=1)

        # Count recent calls (simplified - in production use sliding window)
        recent_calls = sum(1 for call_time in self.metrics[f"{key}_timestamps"]
                           if call_time > minute_ago)

        if recent_calls > self.thresholds['api_calls_per_minute']:
            logging.warning(f"High API call rate for {api_name}: {recent_calls}/min")

        # Store timestamp
        self.metrics[f"{key}_timestamps"].append(current_time)

        # Keep only last hour of timestamps
        hour_ago = current_time - timedelta(hours=1)
        self.metrics[f"{key}_timestamps"] = [
            ts for ts in self.metrics[f"{key}_timestamps"] if ts > hour_ago
        ]

    def track_cache_hit(self):
        """Track cache hit"""
        self.cache_stats['hits'] += 1

    def track_cache_miss(self):
        """Track cache miss"""
        self.cache_stats['misses'] += 1

    def get_performance_report(self) -> Dict:
        """Generate comprehensive performance report"""
        current_time = datetime.now()

        # Function performance analysis
        function_stats = {}
        for func_name, timings in self.function_timings.items():
            if timings:
                durations = [t['duration'] for t in timings]
                success_count = sum(1 for t in timings if t['success'])

                function_stats[func_name] = {
                    'call_count': len(timings),
                    'success_rate': success_count / len(timings),
                    'avg_duration': sum(durations) / len(durations),
                    'min_duration': min(durations),
                    'max_duration': max(durations),
                    'error_count': self.error_counts.get(func_name, 0)
                }

        # System performance
        if self.system_metrics:
            recent_metrics = list(self.system_metrics)[-10:]  # Last 10 measurements
            avg_cpu = sum(m['cpu_percent'] for m in recent_metrics) / len(recent_metrics)
            avg_memory = sum(m['memory_percent'] for m in recent_metrics) / len(recent_metrics)
        else:
            avg_cpu = avg_memory = 0

        # Cache performance
        total_cache_requests = self.cache_stats['hits'] + self.cache_stats['misses']
        cache_hit_rate = (self.cache_stats['hits'] / total_cache_requests
                          if total_cache_requests > 0 else 0)

        # API usage summary
        api_summary = {}
        for api_key, count in self.api_call_counts.items():
            api_name = api_key.split('_')[0]
            if api_name not in api_summary:
                api_summary[api_name] = {'total_calls': 0, 'endpoints': {}}
            api_summary[api_name]['total_calls'] += count

            if '_' in api_key:
                endpoint = api_key.split('_', 1)[1]
                api_summary[api_name]['endpoints'][endpoint] = count

        return {
            'timestamp': current_time.isoformat(),
            'system_performance': {
                'avg_cpu_percent': round(avg_cpu, 2),
                'avg_memory_percent': round(avg_memory, 2),
                'performance_alerts': self._get_current_alerts()
            },
            'function_performance': function_stats,
            'cache_performance': {
                'hit_rate': round(cache_hit_rate, 3),
                'total_requests': total_cache_requests,
                'hits': self.cache_stats['hits'],
                'misses': self.cache_stats['misses']
            },
            'api_usage': api_summary,
            'total_errors': sum(self.error_counts.values())
        }

    def _get_current_alerts(self) -> List[str]:
        """Get current performance alerts"""
        alerts = []

        if self.system_metrics:
            latest = self.system_metrics[-1]

            if latest['cpu_percent'] > self.thresholds['cpu_usage']:
                alerts.append(f"High CPU usage: {latest['cpu_percent']:.1f}%")

            if latest['memory_percent'] > self.thresholds['memory_usage']:
                alerts.append(f"High memory usage: {latest['memory_percent']:.1f}%")

        # Check for functions with high error rates
        for func_name, timings in self.function_timings.items():
            if len(timings) >= 5:  # Only check functions called at least 5 times
                recent_timings = list(timings)[-10:]  # Last 10 calls
                error_rate = sum(1 for t in recent_timings if not t['success']) / len(recent_timings)

                if error_rate > 0.2:  # More than 20% error rate
                    alerts.append(f"High error rate in {func_name}: {error_rate:.1%}")

        return alerts

    def optimize_suggestions(self) -> List[str]:
        """Generate optimization suggestions based on performance data"""
        suggestions = []

        # Cache optimization
        cache_hit_rate = (self.cache_stats['hits'] /
                          (self.cache_stats['hits'] + self.cache_stats['misses'])
                          if (self.cache_stats['hits'] + self.cache_stats['misses']) > 0 else 0)

        if cache_hit_rate < 0.5:
            suggestions.append("Low cache hit rate - consider increasing cache TTL or improving cache keys")

        # Function performance optimization
        for func_name, timings in self.function_timings.items():
            if timings:
                avg_duration = sum(t['duration'] for t in timings) / len(timings)

                if avg_duration > 2.0:
                    suggestions.append(
                        f"Function {func_name} is slow (avg: {avg_duration:.2f}s) - consider optimization")

        # API usage optimization
        for api_name, count in self.api_call_counts.items():
            if count > 500:  # Arbitrary threshold
                suggestions.append(f"High API usage for {api_name} - consider implementing more aggressive caching")

        # Memory optimization
        if self.system_metrics:
            recent_memory = [m['memory_percent'] for m in list(self.system_metrics)[-5:]]
            avg_memory = sum(recent_memory) / len(recent_memory)

            if avg_memory > 70:
                suggestions.append(
                    "High memory usage - consider implementing memory cleanup or reducing data retention")

        return suggestions

    def export_metrics(self, filepath: str):
        """Export performance metrics to JSON file"""
        report = self.get_performance_report()

        # Add historical data
        report['historical_data'] = {
            'system_metrics': [
                {
                    'timestamp': m['timestamp'].isoformat(),
                    'cpu_percent': m['cpu_percent'],
                    'memory_percent': m['memory_percent']
                }
                for m in list(self.system_metrics)
            ],
            'function_timings': {
                func_name: [
                    {
                        'timestamp': t['timestamp'].isoformat(),
                        'duration': t['duration'],
                        'success': t['success']
                    }
                    for t in list(timings)
                ]
                for func_name, timings in self.function_timings.items()
            }
        }

        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        logging.info(f"Performance metrics exported to {filepath}")


# Global performance monitor instance
performance_monitor = PerformanceMonitor()


# Convenience decorators
def monitor_performance(func_name: Optional[str] = None):
    """Decorator to monitor function performance"""
    return performance_monitor.timing_decorator(func_name)


def track_api_call(api_name: str, endpoint: str = ""):
    """Function to track API calls"""
    performance_monitor.track_api_call(api_name, endpoint)


def track_cache_hit():
    """Function to track cache hits"""
    performance_monitor.track_cache_hit()


def track_cache_miss():
    """Function to track cache misses"""
    performance_monitor.track_cache_miss()


# Enhanced Flask app integration
class FlaskPerformanceIntegration:
    """Integration class for Flask applications"""

    def __init__(self, app=None):
        self.app = app
        if app:
            self.init_app(app)

    def init_app(self, app):
        """Initialize performance monitoring for Flask app"""

        @app.before_request
        def before_request():
            """Track request start time"""
            from flask import g
            g.start_time = time.time()

        @app.after_request
        def after_request(response):
            """Track request completion and performance"""
            from flask import g, request

            if hasattr(g, 'start_time'):
                duration = time.time() - g.start_time

                # Track endpoint performance
                endpoint = request.endpoint or 'unknown'
                performance_monitor.function_timings[f"endpoint_{endpoint}"].append({
                    'timestamp': datetime.now(),
                    'duration': duration,
                    'success': response.status_code < 400,
                    'status_code': response.status_code
                })

                # Log slow requests
                if duration > 3.0:
                    logging.warning(f"Slow request to {endpoint}: {duration:.2f}s")

            return response

        @app.route('/performance')
        def performance_dashboard():
            """Simple performance dashboard endpoint"""
            report = performance_monitor.get_performance_report()
            suggestions = performance_monitor.optimize_suggestions()

            return {
                'performance_report': report,
                'optimization_suggestions': suggestions,
                'status': 'healthy' if not report['system_performance']['performance_alerts'] else 'warning'
            }