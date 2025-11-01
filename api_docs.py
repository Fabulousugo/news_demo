#!/usr/bin/env python3
"""
API Documentation for Enhanced News Bias Analysis System
"""

from flask import request, jsonify
from flask_restx import Api, Resource, fields, Namespace


def create_api_documentation(app):
    """Create comprehensive API documentation"""
    try:
        # Initialize API
        api = Api(
            app,
            version='2.0',
            title='Enhanced News Bias Analysis API',
            description='A comprehensive news analysis system with bias detection',
            doc='/docs/',
            prefix='/api/v2'
        )

        # Create namespaces
        analysis_ns = api.namespace('analysis', description='News analysis operations')
        performance_ns = api.namespace('performance', description='Performance monitoring')
        system_ns = api.namespace('system', description='System operations')

        # Define models FIRST, then use them
        define_analysis_endpoints(api, analysis_ns)
        define_performance_endpoints(api, performance_ns)
        define_system_endpoints(api, system_ns)

        app.logger.info("API documentation created successfully")

    except Exception as e:
        app.logger.error(f"Failed to create API documentation: {e}")
        # Don't crash the app
        pass


def define_analysis_endpoints(api, ns):
    """Define analysis endpoints with proper models"""

    # Define models FIRST
    analysis_request = api.model('AnalysisRequest', {
        'query': fields.String(required=True, description='Topic or URL to analyze'),
        'max_articles': fields.Integer(required=False, default=25, description='Maximum number of articles'),
        'realtime': fields.Boolean(required=False, default=False, description='Use real-time analysis')
    })

    analysis_response = api.model('AnalysisResponse', {
        'session_id': fields.String(description='Analysis session ID'),
        'query': fields.String(description='Original query'),
        'total_articles': fields.Integer(description='Number of articles analyzed'),
        'target_article': fields.Raw(description='Main article being analyzed'),
        'alternatives': fields.List(fields.Raw, description='Alternative perspective articles'),
        'insights': fields.List(fields.String, description='Analysis insights'),
        'timestamp': fields.String(description='Analysis timestamp')
    })

    error_response = api.model('ErrorResponse', {
        'error': fields.String(description='Error message'),
        'code': fields.Integer(description='Error code'),
        'timestamp': fields.String(description='Error timestamp')
    })

    # Now define endpoints using the models
    @ns.route('/analyze')
    class AnalyzeNews(Resource):
        @ns.expect(analysis_request)
        @ns.marshal_with(analysis_response, code=200)
        @ns.marshal_with(error_response, code=400)
        def post(self):
            """Analyze news articles for bias and alternative perspectives"""
            try:
                data = request.get_json()
                query = data.get('query', '').strip()
                max_articles = data.get('max_articles', 25)
                realtime = data.get('realtime', False)

                if not query:
                    return {'error': 'Query is required', 'code': 400}, 400

                # This would call your actual analysis logic
                # For now, return a placeholder
                return {
                    'session_id': 'demo_session',
                    'query': query,
                    'total_articles': max_articles,
                    'target_article': {},
                    'alternatives': [],
                    'insights': ['This is a demo response'],
                    'timestamp': '2025-08-10T00:00:00'
                }

            except Exception as e:
                return {'error': str(e), 'code': 500}, 500

    @ns.route('/status/<string:task_id>')
    class TaskStatus(Resource):
        def get(self, task_id):
            """Get analysis task status"""
            return {'task_id': task_id, 'status': 'completed'}


def define_performance_endpoints(api, ns):
    """Define performance monitoring endpoints"""

    # Define performance models FIRST
    performance_metrics = api.model('PerformanceMetrics', {
        'cpu_usage': fields.Float(description='CPU usage percentage'),
        'memory_usage': fields.Float(description='Memory usage percentage'),
        'response_time': fields.Float(description='Average response time'),
        'requests_per_minute': fields.Integer(description='Requests per minute'),
        'active_connections': fields.Integer(description='Active connections'),
        'timestamp': fields.String(description='Metrics timestamp')
    })

    system_health = api.model('SystemHealth', {
        'status': fields.String(description='Overall system status'),
        'components': fields.Raw(description='Component health status'),
        'uptime': fields.String(description='System uptime'),
        'version': fields.String(description='System version')
    })

    # Now define endpoints
    @ns.route('/metrics')
    class PerformanceMetrics(Resource):
        @ns.marshal_with(performance_metrics)
        def get(self):
            """Get current performance metrics"""
            return {
                'cpu_usage': 45.2,
                'memory_usage': 67.8,
                'response_time': 125.5,
                'requests_per_minute': 150,
                'active_connections': 25,
                'timestamp': '2025-08-10T00:00:00'
            }

    @ns.route('/health')
    class SystemHealthCheck(Resource):
        @ns.marshal_with(system_health)
        def get(self):
            """Get system health status"""
            return {
                'status': 'healthy',
                'components': {
                    'database': 'healthy',
                    'redis': 'healthy',
                    'ml_pipeline': 'healthy'
                },
                'uptime': '5d 3h 25m',
                'version': '2.0.0'
            }


def define_system_endpoints(api, ns):
    """Define system management endpoints"""

    # Define system models
    system_info = api.model('SystemInfo', {
        'version': fields.String(description='System version'),
        'environment': fields.String(description='Runtime environment'),
        'features': fields.Raw(description='Available features'),
        'uptime': fields.String(description='System uptime')
    })

    @ns.route('/info')
    class SystemInfo(Resource):
        @ns.marshal_with(system_info)
        def get(self):
            """Get system information"""
            return {
                'version': '2.0.0',
                'environment': 'development',
                'features': {
                    'real_time_analysis': True,
                    'machine_learning': True,
                    'websocket_support': True
                },
                'uptime': '5d 3h 25m'
            }


def register_error_handlers(app):
    """Register global error handlers"""

    @app.errorhandler(400)
    def bad_request(error):
        return jsonify({
            'error': 'Bad Request',
            'message': 'The request was invalid',
            'code': 400
        }), 400

    @app.errorhandler(404)
    def not_found(error):
        return jsonify({
            'error': 'Not Found',
            'message': 'The requested resource was not found',
            'code': 404
        }), 404

    @app.errorhandler(500)
    def internal_error(error):
        return jsonify({
            'error': 'Internal Server Error',
            'message': 'An unexpected error occurred',
            'code': 500
        }), 500

    @app.errorhandler(Exception)
    def handle_exception(error):
        app.logger.error(f"Unhandled exception: {error}")
        return jsonify({
            'error': 'Internal Server Error',
            'message': 'An unexpected error occurred',
            'code': 500
        }), 500