#!/bin/bash

# Enhanced News Bias Analysis - Production Deployment Script
# This script handles complete deployment with monitoring and logging

set -euo pipefail

# Configuration
PROJECT_NAME="enhanced-news-bias-analysis"
VERSION="${VERSION:-2.0.0}"
ENVIRONMENT="${ENVIRONMENT:-production}"
LOG_FILE="deployment.log"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Logging function
log() {
    echo -e "${BLUE}[$(date '+%Y-%m-%d %H:%M:%S')]${NC} $1" | tee -a $LOG_FILE
}

error() {
    echo -e "${RED}[ERROR]${NC} $1" | tee -a $LOG_FILE
    exit 1
}

warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1" | tee -a $LOG_FILE
}

success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1" | tee -a $LOG_FILE
}

# Check prerequisites
check_prerequisites() {
    log "Checking prerequisites..."

    # Check Docker
    if ! command -v docker &> /dev/null; then
        error "Docker is not installed. Please install Docker first."
    fi

    # Check Docker Compose
    if ! command -v docker-compose &> /dev/null && ! docker compose version &> /dev/null; then
        error "Docker Compose is not installed. Please install Docker Compose first."
    fi

    # Check .env file
    if [ ! -f .env ]; then
        warning ".env file not found. Creating from template..."
        if [ -f .env.template ]; then
            cp .env.template .env
            warning "Please edit .env file with your API keys before continuing."
            read -p "Press Enter to continue after editing .env file..."
        else
            error ".env.template file not found. Please create .env file manually."
        fi
    fi

    success "Prerequisites check completed."
}

# Create necessary directories
create_directories() {
    log "Creating necessary directories..."

    directories=(
        "data"
        "cache"
        "logs"
        "exports"
        "nginx/ssl"
        "monitoring/prometheus"
        "monitoring/grafana/dashboards"
        "monitoring/grafana/datasources"
        "monitoring/logstash/pipeline"
        "database"
    )

    for dir in "${directories[@]}"; do
        if [ ! -d "$dir" ]; then
            mkdir -p "$dir"
            log "Created directory: $dir"
        fi
    done

    success "Directory structure created."
}

# Generate SSL certificates for HTTPS
generate_ssl_certificates() {
    log "Generating SSL certificates..."

    if [ ! -f "nginx/ssl/cert.pem" ] || [ ! -f "nginx/ssl/key.pem" ]; then
        log "Generating self-signed SSL certificates..."
        openssl req -x509 -newkey rsa:4096 -keyout nginx/ssl/key.pem -out nginx/ssl/cert.pem -days 365 -nodes \
            -subj "/C=US/ST=State/L=City/O=Organization/CN=localhost"

        if [ $? -eq 0 ]; then
            success "SSL certificates generated successfully."
        else
            warning "Failed to generate SSL certificates. HTTPS will not be available."
        fi
    else
        log "SSL certificates already exist."
    fi
}

# Create configuration files
create_config_files() {
    log "Creating configuration files..."

    # Nginx configuration
    if [ ! -f "nginx/nginx.conf" ]; then
        cat > nginx/nginx.conf << 'EOF'
events {
    worker_connections 1024;
}

http {
    upstream news_bias_api {
        server news-bias-api:5000;
    }

    # Rate limiting
    limit_req_zone $binary_remote_addr zone=api:10m rate=10r/s;

    # Security headers
    add_header X-Frame-Options "SAMEORIGIN" always;
    add_header X-XSS-Protection "1; mode=block" always;
    add_header X-Content-Type-Options "nosniff" always;
    add_header Referrer-Policy "no-referrer-when-downgrade" always;
    add_header Content-Security-Policy "default-src 'self' http: https: data: blob: 'unsafe-inline'" always;

    server {
        listen 80;
        server_name localhost;

        # Health check endpoint
        location /health {
            access_log off;
            return 200 "healthy\n";
            add_header Content-Type text/plain;
        }

        # Redirect HTTP to HTTPS
        location / {
            return 301 https://$server_name$request_uri;
        }
    }

    server {
        listen 443 ssl http2;
        server_name localhost;

        ssl_certificate /etc/nginx/ssl/cert.pem;
        ssl_certificate_key /etc/nginx/ssl/key.pem;
        ssl_protocols TLSv1.2 TLSv1.3;
        ssl_ciphers HIGH:!aNULL:!MD5;

        # Static files
        location /static/ {
            alias /app/static/;
            expires 1y;
            add_header Cache-Control "public, immutable";
        }

        # API endpoints with rate limiting
        location /api/ {
            limit_req zone=api burst=20 nodelay;
            proxy_pass http://news_bias_api;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
            proxy_connect_timeout 60s;
            proxy_send_timeout 60s;
            proxy_read_timeout 120s;
        }

        # Main application
        location / {
            proxy_pass http://news_bias_api;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
        }
    }
}
EOF
        success "Nginx configuration created."
    fi

    # Prometheus configuration
    if [ ! -f "monitoring/prometheus.yml" ]; then
        cat > monitoring/prometheus.yml << 'EOF'
global:
  scrape_interval: 15s
  evaluation_interval: 15s

scrape_configs:
  - job_name: 'news-bias-api'
    static_configs:
      - targets: ['news-bias-api:5000']
    metrics_path: '/api/v2/performance/metrics'
    scrape_interval: 30s

  - job_name: 'redis'
    static_configs:
      - targets: ['redis:6379']

  - job_name: 'nginx'
    static_configs:
      - targets: ['nginx:80']
EOF
        success "Prometheus configuration created."
    fi

    # Database initialization script
    if [ ! -f "database/init.sql" ]; then
        cat > database/init.sql << 'EOF'
-- Enhanced News Bias Analysis Database Initialization
-- This script initializes the PostgreSQL database for production use

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Create application user
CREATE USER news_analysis_app WITH ENCRYPTED PASSWORD 'secure_password';

-- Create database
CREATE DATABASE news_analysis OWNER news_analysis_app;

-- Grant permissions
GRANT ALL PRIVILEGES ON DATABASE news_analysis TO news_analysis_app;

\c news_analysis;

-- Create schema
CREATE SCHEMA IF NOT EXISTS news_bias AUTHORIZATION news_analysis_app;

-- Set default schema
ALTER USER news_analysis_app SET search_path = news_bias;
EOF
        success "Database initialization script created."
    fi
}

# Build and deploy application
deploy_application() {
    log "Building and deploying application..."

    # Set build arguments
    export BUILD_DATE=$(date -u +'%Y-%m-%dT%H:%M:%SZ')
    export VCS_REF=$(git rev-parse --short HEAD 2>/dev/null || echo "unknown")

    # Pull latest images
    log "Pulling latest base images..."
    docker-compose pull --ignore-pull-failures

    # Build application
    log "Building application image..."
    if docker-compose build --no-cache news-bias-api; then
        success "Application built successfully."
    else
        error "Failed to build application."
    fi

    # Start services based on environment
    case $ENVIRONMENT in
        "development")
            log "Starting development environment..."
            docker-compose --profile development up -d
            ;;
        "production")
            log "Starting production environment..."
            docker-compose --profile monitoring up -d
            ;;
        "full")
            log "Starting full environment with monitoring and logging..."
            docker-compose --profile monitoring --profile logging --profile background-tasks up -d
            ;;
        *)
            log "Starting minimal environment..."
            docker-compose up -d news-bias-api redis nginx
            ;;
    esac

    # Wait for services to be healthy
    log "Waiting for services to be healthy..."
    sleep 30

    # Check service health
    check_service_health
}

# Check service health
check_service_health() {
    log "Checking service health..."

    services=("news-bias-api" "redis" "nginx")

    for service in "${services[@]}"; do
        if docker-compose ps | grep "$service" | grep -q "Up"; then
            success "$service is running."
        else
            error "$service failed to start."
        fi
    done

    # Test API endpoint
    log "Testing API endpoint..."
    sleep 10

    if curl -f -s http://localhost/api/v2/performance/health > /dev/null; then
        success "API health check passed."
    else
        warning "API health check failed. Service may still be starting up."
    fi
}

# Post-deployment tasks
post_deployment_tasks() {
    log "Running post-deployment tasks..."

    # Database migrations (if needed)
    log "Running database migrations..."
    docker-compose exec news-bias-api python -c "
from database_manager import get_database_manager
db = get_database_manager()
print('Database initialized successfully.')
"

    # Clear cache
    log "Clearing application cache..."
    docker-compose exec news-bias-api python -c "
import os
import shutil
cache_dir = '/app/cache'
if os.path.exists(cache_dir):
    shutil.rmtree(cache_dir)
    os.makedirs(cache_dir)
print('Cache cleared successfully.')
"

    # Set up monitoring dashboards (if monitoring profile is active)
    if docker-compose ps | grep -q "grafana"; then
        log "Setting up Grafana dashboards..."
        sleep 30  # Wait for Grafana to start
        # Dashboard setup would go here
        log "Grafana available at: http://localhost:3000 (admin/admin)"
    fi

    success "Post-deployment tasks completed."
}

# Display deployment summary
deployment_summary() {
    log "Deployment Summary:"
    echo "===================="
    echo "Project: $PROJECT_NAME"
    echo "Version: $VERSION"
    echo "Environment: $ENVIRONMENT"
    echo "Build Date: $(date)"
    echo ""
    echo "Services Running:"
    docker-compose ps
    echo ""
    echo "Available Endpoints:"
    echo "- Main Application: http://localhost (HTTPS: https://localhost)"
    echo "- API Documentation: http://localhost/docs/"
    echo "- Performance Metrics: http://localhost/api/v2/performance/metrics"

    if docker-compose ps | grep -q "prometheus"; then
        echo "- Prometheus: http://localhost:9090"
    fi

    if docker-compose ps | grep -q "grafana"; then
        echo "- Grafana: http://localhost:3000"
    fi

    if docker-compose ps | grep -q "kibana"; then
        echo "- Kibana: http://localhost:5601"
    fi

    echo ""
    echo "Logs: docker-compose logs -f"
    echo "Stop: docker-compose down"
    echo "Full cleanup: docker-compose down -v --remove-orphans"

    success "Deployment completed successfully!"
}

# Cleanup function
cleanup() {
    log "Cleaning up deployment artifacts..."

    # Remove old images
    docker image prune -f

    # Remove unused volumes (with confirmation)
    read -p "Remove unused Docker volumes? [y/N]: " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        docker volume prune -f
    fi

    success "Cleanup completed."
}

# Main deployment flow
main() {
    log "Starting Enhanced News Bias Analysis deployment..."
    log "Environment: $ENVIRONMENT"
    log "Version: $VERSION"

    check_prerequisites
    create_directories
    generate_ssl_certificates
    create_config_files
    deploy_application
    post_deployment_tasks
    deployment_summary

    # Offer cleanup option
    echo ""
    read -p "Run cleanup (remove old images/volumes)? [y/N]: " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        cleanup
    fi

    log "Deployment script completed."
}

# Handle script arguments
case "${1:-deploy}" in
    "deploy")
        main
        ;;
    "stop")
        log "Stopping all services..."
        docker-compose down
        success "All services stopped."
        ;;
    "restart")
        log "Restarting all services..."
        docker-compose restart
        success "All services restarted."
        ;;
    "cleanup")
        cleanup
        ;;
    "logs")
        docker-compose logs -f
        ;;
    "health")
        check_service_health
        ;;
    *)
        echo "Usage: $0 {deploy|stop|restart|cleanup|logs|health}"
        echo ""
        echo "Commands:"
        echo "  deploy   - Full deployment (default)"
        echo "  stop     - Stop all services"
        echo "  restart  - Restart all services"
        echo "  cleanup  - Clean up Docker resources"
        echo "  logs     - Show service logs"
        echo "  health   - Check service health"
        exit 1
        ;;
esac