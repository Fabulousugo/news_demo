#!/usr/bin/env python3
"""
Setup script for Enhanced News Bias Analysis System
===================================================

This script helps set up the system with all necessary dependencies
and configuration files.

Usage:
    python setup.py [--minimal] [--dev] [--full]
"""

import os
import sys
import subprocess
import platform
from pathlib import Path


def print_banner():
    """Print setup banner"""
    print("=" * 60)
    print("🚀 Enhanced News Bias Analysis System Setup")
    print("=" * 60)


def check_python_version():
    """Check Python version compatibility"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required!")
        print(f"Current version: {version.major}.{version.minor}.{version.micro}")
        sys.exit(1)

    print(f"✅ Python {version.major}.{version.minor}.{version.micro} detected")


def create_directories():
    """Create necessary directories"""
    directories = [
        "data",
        "cache",
        "logs",
        "exports",
        "models",
        "backups",
        "config",
        "templates",
        "static"
    ]

    print("\n📁 Creating directories...")
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"  Created: {directory}/")


def create_env_file():
    """Create .env file from template"""
    env_template = """# Enhanced News Bias Analysis System Configuration
# Copy this file to .env and update with your API keys

# News API Keys
NEWS_API_KEY=your_news_api_key_here
GUARDIAN_API_KEY=test
NYTIMES_API_KEY=your_nytimes_api_key_here

# Database Configuration
DATABASE_URL=sqlite:///data/news_analysis.db

# Redis Configuration (optional)
REDIS_URL=redis://localhost:6379/0

# Security Configuration
SECRET_KEY=your-secret-key-change-in-production
JWT_SECRET=your-jwt-secret-change-in-production

# Flask Configuration
FLASK_ENV=development
FLASK_APP=run_simple.py

# Logging Configuration
LOG_LEVEL=INFO
LOG_FILE=logs/app.log

# Performance Configuration
WORKERS=2
TIMEOUT=120

# CORS Configuration
CORS_ORIGINS=*

# Backup Configuration (optional)
BACKUP_ENABLED=false
BACKUP_DIRECTORY=backups
"""

    env_file = Path(".env")
    if not env_file.exists():
        print("\n📝 Creating .env configuration file...")
        with open(env_file, "w") as f:
            f.write(env_template)
        print("  Created: .env")
        print("  ⚠️  Please edit .env file with your API keys!")
    else:
        print("\n📝 .env file already exists, skipping...")


def install_dependencies(mode="minimal"):
    """Install Python dependencies"""
    print(f"\n📦 Installing {mode} dependencies...")

    if mode == "minimal":
        requirements_file = "requirements-essential.txt"
    elif mode == "dev":
        requirements_file = "requirements-dev.txt"
    else:  # full
        requirements_file = "requirements.txt"

    if not Path(requirements_file).exists():
        print(f"❌ Requirements file not found: {requirements_file}")
        return False

    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install",
            "-r", requirements_file
        ])
        print(f"✅ Dependencies installed from {requirements_file}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False


def download_nltk_data():
    """Download required NLTK data"""
    print("\n📚 Downloading NLTK data...")

    try:
        import nltk

        # Download required NLTK data
        nltk_downloads = [
            'punkt',
            'stopwords',
            'vader_lexicon',
            'wordnet'
        ]

        for download in nltk_downloads:
            try:
                nltk.download(download, quiet=True)
                print(f"  ✅ Downloaded: {download}")
            except Exception as e:
                print(f"  ⚠️  Failed to download {download}: {e}")

        return True

    except ImportError:
        print("  ⚠️  NLTK not installed, skipping NLTK data download")
        return False


def setup_spacy_model():
    """Setup spaCy model if available"""
    print("\n🧠 Setting up spaCy model...")

    try:
        import spacy

        # Try to download English model
        try:
            subprocess.check_call([
                sys.executable, "-m", "spacy", "download", "en_core_web_sm"
            ])
            print("  ✅ Downloaded: en_core_web_sm")
        except subprocess.CalledProcessError:
            print("  ⚠️  Failed to download spaCy model (optional)")

        return True

    except ImportError:
        print("  ⚠️  spaCy not installed, skipping model download")
        return False


def test_installation():
    """Test the installation"""
    print("\n🧪 Testing installation...")

    try:
        # Test core imports
        from enhanced_bias_analyzer import EnhancedBiasAnalyzer
        from robust_news_collector import RobustNewsCollector

        # Test basic functionality
        analyzer = EnhancedBiasAnalyzer()
        result = analyzer.analyze_bias("This is a test sentence.")

        if 'political_lean' in result:
            print("  ✅ Core bias analysis working")
        else:
            print("  ❌ Core bias analysis failed")
            return False

        # Test news collector
        collector = RobustNewsCollector()
        print("  ✅ News collector initialized")

        return True

    except ImportError as e:
        print(f"  ❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"  ❌ Test failed: {e}")
        return False


def print_next_steps(mode):
    """Print next steps for the user"""
    print("\n" + "=" * 60)
    print("🎉 Setup Complete!")
    print("=" * 60)

    print("\n📋 Next Steps:")
    print("1. Edit the .env file with your API keys:")
    print("   - Get NewsAPI key from: https://newsapi.org")
    print("   - Get NYTimes key from: https://developer.nytimes.com")
    print("   - Guardian API uses 'test' key by default")

    print("\n2. Run the application:")
    if mode == "minimal":
        print("   python run_simple.py")
    else:
        print("   python main_application.py")

    print("\n3. Open your browser and go to:")
    print("   http://localhost:5000")

    print("\n📖 Documentation:")
    print("   - API docs: http://localhost:5000/docs/")
    print("   - Health check: http://localhost:5000/health")

    if mode != "minimal":
        print("   - Admin dashboard: http://localhost:5000/admin")

    print("\n💡 Tips:")
    print("   - Start with the simple mode for development")
    print("   - Install Redis for advanced features")
    print("   - Check logs/ directory for troubleshooting")


def main():
    """Main setup function"""
    import argparse

    parser = argparse.ArgumentParser(description='Setup Enhanced News Bias Analysis System')
    parser.add_argument('--minimal', action='store_true', help='Install minimal dependencies only')
    parser.add_argument('--dev', action='store_true', help='Install development dependencies')
    parser.add_argument('--full', action='store_true', help='Install all dependencies')
    parser.add_argument('--skip-deps', action='store_true', help='Skip dependency installation')
    parser.add_argument('--skip-test', action='store_true', help='Skip installation test')

    args = parser.parse_args()

    # Determine installation mode
    if args.full:
        mode = "full"
    elif args.dev:
        mode = "dev"
    else:
        mode = "minimal"

    print_banner()
    check_python_version()
    create_directories()
    create_env_file()

    if not args.skip_deps:
        success = install_dependencies(mode)
        if not success:
            print("\n❌ Setup failed during dependency installation")
            sys.exit(1)

        download_nltk_data()

        if mode in ["dev", "full"]:
            setup_spacy_model()

    if not args.skip_test:
        success = test_installation()
        if not success:
            print("\n❌ Setup failed during testing")
            print("Try running: python setup.py --skip-test")
            sys.exit(1)

    print_next_steps(mode)


if __name__ == '__main__':
    main()