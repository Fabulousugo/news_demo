import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # API Keys (all free!)
    NEWS_API_KEY = os.getenv('NEWS_API_KEY', 'your_news_api_key_here')
    GUARDIAN_API_KEY = os.getenv('GUARDIAN_API_KEY', 'test')  # Guardian allows 'test' for development
    NYTIMES_API_KEY = os.getenv('NYTIMES_API_KEY', 'your_nytimes_api_key_here')

    # News sources by political leaning (expanded)
    LEFT_SOURCES = ['cnn', 'msnbc', 'the-guardian-uk', 'huffpost', 'vox']
    CENTER_SOURCES = ['reuters', 'bbc-news', 'associated-press', 'npr', 'usa-today']
    RIGHT_SOURCES = ['fox-news', 'wall-street-journal', 'new-york-post', 'daily-wire', 'breitbart-news']

    # Enhanced political bias keywords
    BIAS_KEYWORDS = {
        'left': [
            'progressive', 'liberal', 'democratic', 'climate change', 'social justice',
            'inequality', 'diversity', 'healthcare for all', 'green new deal', 'racial equity',
            'workers rights', 'minimum wage', 'medicare for all', 'gun control'
        ],
        'right': [
            'conservative', 'republican', 'traditional', 'law and order', 'free market',
            'fiscal responsibility', 'border security', 'second amendment', 'deregulation',
            'tax cuts', 'individual liberty', 'constitutional rights', 'family values'
        ],
        'center': [
            'bipartisan', 'moderate', 'compromise', 'balanced', 'objective',
            'nonpartisan', 'pragmatic', 'evidence-based', 'consensus', 'middle ground'
        ]
    }

    # API rate limits and settings
    API_SETTINGS = {
        'newsapi': {'requests_per_day': 1000, 'delay': 0.1},
        'guardian': {'requests_per_day': 'unlimited', 'delay': 0.2},
        'nytimes': {'requests_per_day': 1000, 'delay': 0.1},
        'rss': {'delay': 0.5}
    }
