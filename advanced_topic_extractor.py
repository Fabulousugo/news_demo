# import numpy as np
# import re
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.cluster import KMeans
# from sklearn.metrics.pairwise import cosine_similarity
# from collections import Counter, defaultdict
# import logging
# from typing import List, Dict, Tuple
#

# Add these imports to the top of your analysis files
# (advanced_topic_extractor.py, ml_pipeline.py, etc.)

import re
import logging
import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Any, Tuple
import unicodedata
import string
import json
from collections import defaultdict, Counter

# For text processing
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer

# For machine learning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

# For transformers
import torch
from sentence_transformers import SentenceTransformer
from transformers import pipeline, AutoTokenizer, AutoModel

# Download required NLTK data (add this to your initialization)
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
except Exception as e:
    logging.warning(f"Failed to download NLTK data: {e}")


# Text preprocessing utilities
def clean_text(text: str) -> str:
    """Clean and normalize text"""
    if not text:
        return ""

    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s\.\!\?\,\;\:\-\(\)]', '', text)

    # Normalize unicode
    text = unicodedata.normalize('NFKD', text)

    return text


def extract_keywords(text: str, max_keywords: int = 10) -> List[str]:
    """Extract keywords from text using regex and NLP"""
    if not text:
        return []

    # Clean text
    cleaned = clean_text(text.lower())

    # Extract potential keywords (2-4 words)
    keyword_pattern = r'\b[a-zA-Z]{3,}\b(?:\s+[a-zA-Z]{3,}\b){0,3}'
    potential_keywords = re.findall(keyword_pattern, cleaned)

    # Filter and rank keywords
    stop_words = set(stopwords.words('english'))
    filtered_keywords = []

    for keyword in potential_keywords:
        words = keyword.split()
        if not any(word in stop_words for word in words):
            filtered_keywords.append(keyword)

    # Return top keywords
    return list(set(filtered_keywords))[:max_keywords]


try:
    from sentence_transformers import SentenceTransformer

    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


class AdvancedTopicExtractor:
    def __init__(self):
        self.setup_transformers()
        self.setup_traditional_methods()
        self.cache = {}

    def setup_transformers(self):
        """Initialize transformer models with fallback"""
        if TRANSFORMERS_AVAILABLE:
            try:
                self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
                self.semantic_available = True
                logging.info("Sentence transformer loaded successfully")
            except Exception as e:
                logging.warning(f"⚠️ Sentence transformer failed to load: {e}")
                self.semantic_available = False
        else:
            self.semantic_available = False

    def setup_traditional_methods(self):
        """Initialize traditional NLP methods"""
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 3),  # Include bigrams and trigrams
            min_df=2,
            max_df=0.8
        )

        # Political topic keywords for domain-specific similarity
        self.political_topics = {
            'economy': ['tax', 'budget', 'deficit', 'spending', 'economic', 'jobs', 'unemployment', 'gdp'],
            'healthcare': ['healthcare', 'medicare', 'medicaid', 'insurance', 'hospital', 'doctor', 'medical'],
            'immigration': ['immigration', 'border', 'visa', 'refugee', 'asylum', 'deportation', 'citizenship'],
            'environment': ['climate', 'environment', 'pollution', 'renewable', 'carbon', 'emissions', 'green'],
            'education': ['education', 'school', 'teacher', 'student', 'university', 'college', 'learning'],
            'defense': ['military', 'defense', 'security', 'war', 'terrorism', 'army', 'navy', 'air force'],
            'civil_rights': ['rights', 'freedom', 'liberty', 'equality', 'discrimination', 'justice', 'civil'],
            'gun_control': ['gun', 'firearm', 'weapon', 'shooting', 'amendment', 'nra', 'violence']
        }

    def extract_topics_and_similarity(self, articles: List[Dict]) -> List[Dict]:
        """Enhanced topic extraction with multiple similarity methods"""
        if not articles:
            return []

        texts = self._prepare_texts(articles)

        # Calculate multiple similarity matrices
        similarity_matrices = self._calculate_all_similarities(texts)

        # Extract political topics
        topic_assignments = self._assign_political_topics(texts)

        # Add similarity and topic information to articles
        enhanced_articles = self._enhance_articles_with_similarity(
            articles, similarity_matrices, topic_assignments
        )

        return enhanced_articles

    def _prepare_texts(self, articles: List[Dict]) -> List[str]:
        """Prepare and clean texts for analysis"""
        texts = []
        for article in articles:
            # Combine title, description, and content with appropriate weighting
            title = article.get('title', '')
            description = article.get('description', '')
            content = article.get('content', '')

            # Weight title more heavily as it's often the most informative
            combined_text = f"{title} {title} {description} {content}"
            cleaned_text = self._clean_text(combined_text)
            texts.append(cleaned_text)

        return texts

    def _clean_text(self, text: str) -> str:
        """Advanced text cleaning"""
        if not text:
            return ""

        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)

        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)

        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)

        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)

        # Handle common abbreviations
        abbreviations = {
            'u.s.': 'united states',
            'u.k.': 'united kingdom',
            'e.u.': 'european union',
            'g.o.p.': 'republican party'
        }

        text_lower = text.lower()
        for abbrev, expansion in abbreviations.items():
            text_lower = text_lower.replace(abbrev, expansion)

        return text_lower.strip()

    def _calculate_all_similarities(self, texts: List[str]) -> Dict[str, np.ndarray]:
        """Calculate similarity using multiple methods"""
        similarities = {}

        # Method 1: TF-IDF Cosine Similarity
        try:
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
            similarities['tfidf'] = cosine_similarity(tfidf_matrix)
            logging.info("TF-IDF similarity calculated")
        except Exception as e:
            logging.error(f" TF-IDF similarity failed: {e}")
            similarities['tfidf'] = np.eye(len(texts))

        # Method 2: Semantic Similarity (Sentence Transformers)
        if self.semantic_available:
            try:
                embeddings = self.sentence_model.encode(texts)
                similarities['semantic'] = cosine_similarity(embeddings)
                logging.info(" Semantic similarity calculated")
            except Exception as e:
                logging.error(f" Semantic similarity failed: {e}")
                similarities['semantic'] = similarities['tfidf']
        else:
            similarities['semantic'] = similarities['tfidf']

        # Method 3: Jaccard Similarity (Token Overlap)
        similarities['jaccard'] = self._calculate_jaccard_similarity(texts)

        # Method 4: Named Entity Similarity
        similarities['entity'] = self._calculate_entity_similarity(texts)

        # Method 5: Political Topic Similarity
        similarities['political_topic'] = self._calculate_political_topic_similarity(texts)

        # Method 6: Ensemble Similarity (Weighted Combination)
        similarities['ensemble'] = self._calculate_ensemble_similarity(similarities)

        return similarities

    def _calculate_jaccard_similarity(self, texts: List[str]) -> np.ndarray:
        """Calculate Jaccard similarity matrix"""
        n = len(texts)
        matrix = np.eye(n)

        tokenized_texts = [set(text.split()) for text in texts]

        for i in range(n):
            for j in range(i + 1, n):
                intersection = len(tokenized_texts[i] & tokenized_texts[j])
                union = len(tokenized_texts[i] | tokenized_texts[j])

                similarity = intersection / union if union > 0 else 0
                matrix[i][j] = matrix[j][i] = similarity

        return matrix

    def _calculate_entity_similarity(self, texts: List[str]) -> np.ndarray:
        """Calculate similarity based on named entities"""
        n = len(texts)
        matrix = np.eye(n)

        # Simple entity extraction (capitalized words)
        entity_sets = []
        for text in texts:
            # Extract potential entities (capitalized words, acronyms)
            entities = set(re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text))
            entities.update(re.findall(r'\b[A-Z]{2,}\b', text))  # Acronyms
            entity_sets.append(entities)

        for i in range(n):
            for j in range(i + 1, n):
                intersection = len(entity_sets[i] & entity_sets[j])
                union = len(entity_sets[i] | entity_sets[j])

                similarity = intersection / union if union > 0 else 0
                matrix[i][j] = matrix[j][i] = similarity

        return matrix

    def _calculate_political_topic_similarity(self, texts: List[str]) -> np.ndarray:
        """Calculate similarity based on political topic overlap"""
        n = len(texts)
        matrix = np.eye(n)

        # Create topic vectors for each text
        topic_vectors = []
        for text in texts:
            vector = {}
            for topic, keywords in self.political_topics.items():
                # Count keyword occurrences
                count = sum(text.lower().count(keyword) for keyword in keywords)
                vector[topic] = count
            topic_vectors.append(vector)

        # Calculate cosine similarity between topic vectors
        for i in range(n):
            for j in range(i + 1, n):
                vec1 = np.array(list(topic_vectors[i].values()))
                vec2 = np.array(list(topic_vectors[j].values()))

                # Cosine similarity
                dot_product = np.dot(vec1, vec2)
                norm1 = np.linalg.norm(vec1)
                norm2 = np.linalg.norm(vec2)

                if norm1 > 0 and norm2 > 0:
                    similarity = dot_product / (norm1 * norm2)
                else:
                    similarity = 0

                matrix[i][j] = matrix[j][i] = similarity

        return matrix

    def _calculate_ensemble_similarity(self, similarities: Dict[str, np.ndarray]) -> np.ndarray:
        """Create weighted ensemble of similarity methods"""
        weights = {
            'tfidf': 0.25,
            'semantic': 0.35 if self.semantic_available else 0,
            'jaccard': 0.15,
            'entity': 0.10,
            'political_topic': 0.15
        }

        # Normalize weights if semantic similarity not available
        if not self.semantic_available:
            total_weight = sum(w for k, w in weights.items() if k != 'semantic')
            weights = {k: v / total_weight for k, v in weights.items() if k != 'semantic'}

        n = len(similarities['tfidf'])
        ensemble = np.zeros((n, n))

        for method, weight in weights.items():
            if method in similarities:
                ensemble += weight * similarities[method]

        return ensemble

    def _assign_political_topics(self, texts: List[str]) -> List[Dict]:
        """Assign political topics to each text"""
        topic_assignments = []

        for text in texts:
            topic_scores = {}
            for topic, keywords in self.political_topics.items():
                # Score based on keyword frequency and TF-IDF importance
                score = 0
                for keyword in keywords:
                    # Simple frequency count
                    count = text.lower().count(keyword)
                    score += count

                topic_scores[topic] = score

            # Get top topics
            sorted_topics = sorted(topic_scores.items(), key=lambda x: x[1], reverse=True)
            primary_topic = sorted_topics[0][0] if sorted_topics[0][1] > 0 else 'other'

            topic_assignments.append({
                'primary_topic': primary_topic,
                'topic_scores': topic_scores,
                'topic_confidence': sorted_topics[0][1] / max(sum(topic_scores.values()), 1)
            })

        return topic_assignments

    def _enhance_articles_with_similarity(self, articles: List[Dict],
                                          similarities: Dict[str, np.ndarray],
                                          topics: List[Dict]) -> List[Dict]:
        """Add similarity and topic information to articles"""
        enhanced_articles = []

        for i, article in enumerate(articles):
            enhanced_article = article.copy()

            # Add similarity scores to other articles
            enhanced_article['similarities'] = {}
            for method, sim_matrix in similarities.items():
                enhanced_article['similarities'][method] = {}
                for j in range(len(articles)):
                    if i != j:
                        enhanced_article['similarities'][method][j] = float(sim_matrix[i][j])

            # Add topic information
            enhanced_article['topics'] = topics[i]

            # Add article quality score
            enhanced_article['quality_score'] = self._calculate_article_quality(article)

            enhanced_articles.append(enhanced_article)

        return enhanced_articles

    def _calculate_article_quality(self, article: Dict) -> float:
        """Calculate article quality score based on various factors"""
        score = 0.0

        # Title length (not too short, not too long)
        title_len = len(article.get('title', ''))
        if 30 <= title_len <= 100:
            score += 0.2

        # Description/content availability and length
        description = article.get('description', '')
        content = article.get('content', '')

        if len(description) > 50:
            score += 0.3
        if len(content) > 100:
            score += 0.3

        # URL presence (indicates legitimate source)
        if article.get('url'):
            score += 0.1

        # Publication date presence
        if article.get('published_at'):
            score += 0.1

        return min(score, 1.0)

    def find_similar_articles_advanced(self, target_idx: int, articles: List[Dict],
                                       method: str = 'ensemble', threshold: float = 0.3) -> List[Dict]:
        """Find similar articles using specified similarity method"""
        if target_idx >= len(articles) or method not in articles[target_idx].get('similarities', {}):
            return []

        target_article = articles[target_idx]
        similar_articles = []

        method_similarities = target_article['similarities'][method]

        for idx, similarity in method_similarities.items():
            if similarity > threshold:
                similar_articles.append({
                    'article': articles[idx],
                    'similarity': similarity,
                    'method_used': method,
                    'topic_overlap': self._calculate_topic_overlap(
                        target_article['topics'], articles[idx]['topics']
                    )
                })

        # Sort by similarity and quality
        similar_articles.sort(
            key=lambda x: (x['similarity'] * articles[x['article'].get('quality_score', 0.5)]),
            reverse=True
        )

        return similar_articles

    def _calculate_topic_overlap(self, topics1: Dict, topics2: Dict) -> float:
        """Calculate overlap between two topic assignments"""
        if topics1['primary_topic'] == topics2['primary_topic']:
            return 1.0

        # Calculate overlap in topic scores
        scores1 = topics1['topic_scores']
        scores2 = topics2['topic_scores']

        overlap = 0.0
        total_topics = len(scores1)

        for topic in scores1:
            if scores1[topic] > 0 and scores2[topic] > 0:
                overlap += min(scores1[topic], scores2[topic]) / max(scores1[topic], scores2[topic])

        return overlap / total_topics

    def get_optimal_threshold(self, articles: List[Dict], method: str = 'ensemble') -> float:
        """Dynamically determine optimal similarity threshold"""
        if not articles:
            return 0.3

        all_similarities = []
        for article in articles:
            if 'similarities' in article and method in article['similarities']:
                all_similarities.extend(article['similarities'][method].values())

        if not all_similarities:
            return 0.3

        # Use statistical approach: mean + 0.5 * std
        mean_sim = np.mean(all_similarities)
        std_sim = np.std(all_similarities)

        optimal_threshold = mean_sim + 0.5 * std_sim

        # Constrain to reasonable bounds
        return max(0.1, min(0.8, optimal_threshold))