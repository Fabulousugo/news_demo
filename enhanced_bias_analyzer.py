import re
import numpy as np
from textblob import TextBlob
from collections import Counter
import logging
from config import Config


class EnhancedBiasAnalyzer:
    def __init__(self):
        self.bias_keywords = Config.BIAS_KEYWORDS
        self.political_entities = {
            'left_politicians': ['biden', 'sanders', 'warren', 'ocasio-cortez', 'pelosi'],
            'right_politicians': ['trump', 'desantis', 'mcconnell', 'cruz', 'hawley'],
            'left_organizations': ['aclu', 'planned parenthood', 'sierra club'],
            'right_organizations': ['nra', 'heritage foundation', 'cato institute']
        }

        # Enhanced sentiment lexicon for political context
        self.political_sentiment_words = {
            'positive_left': ['progressive', 'inclusive', 'equitable', 'sustainable'],
            'negative_left': ['regressive', 'discriminatory', 'unfair', 'harmful'],
            'positive_right': ['traditional', 'principled', 'constitutional', 'patriotic'],
            'negative_right': ['radical', 'extreme', 'unconstitutional', 'socialist']
        }

    def analyze_bias_comprehensive(self, text):
        """Multi-method bias analysis with confidence scoring"""
        if not text:
            return self._empty_result()

        text_clean = self._preprocess_text(text)

        # Method 1: Enhanced keyword analysis
        keyword_analysis = self._enhanced_keyword_analysis(text_clean)

        # Method 2: Entity-based bias detection
        entity_analysis = self._entity_bias_analysis(text_clean)

        # Method 3: Sentiment-context analysis
        sentiment_analysis = self._contextual_sentiment_analysis(text_clean)

        # Method 4: Linguistic pattern analysis
        linguistic_analysis = self._linguistic_pattern_analysis(text_clean)

        # Ensemble prediction with weighted voting
        ensemble_result = self._ensemble_prediction([
            keyword_analysis, entity_analysis, sentiment_analysis, linguistic_analysis
        ])

        return {
            'political_lean': ensemble_result['prediction'],
            'confidence': ensemble_result['confidence'],
            'sentiment': sentiment_analysis['sentiment'],
            'method_breakdown': {
                'keyword_analysis': keyword_analysis,
                'entity_analysis': entity_analysis,
                'sentiment_analysis': sentiment_analysis,
                'linguistic_analysis': linguistic_analysis
            },
            'bias_strength': self._calculate_bias_strength(ensemble_result),
            'key_indicators': self._extract_key_indicators(text_clean, ensemble_result)
        }

    def _preprocess_text(self, text):
        """Advanced text preprocessing"""
        # Convert to lowercase and remove extra whitespace
        text = re.sub(r'\s+', ' ', text.lower().strip())

        # Remove URLs, email addresses
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        text = re.sub(r'\S+@\S+', '', text)

        # Handle contractions
        contractions = {
            "won't": "will not", "can't": "cannot", "n't": " not",
            "'re": " are", "'ve": " have", "'ll": " will", "'d": " would"
        }
        for contraction, expansion in contractions.items():
            text = text.replace(contraction, expansion)

        return text

    def _enhanced_keyword_analysis(self, text):
        """Enhanced keyword analysis with context weighting"""
        bias_scores = {'left': 0, 'center': 0, 'right': 0}
        keyword_matches = {'left': [], 'center': [], 'right': []}

        # Weight keywords based on context (e.g., quotes vs. direct statements)
        sentences = text.split('.')

        for sentence in sentences:
            # Check if sentence is in quotes (potentially attributed to someone else)
            in_quotes = '"' in sentence or "'" in sentence
            context_weight = 0.5 if in_quotes else 1.0

            # Count weighted keywords
            for bias_type, keywords in self.bias_keywords.items():
                for keyword in keywords:
                    pattern = r'\b' + re.escape(keyword.lower()) + r'\b'
                    matches = len(re.findall(pattern, sentence))
                    if matches > 0:
                        bias_scores[bias_type] += matches * context_weight
                        keyword_matches[bias_type].extend([keyword] * matches)

        # Calculate confidence based on total keywords found
        total_keywords = sum(bias_scores.values())
        if total_keywords == 0:
            return {'prediction': 'center', 'confidence': 0.0, 'scores': bias_scores, 'matches': keyword_matches}

        max_bias = max(bias_scores, key=bias_scores.get)
        confidence = bias_scores[max_bias] / total_keywords

        return {
            'prediction': max_bias,
            'confidence': confidence,
            'scores': bias_scores,
            'matches': keyword_matches
        }

    def _entity_bias_analysis(self, text):
        """Analyze bias based on political entities mentioned"""
        entity_scores = {'left': 0, 'center': 0, 'right': 0}

        # Analyze politician mentions and context
        for politician in self.political_entities['left_politicians']:
            if politician in text:
                # Determine sentiment around politician mention
                context = self._extract_context_around_entity(text, politician)
                sentiment = TextBlob(context).sentiment.polarity

                # Positive mention of left politician = left bias
                # Negative mention of left politician = right bias
                if sentiment > 0.1:
                    entity_scores['left'] += 1
                elif sentiment < -0.1:
                    entity_scores['right'] += 1

        for politician in self.political_entities['right_politicians']:
            if politician in text:
                context = self._extract_context_around_entity(text, politician)
                sentiment = TextBlob(context).sentiment.polarity

                # Positive mention of right politician = right bias
                # Negative mention of right politician = left bias
                if sentiment > 0.1:
                    entity_scores['right'] += 1
                elif sentiment < -0.1:
                    entity_scores['left'] += 1

        # Organization mentions
        for org in self.political_entities['left_organizations']:
            if org in text:
                entity_scores['left'] += 0.5

        for org in self.political_entities['right_organizations']:
            if org in text:
                entity_scores['right'] += 0.5

        total_entities = sum(entity_scores.values())
        if total_entities == 0:
            return {'prediction': 'center', 'confidence': 0.0, 'scores': entity_scores}

        max_bias = max(entity_scores, key=entity_scores.get)
        confidence = entity_scores[max_bias] / total_entities

        return {
            'prediction': max_bias,
            'confidence': confidence,
            'scores': entity_scores
        }

    def _contextual_sentiment_analysis(self, text):
        """Analyze sentiment in political context"""
        overall_sentiment = TextBlob(text).sentiment.polarity

        # Analyze sentiment around specific political topics
        topic_sentiments = {}
        political_topics = ['immigration', 'healthcare', 'taxes', 'climate', 'gun', 'abortion']

        for topic in political_topics:
            if topic in text:
                context = self._extract_context_around_entity(text, topic, window=100)
                topic_sentiment = TextBlob(context).sentiment.polarity
                topic_sentiments[topic] = topic_sentiment

        # Determine bias based on sentiment patterns
        bias_indicators = 0
        if overall_sentiment > 0.3:  # Very positive
            bias_indicators += 1
        elif overall_sentiment < -0.3:  # Very negative
            bias_indicators += 1

        return {
            'sentiment': overall_sentiment,
            'topic_sentiments': topic_sentiments,
            'bias_indicators': bias_indicators,
            'confidence': min(abs(overall_sentiment) * 2, 1.0)
        }

    def _linguistic_pattern_analysis(self, text):
        """Analyze linguistic patterns that indicate bias"""
        patterns = {
            'left_patterns': [
                r'we must', r'it is clear that', r'obviously', r'undeniably',
                r'studies show', r'experts agree', r'research proves'
            ],
            'right_patterns': [
                r'common sense', r'as any sensible person', r'traditional values',
                r'founding fathers', r'constitutional', r'freedom-loving'
            ],
            'emotional_language': [
                r'outrageous', r'shocking', r'devastating', r'remarkable',
                r'incredible', r'unbelievable', r'catastrophic'
            ]
        }

        pattern_scores = {'left': 0, 'right': 0, 'emotional': 0}

        for bias_type, pattern_list in patterns.items():
            for pattern in pattern_list:
                matches = len(re.findall(pattern, text, re.IGNORECASE))
                if bias_type == 'emotional_language':
                    pattern_scores['emotional'] += matches
                else:
                    pattern_scores[bias_type] += matches

        # High emotional language can indicate bias but not direction
        emotional_bias = pattern_scores['emotional'] / max(len(text.split()), 1)

        if pattern_scores['left'] > pattern_scores['right']:
            prediction = 'left'
            confidence = pattern_scores['left'] / max(sum(pattern_scores.values()), 1)
        elif pattern_scores['right'] > pattern_scores['left']:
            prediction = 'right'
            confidence = pattern_scores['right'] / max(sum(pattern_scores.values()), 1)
        else:
            prediction = 'center'
            confidence = 0.1

        return {
            'prediction': prediction,
            'confidence': confidence,
            'emotional_score': emotional_bias,
            'pattern_matches': pattern_scores
        }

    def _ensemble_prediction(self, method_results):
        """Weighted ensemble of different bias detection methods"""
        # Assign weights based on method reliability
        weights = {
            'keyword_analysis': 0.35,
            'entity_analysis': 0.25,
            'sentiment_analysis': 0.20,
            'linguistic_analysis': 0.20
        }

        # Weighted voting
        bias_votes = {'left': 0, 'center': 0, 'right': 0}
        total_confidence = 0

        for i, (method_name, weight) in enumerate(weights.items()):
            method_result = method_results[i]
            prediction = method_result['prediction']
            confidence = method_result['confidence']

            weighted_vote = weight * confidence
            bias_votes[prediction] += weighted_vote
            total_confidence += weight * confidence

        # Final prediction
        final_prediction = max(bias_votes, key=bias_votes.get)
        final_confidence = bias_votes[final_prediction] / max(sum(bias_votes.values()), 0.001)

        return {
            'prediction': final_prediction,
            'confidence': final_confidence,
            'vote_distribution': bias_votes
        }

    def _calculate_bias_strength(self, ensemble_result):
        """Calculate how strong the bias is (weak/moderate/strong)"""
        confidence = ensemble_result['confidence']

        if confidence >= 0.7:
            return 'strong'
        elif confidence >= 0.4:
            return 'moderate'
        else:
            return 'weak'

    def _extract_key_indicators(self, text, ensemble_result):
        """Extract the specific phrases that most contributed to bias classification"""
        prediction = ensemble_result['prediction']
        key_phrases = []

        # Find keywords that match the prediction
        if prediction in self.bias_keywords:
            for keyword in self.bias_keywords[prediction]:
                if keyword.lower() in text:
                    # Extract surrounding context
                    context = self._extract_context_around_entity(text, keyword, window=50)
                    key_phrases.append(context.strip())

        return key_phrases[:3]  # Return top 3 indicators

    def _extract_context_around_entity(self, text, entity, window=50):
        """Extract text context around an entity mention"""
        entity_lower = entity.lower()
        text_lower = text.lower()

        start_idx = text_lower.find(entity_lower)
        if start_idx == -1:
            return ""

        start = max(0, start_idx - window)
        end = min(len(text), start_idx + len(entity) + window)

        return text[start:end]

    def _empty_result(self):
        """Return empty result structure"""
        return {
            'political_lean': 'center',
            'confidence': 0.0,
            'sentiment': 0.0,
            'method_breakdown': {},
            'bias_strength': 'weak',
            'key_indicators': []
        }