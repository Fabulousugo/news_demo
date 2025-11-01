import numpy as np
from typing import List, Dict, Tuple, Optional
import logging
from collections import defaultdict, Counter


class AdvancedPerspectiveMatcher:
    def __init__(self, bias_analyzer, topic_extractor):
        self.bias_analyzer = bias_analyzer
        self.topic_extractor = topic_extractor
        self.logger = logging.getLogger(__name__)

        # Perspective scoring weights
        self.scoring_weights = {
            'similarity': 0.25,
            'perspective_difference': 0.30,
            'quality': 0.20,
            'reliability': 0.15,
            'freshness': 0.10
        }

        # Political distance matrix
        self.political_distances = {
            ('left', 'center'): 1,
            ('center', 'left'): 1,
            ('center', 'right'): 1,
            ('right', 'center'): 1,
            ('left', 'right'): 2,
            ('right', 'left'): 2,
            ('left', 'left'): 0,
            ('center', 'center'): 0,
            ('right', 'right'): 0
        }

    def find_alternative_perspectives(self, articles: List[Dict],
                                      target_article_idx: int,
                                      max_alternatives: int = 8) -> List[Dict]:
        """Find alternative political perspectives with advanced scoring"""

        if target_article_idx >= len(articles):
            self.logger.warning(f"Invalid target article index: {target_article_idx}")
            return []

        target_article = articles[target_article_idx]
        target_lean = target_article.get('political_lean', 'center')

        self.logger.info(f"Finding alternatives for {target_lean} perspective article")

        # Get similar articles using advanced topic extractor
        similar_articles = self.topic_extractor.find_similar_articles_advanced(
            target_article_idx, articles, method='ensemble', threshold=0.2
        )

        # Filter and score alternative perspectives
        alternative_perspectives = self._score_alternative_perspectives(
            target_article, similar_articles, target_lean
        )

        # Apply diversity filtering
        diverse_alternatives = self._ensure_perspective_diversity(
            alternative_perspectives, max_alternatives
        )

        # Final ranking and selection
        final_alternatives = self._final_ranking_and_selection(
            diverse_alternatives, max_alternatives
        )

        self.logger.info(f"Found {len(final_alternatives)} alternative perspectives")
        return final_alternatives

    def _score_alternative_perspectives(self, target_article: Dict,
                                        similar_articles: List[Dict],
                                        target_lean: str) -> List[Dict]:
        """Score potential alternative perspectives using multiple criteria"""

        alternatives = []

        for similar in similar_articles:
            article = similar['article']
            article_lean = article.get('political_lean', 'center')

            # Only consider articles with different political perspectives
            if article_lean == target_lean:
                continue

            # Calculate comprehensive scoring
            scores = self._calculate_comprehensive_scores(
                target_article, article, similar, target_lean, article_lean
            )

            # Perform enhanced bias analysis
            enhanced_bias_analysis = self._perform_enhanced_bias_analysis(article)

            alternative = {
                'article': article,
                'similarity': similar['similarity'],
                'scores': scores,
                'bias_analysis': enhanced_bias_analysis,
                'perspective_difference': self._calculate_perspective_difference(target_lean, article_lean),
                'argument_strength': self._assess_argument_strength(article),
                'source_credibility': self._assess_source_credibility(article),
                'topic_alignment': similar.get('topic_overlap', 0)
            }

            # Calculate composite score
            alternative['composite_score'] = self._calculate_composite_score(alternative)

            alternatives.append(alternative)

        # Sort by composite score
        alternatives.sort(key=lambda x: x['composite_score'], reverse=True)

        return alternatives

    def _calculate_comprehensive_scores(self, target_article: Dict, article: Dict,
                                        similar: Dict, target_lean: str,
                                        article_lean: str) -> Dict:
        """Calculate comprehensive scoring metrics"""

        scores = {}

        # 1. Content Quality Score
        scores['quality'] = self._calculate_content_quality_score(article)

        # 2. Source Reliability Score
        scores['reliability'] = article.get('reliability_score', 0.5)

        # 3. Freshness Score (how recent the article is)
        scores['freshness'] = self._calculate_freshness_score(article)

        # 4. Relevance Score
        scores['relevance'] = article.get('relevance_score', similar['similarity'])

        # 5. Perspective Value Score (how valuable this perspective is)
        scores['perspective_value'] = self._calculate_perspective_value(
            target_lean, article_lean, article
        )

        # 6. Argument Diversity Score
        scores['argument_diversity'] = self._calculate_argument_diversity(
            target_article, article
        )

        return scores

    def _calculate_content_quality_score(self, article: Dict) -> float:
        """Calculate content quality based on multiple factors"""
        quality_factors = []

        # Length and completeness
        title_quality = min(len(article.get('title', '')) / 100, 1.0)
        description_quality = min(len(article.get('description', '')) / 300, 1.0)
        content_quality = min(len(article.get('content', '')) / 500, 1.0)

        quality_factors.extend([title_quality, description_quality, content_quality])

        # Metadata completeness
        metadata_score = sum([
            bool(article.get('author')),
            bool(article.get('published_at')),
            bool(article.get('source')),
            bool(article.get('url'))
        ]) / 4

        quality_factors.append(metadata_score)

        # Overall quality metrics if available
        if 'quality_metrics' in article:
            quality_factors.append(article['quality_metrics'].get('overall_quality', 0))

        return np.mean(quality_factors)

    def _calculate_freshness_score(self, article: Dict) -> float:
        """Calculate freshness score based on publication date"""
        from datetime import datetime, timedelta

        pub_date_str = article.get('published_at', '')
        if not pub_date_str:
            return 0.5  # Default score for unknown dates

        try:
            # Handle different date formats
            if 'T' in pub_date_str:
                pub_date = datetime.fromisoformat(pub_date_str.replace('Z', '+00:00'))
            else:
                pub_date = datetime.strptime(pub_date_str[:19], '%Y-%m-%d %H:%M:%S')

            # Calculate age in days
            age_days = (datetime.now() - pub_date.replace(tzinfo=None)).days

            # Fresher articles get higher scores (decay over 30 days)
            freshness = max(0, 1 - (age_days / 30))
            return freshness

        except Exception as e:
            self.logger.warning(f"Date parsing error: {e}")
            return 0.5

    def _calculate_perspective_value(self, target_lean: str, article_lean: str,
                                     article: Dict) -> float:
        """Calculate how valuable this perspective is"""

        # Base value from political distance
        distance = self.political_distances.get((target_lean, article_lean), 0)
        base_value = distance / 2  # Normalize to 0-1

        # Bonus for underrepresented perspectives
        # (This could be enhanced with actual data about perspective frequency)
        if article_lean == 'center':
            base_value *= 1.2  # Center perspectives are valuable

        # Bonus for high-quality sources with different perspectives
        source_bonus = article.get('reliability_score', 0.5) * 0.2

        # Penalty for extreme bias (very low confidence in center classification)
        bias_analysis = article.get('bias_analysis', {})
        if bias_analysis.get('political_lean') == 'center' and bias_analysis.get('confidence', 0) < 0.3:
            base_value *= 0.8  # Uncertain center classification gets penalty

        return min(base_value + source_bonus, 1.0)

    def _calculate_argument_diversity(self, target_article: Dict, article: Dict) -> float:
        """Calculate how different the arguments/framing are"""

        # Compare key indicators from bias analysis
        target_indicators = set(target_article.get('key_indicators', []))
        article_indicators = set(article.get('key_indicators', []))

        if not target_indicators and not article_indicators:
            return 0.5  # Default score when no indicators

        # Calculate Jaccard distance (1 - similarity)
        intersection = len(target_indicators & article_indicators)
        union = len(target_indicators | article_indicators)

        if union == 0:
            return 0.5

        jaccard_similarity = intersection / union
        argument_diversity = 1 - jaccard_similarity

        return argument_diversity

    def _perform_enhanced_bias_analysis(self, article: Dict) -> Dict:
        """Perform enhanced bias analysis on article"""

        # Use the enhanced bias analyzer
        full_text = f"{article['title']} {article['description']} {article.get('content', '')}"

        if hasattr(self.bias_analyzer, 'analyze_bias_comprehensive'):
            bias_result = self.bias_analyzer.analyze_bias_comprehensive(full_text)
        else:
            bias_result = self.bias_analyzer.analyze_bias(full_text)

        # Add article-specific metadata to bias analysis
        bias_result['source_lean'] = article.get('political_lean', 'center')
        bias_result['source_reliability'] = article.get('reliability_score', 0.5)

        return bias_result

    def _assess_argument_strength(self, article: Dict) -> float:
        """Assess the strength of arguments presented in the article"""

        strength_indicators = 0
        total_possible = 5

        # Check for evidence indicators
        content = (article.get('title', '') + ' ' +
                   article.get('description', '') + ' ' +
                   article.get('content', '')).lower()

        evidence_words = ['study', 'research', 'data', 'evidence', 'analysis',
                          'report', 'survey', 'poll', 'statistics', 'findings']

        if any(word in content for word in evidence_words):
            strength_indicators += 1

        # Check for author credentials
        if article.get('author'):
            strength_indicators += 1

        # Check for source credibility
        if article.get('reliability_score', 0) > 0.7:
            strength_indicators += 1

        # Check for balanced language (not too emotional)
        bias_analysis = article.get('bias_analysis', {})
        if bias_analysis.get('method_breakdown', {}).get('linguistic_analysis', {}).get('emotional_score', 1) < 0.5:
            strength_indicators += 1

        # Check for content depth
        if len(article.get('content', '')) > 500:
            strength_indicators += 1

        return strength_indicators / total_possible

    def _assess_source_credibility(self, article: Dict) -> float:
        """Assess overall source credibility"""

        credibility_factors = []

        # Reliability score from source
        credibility_factors.append(article.get('reliability_score', 0.5))

        # API source credibility
        api_source = article.get('api_source', '')
        api_credibility = {
            'NewsAPI': 0.8,
            'Guardian': 0.9,
            'NYTimes': 0.9,
            'RSS': 0.7
        }
        credibility_factors.append(api_credibility.get(api_source, 0.6))

        # Source name credibility (could be enhanced with a credibility database)
        source_name = article.get('source', '').lower()
        known_credible = ['reuters', 'associated press', 'bbc', 'npr', 'pbs']
        if any(credible in source_name for credible in known_credible):
            credibility_factors.append(0.9)
        else:
            credibility_factors.append(0.6)

        return np.mean(credibility_factors)

    def _calculate_composite_score(self, alternative: Dict) -> float:
        """Calculate final composite score for alternative perspective"""

        scores = alternative['scores']

        # Weighted combination of all factors
        composite = (
                scores.get('quality', 0) * self.scoring_weights['quality'] +
                scores.get('reliability', 0) * self.scoring_weights['reliability'] +
                scores.get('freshness', 0) * self.scoring_weights['freshness'] +
                alternative.get('similarity', 0) * self.scoring_weights['similarity'] +
                alternative.get('perspective_difference', 0) * self.scoring_weights['perspective_difference']
        )

        # Bonuses for high-value perspectives
        composite += alternative.get('argument_strength', 0) * 0.1
        composite += alternative.get('source_credibility', 0) * 0.1

        # Penalty for very low topic alignment
        if alternative.get('topic_alignment', 0) < 0.1:
            composite *= 0.8

        return min(composite, 1.0)

    def _ensure_perspective_diversity(self, alternatives: List[Dict],
                                      max_alternatives: int) -> List[Dict]:
        """Ensure diversity in selected alternative perspectives"""

        if len(alternatives) <= max_alternatives:
            return alternatives

        # Group by political lean
        by_lean = defaultdict(list)
        for alt in alternatives:
            lean = alt['article'].get('political_lean', 'center')
            by_lean[lean].append(alt)

        # Sort each group by composite score
        for lean in by_lean:
            by_lean[lean].sort(key=lambda x: x['composite_score'], reverse=True)

        # Select diverse alternatives
        diverse_alternatives = []

        # Calculate distribution
        num_leans = len(by_lean)
        if num_leans == 0:
            return []

        base_per_lean = max_alternatives // num_leans
        remainder = max_alternatives % num_leans

        # Distribute alternatives across political leans
        for i, (lean, alts) in enumerate(by_lean.items()):
            count = base_per_lean + (1 if i < remainder else 0)
            diverse_alternatives.extend(alts[:count])

        return diverse_alternatives

    def _final_ranking_and_selection(self, alternatives: List[Dict],
                                     max_alternatives: int) -> List[Dict]:
        """Final ranking and selection of alternative perspectives"""

        # Re-sort by composite score
        alternatives.sort(key=lambda x: x['composite_score'], reverse=True)

        # Apply final filters
        filtered_alternatives = []

        for alt in alternatives:
            # Skip very low quality articles
            if alt['scores'].get('quality', 0) < 0.2:
                continue

            # Skip articles with very low similarity (likely irrelevant)
            if alt.get('similarity', 0) < 0.15:
                continue

            # Skip articles from unreliable sources
            if alt.get('source_credibility', 0) < 0.3:
                continue

            filtered_alternatives.append(alt)

            if len(filtered_alternatives) >= max_alternatives:
                break

        # Add ranking position for UI display
        for i, alt in enumerate(filtered_alternatives):
            alt['rank'] = i + 1
            alt['recommendation_strength'] = self._calculate_recommendation_strength(alt)

        return filtered_alternatives

    def _calculate_recommendation_strength(self, alternative: Dict) -> str:
        """Calculate recommendation strength label"""
        score = alternative['composite_score']

        if score >= 0.8:
            return 'Strong'
        elif score >= 0.6:
            return 'Moderate'
        elif score >= 0.4:
            return 'Weak'
        else:
            return 'Very Weak'

    def _calculate_perspective_difference(self, lean1: str, lean2: str) -> float:
        """Calculate normalized perspective difference score"""
        distance = self.political_distances.get((lean1, lean2), 0)
        return distance / 2  # Normalize to 0-1 scale

    def get_perspective_summary(self, alternatives: List[Dict]) -> Dict:
        """Generate summary statistics for found perspectives"""

        if not alternatives:
            return {'total': 0, 'by_lean': {}, 'average_quality': 0}

        # Count by political lean
        lean_counts = Counter(alt['article'].get('political_lean', 'center')
                              for alt in alternatives)

        # Calculate average scores
        avg_quality = np.mean([alt['scores'].get('quality', 0) for alt in alternatives])
        avg_similarity = np.mean([alt.get('similarity', 0) for alt in alternatives])
        avg_credibility = np.mean([alt.get('source_credibility', 0) for alt in alternatives])

        # Get source diversity
        sources = set(alt['article'].get('source', '') for alt in alternatives)

        return {
            'total': len(alternatives),
            'by_lean': dict(lean_counts),
            'average_quality': avg_quality,
            'average_similarity': avg_similarity,
            'average_credibility': avg_credibility,
            'source_diversity': len(sources),
            'unique_sources': list(sources)
        }