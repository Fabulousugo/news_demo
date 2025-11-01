import unittest
import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
import json
import tempfile
import os
from datetime import datetime, timedelta
import sys

# Import your modules (adjust paths as needed)
from enhanced_bias_analyzer import EnhancedBiasAnalyzer
from advanced_topic_extractor import AdvancedTopicExtractor
from advanced_perspective_matcher import AdvancedPerspectiveMatcher
from robust_news_collector import RobustNewsCollector


class TestEnhancedBiasAnalyzer(unittest.TestCase):
    """Comprehensive tests for Enhanced Bias Analyzer"""

    def setUp(self):
        self.analyzer = EnhancedBiasAnalyzer()

        # Test articles with known bias patterns
        self.test_articles = {
            'left_biased': "Progressive policies and social justice are essential for equality. The government must address systemic inequality through inclusive programs.",
            'right_biased': "Traditional values and constitutional rights must be protected. Free market solutions and individual liberty are fundamental to our democracy.",
            'center_neutral': "The policy proposal will be reviewed by bipartisan committees. Evidence-based analysis shows mixed results from similar initiatives.",
            'empty': "",
            'spam': "Click here now!!! Limited time offer!!!"
        }

    def test_basic_bias_detection(self):
        """Test basic bias detection functionality"""
        # Test left-leaning text
        result = self.analyzer.analyze_bias_comprehensive(self.test_articles['left_biased'])
        self.assertIn(result['political_lean'], ['left', 'center'])
        self.assertIsInstance(result['confidence'], float)
        self.assertGreaterEqual(result['confidence'], 0)
        self.assertLessEqual(result['confidence'], 1)

        # Test right-leaning text
        result = self.analyzer.analyze_bias_comprehensive(self.test_articles['right_biased'])
        self.assertIn(result['political_lean'], ['right', 'center'])

        # Test neutral text
        result = self.analyzer.analyze_bias_comprehensive(self.test_articles['center_neutral'])
        self.assertEqual(result['political_lean'], 'center')

    def test_empty_text_handling(self):
        """Test handling of empty or invalid text"""
        result = self.analyzer.analyze_bias_comprehensive("")
        self.assertEqual(result['political_lean'], 'center')
        self.assertEqual(result['confidence'], 0.0)

        result = self.analyzer.analyze_bias_comprehensive(None)
        self.assertEqual(result['political_lean'], 'center')

    def test_method_breakdown(self):
        """Test that all analysis methods are included"""
        result = self.analyzer.analyze_bias_comprehensive(self.test_articles['left_biased'])

        self.assertIn('method_breakdown', result)
        breakdown = result['method_breakdown']

        # Check all methods are present
        expected_methods = ['keyword_analysis', 'entity_analysis', 'sentiment_analysis', 'linguistic_analysis']
        for method in expected_methods:
            self.assertIn(method, breakdown)
            self.assertIn('prediction', breakdown[method])
            self.assertIn('confidence', breakdown[method])

    def test_bias_strength_calculation(self):
        """Test bias strength categorization"""
        # High confidence should give strong bias
        with patch.object(self.analyzer, '_ensemble_prediction') as mock_ensemble:
            mock_ensemble.return_value = {'prediction': 'left', 'confidence': 0.8}
            result = self.analyzer.analyze_bias_comprehensive("test text")
            self.assertEqual(result['bias_strength'], 'strong')

        # Low confidence should give weak bias
        with patch.object(self.analyzer, '_ensemble_prediction') as mock_ensemble:
            mock_ensemble.return_value = {'prediction': 'center', 'confidence': 0.2}
            result = self.analyzer.analyze_bias_comprehensive("test text")
            self.assertEqual(result['bias_strength'], 'weak')

    def test_key_indicators_extraction(self):
        """Test extraction of key bias indicators"""
        result = self.analyzer.analyze_bias_comprehensive(self.test_articles['left_biased'])
        self.assertIn('key_indicators', result)
        self.assertIsInstance(result['key_indicators'], list)

        # Should contain relevant phrases for left-leaning text
        indicators_text = ' '.join(result['key_indicators']).lower()
        left_keywords = ['progressive', 'social justice', 'equality', 'inequality']
        found_keywords = [kw for kw in left_keywords if kw in indicators_text]
        self.assertGreater(len(found_keywords), 0, "Should find at least one left-leaning keyword")


class TestAdvancedTopicExtractor(unittest.TestCase):
    """Tests for Advanced Topic Extractor"""

    def setUp(self):
        self.extractor = AdvancedTopicExtractor()

        # Sample articles for testing
        self.test_articles = [
            {
                'title': 'Healthcare Reform Proposed by Congress',
                'description': 'New healthcare legislation aims to reduce costs and improve access',
                'content': 'The comprehensive healthcare reform includes provisions for medicare expansion'
            },
            {
                'title': 'Economic Policy Changes Announced',
                'description': 'Tax reform and budget adjustments planned for next fiscal year',
                'content': 'Economic experts analyze the potential impact of new tax policies'
            },
            {
                'title': 'Healthcare Access Improvements Discussed',
                'description': 'Medical insurance reforms could affect millions of Americans',
                'content': 'Healthcare providers welcome the proposed changes to insurance coverage'
            }
        ]

    def test_text_preparation(self):
        """Test text preparation and cleaning"""
        texts = self.extractor._prepare_texts(self.test_articles)

        self.assertEqual(len(texts), len(self.test_articles))

        # Check that title is weighted (appears multiple times)
        first_text = texts[0]
        title_words = self.test_articles[0]['title'].lower().split()
        for word in title_words:
            if len(word) > 3:  # Check meaningful words
                count = first_text.lower().count(word)
                self.assertGreaterEqual(count, 2, f"Title word '{word}' should appear at least twice")

    def test_similarity_calculation(self):
        """Test similarity matrix calculation"""
        similarities = self.extractor._calculate_all_similarities([
            "healthcare reform medical insurance",
            "healthcare access medical coverage",
            "economic policy tax reform"
        ])

        # Check that all similarity methods are present
        expected_methods = ['tfidf', 'jaccard', 'entity', 'political_topic', 'ensemble']
        for method in expected_methods:
            self.assertIn(method, similarities)

        # Check matrix dimensions
        for method, matrix in similarities.items():
            matrix_array = np.array(matrix)
            self.assertEqual(matrix_array.shape, (3, 3))

            # Check diagonal is 1 (self-similarity)
            np.testing.assert_array_almost_equal(np.diag(matrix_array), [1, 1, 1])

    def test_political_topic_assignment(self):
        """Test political topic assignment"""
        texts = self.extractor._prepare_texts(self.test_articles)
        topic_assignments = self.extractor._assign_political_topics(texts)

        self.assertEqual(len(topic_assignments), len(texts))

        # First and third articles should be about healthcare
        self.assertEqual(topic_assignments[0]['primary_topic'], 'healthcare')
        self.assertEqual(topic_assignments[2]['primary_topic'], 'healthcare')

        # Second article should be about economy
        self.assertEqual(topic_assignments[1]['primary_topic'], 'economy')

    def test_article_quality_scoring(self):
        """Test article quality scoring"""
        quality_score = self.extractor._calculate_article_quality(self.test_articles[0])

        self.assertIsInstance(quality_score, float)
        self.assertGreaterEqual(quality_score, 0)
        self.assertLessEqual(quality_score, 1)

        # Article with good metadata should score higher
        good_article = {
            'title': 'This is a well-written article title about important topics',
            'description': 'A comprehensive description that provides detailed information about the article content and its relevance',
            'content': 'Extensive content that covers the topic in depth with analysis and multiple perspectives. ' * 10,
            'url': 'https://example.com/article',
            'published_at': '2024-01-01T00:00:00Z'
        }

        good_score = self.extractor._calculate_article_quality(good_article)
        self.assertGreater(good_score, quality_score)


class TestAdvancedPerspectiveMatcher(unittest.TestCase):
    """Tests for Advanced Perspective Matcher"""

    def setUp(self):
        # Mock the dependencies
        self.mock_bias_analyzer = Mock()
        self.mock_topic_extractor = Mock()

        self.matcher = AdvancedPerspectiveMatcher(
            self.mock_bias_analyzer,
            self.mock_topic_extractor
        )

        # Sample articles with different perspectives
        self.test_articles = [
            {
                'title': 'Progressive Healthcare Reform Needed',
                'description': 'Universal healthcare would solve many problems',
                'political_lean': 'left',
                'reliability_score': 0.8,
                'published_at': '2024-01-01T00:00:00Z',
                'source': 'Progressive News'
            },
            {
                'title': 'Free Market Healthcare Solutions',
                'description': 'Market-based reforms are the answer',
                'political_lean': 'right',
                'reliability_score': 0.7,
                'published_at': '2024-01-01T00:00:00Z',
                'source': 'Conservative Tribune'
            },
            {
                'title': 'Bipartisan Healthcare Approach Proposed',
                'description': 'Balanced solution considers multiple viewpoints',
                'political_lean': 'center',
                'reliability_score': 0.9,
                'published_at': '2024-01-01T00:00:00Z',
                'source': 'Reuters'
            }
        ]

    def test_perspective_difference_calculation(self):
        """Test political perspective difference calculation"""
        # Same perspective should have distance 0
        self.assertEqual(self.matcher._calculate_perspective_difference('left', 'left'), 0.0)

        # Adjacent perspectives should have distance 0.5
        self.assertEqual(self.matcher._calculate_perspective_difference('left', 'center'), 0.5)
        self.assertEqual(self.matcher._calculate_perspective_difference('center', 'right'), 0.5)

        # Opposite perspectives should have distance 1.0
        self.assertEqual(self.matcher._calculate_perspective_difference('left', 'right'), 1.0)

    def test_content_quality_scoring(self):
        """Test content quality scoring"""
        # High quality article
        high_quality = {
            'title': 'Comprehensive Analysis of Policy Impact' * 2,  # Good length
            'description': 'Detailed description explaining the context and implications' * 3,
            'content': 'In-depth analysis with evidence and multiple sources' * 10,
            'author': 'Expert Journalist',
            'published_at': '2024-01-01T00:00:00Z',
            'source': 'Reputable News',
            'url': 'https://example.com'
        }

        quality_score = self.matcher._calculate_content_quality_score(high_quality)
        self.assertGreater(quality_score, 0.5)

        # Low quality article
        low_quality = {
            'title': 'Bad',
            'description': 'Short',
            'content': 'No content'
        }

        low_score = self.matcher._calculate_content_quality_score(low_quality)
        self.assertLess(low_score, quality_score)

    def test_freshness_scoring(self):
        """Test article freshness scoring"""
        # Recent article should score higher
        recent_date = datetime.now().isoformat()
        old_date = (datetime.now() - timedelta(days=30)).isoformat()

        recent_score = self.matcher._calculate_freshness_score({'published_at': recent_date})
        old_score = self.matcher._calculate_freshness_score({'published_at': old_date})

        self.assertGreater(recent_score, old_score)

    def test_find_alternative_perspectives(self):
        """Test finding alternative perspectives"""
        # Mock the topic extractor to return similar articles
        self.mock_topic_extractor.find_similar_articles_advanced.return_value = [
            {'article': self.test_articles[1], 'similarity': 0.8, 'topic_overlap': 0.7},
            {'article': self.test_articles[2], 'similarity': 0.6, 'topic_overlap': 0.5}
        ]

        # Mock bias analysis
        self.mock_bias_analyzer.analyze_bias_comprehensive.return_value = {
            'political_lean': 'right',
            'confidence': 0.7,
            'sentiment': 0.1
        }

        # Find alternatives for left-leaning article
        alternatives = self.matcher.find_alternative_perspectives(
            self.test_articles, 0, max_alternatives=5
        )

        # Should find alternatives with different perspectives
        self.assertGreater(len(alternatives), 0)

        # Alternatives should have different political lean than target
        target_lean = self.test_articles[0]['political_lean']
        for alt in alternatives:
            alt_lean = alt['article']['political_lean']
            self.assertNotEqual(alt_lean, target_lean)

    def test_perspective_diversity_filtering(self):
        """Test that perspective diversity is maintained"""
        # Create alternatives with same political lean
        alternatives = [
            {
                'article': {'political_lean': 'right', 'title': 'Article 1'},
                'composite_score': 0.8
            },
            {
                'article': {'political_lean': 'right', 'title': 'Article 2'},
                'composite_score': 0.7
            },
            {
                'article': {'political_lean': 'center', 'title': 'Article 3'},
                'composite_score': 0.6
            }
        ]

        diverse = self.matcher._ensure_perspective_diversity(alternatives, 2)

        # Should maintain diversity by selecting different perspectives
        leans = [alt['article']['political_lean'] for alt in diverse]
        self.assertEqual(len(set(leans)), len(diverse))


class TestRobustNewsCollector(unittest.TestCase):
    """Tests for Robust News Collector"""

    def setUp(self):
        self.collector = RobustNewsCollector()

    def test_text_signature_creation(self):
        """Test text signature creation for deduplication"""
        text1 = "Breaking: Major policy changes announced today"
        text2 = "BREAKING: Major policy changes announced today!"  # Similar but different punctuation
        text3 = "Completely different article about sports"

        sig1 = self.collector._create_text_signature(text1)
        sig2 = self.collector._create_text_signature(text2)
        sig3 = self.collector._create_text_signature(text3)

        # Similar texts should have similar signatures
        self.assertEqual(sig1, sig2)

        # Different texts should have different signatures
        self.assertNotEqual(sig1, sig3)

    def test_url_signature_creation(self):
        """Test URL signature creation"""
        url1 = "https://example.com/article?utm_source=twitter"
        url2 = "https://example.com/article?utm_source=facebook"
        url3 = "https://different.com/article"

        sig1 = self.collector._create_url_signature(url1)
        sig2 = self.collector._create_url_signature(url2)
        sig3 = self.collector._create_url_signature(url3)

        # Same domain and path should have same signature (ignoring query params)
        self.assertEqual(sig1, sig2)

        # Different domains should have different signatures
        self.assertNotEqual(sig1, sig3)

    def test_article_validation(self):
        """Test article content validation"""
        # Valid article
        valid_article = {
            'title': 'Important News Article About Current Events',
            'description': 'This article provides detailed information about recent developments',
            'url': 'https://example.com/article'
        }
        self.assertTrue(self.collector._validate_article_content(valid_article))

        # Invalid articles
        invalid_articles = [
            {'title': 'Short', 'description': 'Too short'},  # Too short
            {'title': 'Click here NOW!!!', 'description': 'Valid description'},  # Spam
            {'title': '', 'description': 'No title'},  # Missing title
            {'title': 'Valid title', 'description': ''}  # Missing description
        ]

        for invalid in invalid_articles:
            self.assertFalse(self.collector._validate_article_content(invalid))

    def test_relevance_calculation(self):
        """Test relevance score calculation"""
        query = "healthcare reform"

        # Highly relevant article
        relevant_article = {
            'title': 'Healthcare Reform Bill Passes Congress',
            'description': 'New healthcare reform legislation will change medical coverage nationwide'
        }

        # Less relevant article
        less_relevant = {
            'title': 'Sports News: Basketball Championship',
            'description': 'Local team wins important basketball game'
        }

        relevant_score = self.collector._calculate_relevance_score(relevant_article, query)
        less_relevant_score = self.collector._calculate_relevance_score(less_relevant, query)

        self.assertGreater(relevant_score, less_relevant_score)
        self.assertGreaterEqual(relevant_score, 0.5)  # Should be highly relevant

    @patch('requests.get')
    def test_api_error_handling(self, mock_get):
        """Test API error handling"""
        # Simulate API failure
        mock_get.side_effect = Exception("API Error")

        # Should handle errors gracefully and return empty list
        articles = self.collector._collect_from_newsapi_enhanced("test query")
        self.assertEqual(articles, [])

        # Should log the error but not crash
        articles = self.collector._collect_from_guardian_enhanced("test query")
        self.assertEqual(articles, [])


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete system"""

    def setUp(self):
        # Use real components but with mocked external dependencies
        self.bias_analyzer = EnhancedBiasAnalyzer()
        self.topic_extractor = AdvancedTopicExtractor()
        self.perspective_matcher = AdvancedPerspectiveMatcher(
            self.bias_analyzer, self.topic_extractor
        )

    def test_end_to_end_analysis(self):
        """Test complete analysis pipeline"""
        # Sample articles representing different perspectives
        articles = [
            {
                'title': 'Progressive Tax Reform Needed for Equality',
                'description': 'Higher taxes on wealthy could fund social programs and reduce inequality',
                'content': 'Progressive economists argue that increased taxation on high earners is essential for funding social justice initiatives',
                'political_lean': 'left',
                'source': 'Progressive News',
                'reliability_score': 0.8,
                'published_at': '2024-01-01T00:00:00Z'
            },
            {
                'title': 'Tax Cuts Boost Economic Growth',
                'description': 'Lower taxes stimulate business investment and job creation',
                'content': 'Conservative economists demonstrate that tax reductions lead to increased economic activity and employment',
                'political_lean': 'right',
                'source': 'Business Tribune',
                'reliability_score': 0.7,
                'published_at': '2024-01-01T00:00:00Z'
            },
            {
                'title': 'Balanced Tax Policy Analysis',
                'description': 'Economic research shows mixed results from different tax approaches',
                'content': 'Nonpartisan analysis reveals that both tax increases and decreases have context-dependent effects',
                'political_lean': 'center',
                'source': 'Economic Research Institute',
                'reliability_score': 0.9,
                'published_at': '2024-01-01T00:00:00Z'
            }
        ]

        # Step 1: Enhance articles with bias analysis
        for article in articles:
            full_text = f"{article['title']} {article['description']} {article['content']}"
            bias_result = self.bias_analyzer.analyze_bias_comprehensive(full_text)
            article.update(bias_result)

        # Step 2: Calculate similarities
        enhanced_articles = self.topic_extractor.extract_topics_and_similarity(articles)

        # Step 3: Find alternative perspectives
        alternatives = self.perspective_matcher.find_alternative_perspectives(
            enhanced_articles, 0, max_alternatives=5
        )

        # Verify results
        self.assertGreater(len(alternatives), 0, "Should find alternative perspectives")

        # Target article is left-leaning, alternatives should be different
        target_lean = enhanced_articles[0]['political_lean']
        for alt in alternatives:
            alt_lean = alt['article']['political_lean']
            self.assertNotEqual(alt_lean, target_lean,
                                "Alternatives should have different political lean")

        # Check that similarity scores are reasonable
        for alt in alternatives:
            self.assertGreaterEqual(alt['similarity'], 0, "Similarity should be non-negative")
            self.assertLessEqual(alt['similarity'], 1, "Similarity should not exceed 1")


class TestPerformanceBenchmarks(unittest.TestCase):
    """Performance benchmarks and stress tests"""

    def test_bias_analysis_performance(self):
        """Test bias analysis performance with various text lengths"""
        analyzer = EnhancedBiasAnalyzer()

        # Test with different text lengths
        test_texts = [
            "Short text" * 10,  # ~20 words
            "Medium length text" * 50,  # ~150 words
            "Long article text" * 200,  # ~600 words
            "Very long content" * 1000  # ~3000 words
        ]

        for i, text in enumerate(test_texts):
            start_time = datetime.now()
            result = analyzer.analyze_bias_comprehensive(text)
            end_time = datetime.now()

            duration = (end_time - start_time).total_seconds()

            # Analysis should complete within reasonable time
            self.assertLess(duration, 5.0, f"Analysis took too long for text {i}: {duration}s")

            # Should return valid results
            self.assertIn(result['political_lean'], ['left', 'center', 'right'])
            self.assertIsInstance(result['confidence'], float)

    def test_similarity_calculation_performance(self):
        """Test similarity calculation performance with many articles"""
        extractor = AdvancedTopicExtractor()

        # Generate test articles
        num_articles = 50
        articles = []
        for i in range(num_articles):
            articles.append({
                'title': f'Test Article {i} about various topics',
                'description': f'Description {i} with different content and perspectives',
                'content': f'Content {i} discussing important issues and policy matters'
            })

        start_time = datetime.now()
        enhanced_articles = extractor.extract_topics_and_similarity(articles)
        end_time = datetime.now()

        duration = (end_time - start_time).total_seconds()

        # Should handle 50 articles within reasonable time
        self.assertLess(duration, 30.0, f"Similarity calculation took too long: {duration}s")

        # Should return enhanced articles
        self.assertEqual(len(enhanced_articles), num_articles)

        # Each article should have similarity data
        for article in enhanced_articles:
            self.assertIn('similarities', article)
            self.assertIn('topics', article)


def run_comprehensive_tests():
    """Run all tests and generate report"""

    # Create test suite
    test_suite = unittest.TestSuite()

    # Add all test classes
    test_classes = [
        TestEnhancedBiasAnalyzer,
        TestAdvancedTopicExtractor,
        TestAdvancedPerspectiveMatcher,
        TestRobustNewsCollector,
        TestIntegration,
        TestPerformanceBenchmarks
    ]

    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)

    # Run tests with detailed output
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)

    # Generate summary report
    total_tests = result.testsRun
    failures = len(result.failures)
    errors = len(result.errors)
    success_rate = ((total_tests - failures - errors) / total_tests) * 100 if total_tests > 0 else 0

    print("\n" + "=" * 60)
    print("COMPREHENSIVE TEST REPORT")
    print("=" * 60)
    print(f"Total Tests Run: {total_tests}")
    print(f"Successful: {total_tests - failures - errors}")
    print(f"Failures: {failures}")
    print(f"Errors: {errors}")
    print(f"Success Rate: {success_rate:.1f}%")
    print("=" * 60)

    if failures > 0:
        print("\nFAILURES:")
        for test, traceback in result.failures:
            print(f"- {test}: {traceback.split('AssertionError:')[-1].strip()}")

    if errors > 0:
        print("\nERRORS:")
        for test, traceback in result.errors:
            print(f"- {test}: {traceback.split('Exception:')[-1].strip()}")

    return result


if __name__ == '__main__':
    # Run comprehensive tests
    run_comprehensive_tests()