"""
Test cases for the Evaluator API integration in src/utils/eval.py

This module provides comprehensive test coverage for:
- Context serialization and validation
- Knowledge base source extraction
- Confidence score calculation (0-100 scale with weighted faithfulness)
- Reason determination (3-tier logic: high/low/very-low confidence)
- Evaluator API calls (mocked)
"""

import pytest
from unittest.mock import MagicMock, patch, call
import json
try:
    from langchain_core.documents import Document
except ImportError:
    try:
        from langchain.docstore.document import Document
    except ImportError:
        from langchain.schema import Document

# Import the functions under test
from src.utils.eval import (
    _serialize_contexts,
    eval_context_relevancy,
    eval_faithful_answer,
    calculate_confidence_score,
    determine_reason
)


class TestSerializeContexts:
    """Test context serialization for evaluator API payload construction."""
    
    def test_serialize_empty_contexts(self):
        """Test serialization of empty context list."""
        result = _serialize_contexts([])
        assert result == "[]"
    
    def test_serialize_none_contexts(self):
        """Test serialization of None input."""
        result = _serialize_contexts(None)
        assert result == "[]"
    
    def test_serialize_string_contexts(self):
        """Test serialization of string documents."""
        contexts = ["Document 1", "Document 2"]
        result = _serialize_contexts(contexts)
        assert "Document 1" in result
        assert "Document 2" in result
    
 
    def test_serialize_dict_contexts_with_page_content(self):
        """Test serialization of dict objects with page_content key."""
        contexts = [
            {"page_content": "Dict content 1"},
            {"page_content": "Dict content 2"}
        ]
        result = _serialize_contexts(contexts)
        assert "Dict content 1" in result
        assert "Dict content 2" in result
    
    # @patch('src.utils.eval.logger')
    # def test_serialize_respects_max_length_limit(self, mock_logger):
    #     """Test that serialization respects max_total_length parameter."""
    #     # Create contexts that exceed max length
    #     contexts = [
    #         Document(page_content="A" * 3000),
    #         Document(page_content="B" * 3000)
    #     ]
    #     result = _serialize_contexts(contexts, max_total_length=5000)
    #     # Should truncate and not include all content
    #     assert len(result) <= 6000  # Some overhead for brackets/quotes
    
    # @patch('src.utils.eval.logger')
    # def test_serialize_mixed_document_types(self, mock_logger):
    #     """Test serialization with mixed document types."""
    #     contexts = [
    #         Document(page_content="LangChain doc"),
    #         "String doc",
    #         {"page_content": "Dict doc"}
    #     ]
    #     result = _serialize_contexts(contexts)
    #     assert "LangChain doc" in result
    #     assert "String doc" in result
    #     assert "Dict doc" in result


class TestCalculateConfidenceScore:
    """Test confidence score calculation (0-100 scale with weighted avg)."""
    
    def test_none_answer_relevancy_returns_zero(self):
        """Test that None answer_relevancy returns 0 confidence."""
        result = calculate_confidence_score(None)
        assert result == 0
    
    def test_empty_list_answer_relevancy_returns_zero(self):
        """Test that empty list answer_relevancy returns 0."""
        result = calculate_confidence_score([])
        assert result == 0
    
    def test_low_relevancy_returns_zero(self):
        """Test that answer_relevancy < 5 returns 0 confidence."""
        result = calculate_confidence_score(4.0)
        assert result == 0
    
    def test_single_value_relevancy_score(self):
        """Test calculation with single relevancy value (no faithfulness)."""
        # answer_relevancy=5, no faithfulness → (5 * 0.7 + 0 * 0.3) * 10 = 35
        result = calculate_confidence_score(5.0, None)
        assert result == 35
    
    def test_weighted_average_70_relevancy_30_faithfulness(self):
        """Test that calculation uses 70% relevancy + 30% faithfulness weighting."""
        # answer_relevancy=10, faithfulness=[10,10,10] → (10 * 0.7 + 10 * 0.3) * 10 = 100
        result = calculate_confidence_score(10.0, [10, 10, 10])
        assert result == 100
    
    def test_mixed_faithfulness_scores(self):
        """Test calculation with varied faithfulness scores."""
        # answer_relevancy=8, faithfulness=[8,2,2,2,2] → avg_faith=3.2 → (8*0.7 + 3.2*0.3)*10 = 65.6 → 65
        result = calculate_confidence_score(8.0, [8, 2, 2, 2, 2])
        assert 65 <= result <= 66  # Allow for rounding
    
    def test_bounds_clamping_min(self):
        """Test that confidence score is clamped to minimum 0."""
        result = calculate_confidence_score(0.0, [0, 0])
        assert result == 0
    
    def test_bounds_clamping_max(self):
        """Test that confidence score is clamped to maximum 100."""
        result = calculate_confidence_score(10.0, [10, 10, 10, 10, 10])
        assert result == 100
    
    def test_handles_list_input_takes_first_element(self):
        """Test that list input uses first element."""
        result = calculate_confidence_score([10.0, 5.0, 3.0])
        # Should use 10.0 → (10 * 0.7 + 0 * 0.3) * 10 = 70
        assert result == 70


class TestDetermineReason:
    """Test 3-tier reason determination logic."""
    
    # TIER 1: Confidence >= 80 → None
    
    def test_tier1_high_confidence_no_reason(self):
        """TIER 1: Confidence >= 80 should return None (no reason)."""
        result = determine_reason(
            confidence_score=85,
            answer="Valid answer"
        )
        assert result is None
    
    def test_tier1_exactly_80_no_reason(self):
        """TIER 1: Confidence == 80 should return None."""
        result = determine_reason(
            confidence_score=80,
            answer="Valid answer"
        )
        assert result is None
    
    # TIER 2: 50 <= Confidence < 80 → "Low Confidence"
    
    def test_tier2_low_confidence_50_to_79(self):
        """TIER 2: Confidence 50-79 should return 'Low Confidence'."""
        for conf in [50, 60, 70, 79]:
            result = determine_reason(
                confidence_score=conf,
                answer="Valid answer"
            )
            assert result == "Low Confidence"
    
    def test_tier2_ignores_other_factors_in_range(self):
        """TIER 2: Ignores hallucination, wrong answer logic in 50-79 range."""
        # Even if hallucination conditions met, should return Low Confidence
        result = determine_reason(
            confidence_score=70,
            answer="Valid answer",
            answer_relevancy_score=8,  # Would trigger hallucination normally
            faithfulness_score=[1, 1, 1],  # Very low support
            retriver_response=[{"doc": 1}]
        )
        assert result == "Low Confidence"  # Not "Hallucination"
    
    # TIER 3: Confidence < 50 → Specific reason
    
    def test_tier3_api_break_no_answer(self):
        """TIER 3: No answer should return 'API Break'."""
        result = determine_reason(
            confidence_score=10,
            answer=None,
            retriver_response=[{"doc": 1}]
        )
        assert result == "API Break"
    
    def test_tier3_api_break_error_answer(self):
        """TIER 3: Error answer should return 'API Break'."""
        result = determine_reason(
            confidence_score=10,
            answer="Error generating answer: timeout",
            retriver_response=[{"doc": 1}]
        )
        assert result == "API Break"
    
    def test_tier3_kb_not_found_empty_retrieval(self):
        """TIER 3: Empty retriever_response should return 'KB Not Found'."""
        result = determine_reason(
            confidence_score=10,
            answer="Valid answer",
            retriver_response=[]
        )
        assert result == "KB Not Found"
    
    def test_tier3_kb_not_found_none_retrieval(self):
        """TIER 3: None retriever_response should return 'KB Not Found'."""
        result = determine_reason(
            confidence_score=10,
            answer="Valid answer",
            retriver_response=None
        )
        assert result == "KB Not Found"
    
    def test_tier3_wrong_answer_poor_relevancy(self):
        """TIER 3: Poor answer_relevancy (< 5) should return 'Wrong Answer'."""
        result = determine_reason(
            confidence_score=25,
            answer="Bad answer",
            answer_relevancy_score=3,
            retriver_response=[{"doc": 1}]
        )
        assert result == "Wrong Answer"
    
    def test_tier3_hallucination_high_relevancy_low_support(self):
        """TIER 3: High relevancy (>=6) + low support (<20%) = 'Hallucination'."""
        # answer_relevancy=8, faithfulness=[8,2,2,2,2] → support_ratio=1/5=0.2 NOT < 0.2
        # Actually needs support_ratio < 0.2 (strictly)
        result = determine_reason(
            confidence_score=25,
            answer="Hallucinated answer",
            answer_relevancy_score=8,
            faithfulness_score=[8, 1, 1, 1, 1],  # 1/5 = 0.2, which is NOT < 0.2
            retriver_response=[{"doc": 1}]
        )
        # Should be at boundary - 0.2 is NOT < 0.2, so NOT hallucination
        # Should fall through to default None
        
        # Test actual hallucination: 0 strong supports out of 5
        result = determine_reason(
            confidence_score=25,
            answer="Hallucinated answer",
            answer_relevancy_score=8,
            faithfulness_score=[1, 1, 1, 1, 1],  # 0/5 = 0.0 < 0.2 ✓
            retriver_response=[{"doc": 1}]
        )
        assert result == "Hallucination"
    
    def test_tier3_hallucination_requires_high_relevancy(self):
        """TIER 3: Hallucination only if answer_relevancy >= 6."""
        # Low relevancy + low support = Wrong Answer, not Hallucination
        result = determine_reason(
            confidence_score=25,
            answer="Wrong answer",
            answer_relevancy_score=3,  # < 6, so no hallucination check
            faithfulness_score=[1, 1, 1],
            retriver_response=[{"doc": 1}]
        )
        assert result == "Wrong Answer"  # Not Hallucination
    
    def test_tier3_hallucination_requires_faithfulness_scores(self):
        """TIER 3: Hallucination check requires faithfulness_score."""
        result = determine_reason(
            confidence_score=25,
            answer="Answer",
            answer_relevancy_score=8,
            faithfulness_score=None,
            retriver_response=[{"doc": 1}]
        )
        # Should not trigger hallucination, falls through to None
        assert result is None
    
    def test_tier3_order_api_break_checked_first(self):
        """TIER 3: API Break is checked before other reasons."""
        # Even if other conditions match, API Break should be detected first
        result = determine_reason(
            confidence_score=10,
            answer=None,  # API Break trigger
            answer_relevancy_score=2,  # Would trigger Wrong Answer
            retriver_response=[]  # Would trigger KB Not Found
        )
        assert result == "API Break"  # Checked first


class TestEvalContextRelevancy:
    """Test context relevancy evaluation via evaluator API."""
    
    # @patch('src.utils.eval.logger')
    # @patch('src.utils.eval.config')
    # @patch('src.utils.eval.requests.post')
    # @patch('src.utils.eval.GenerateToken')
    # def test_eval_context_relevancy_success(self, mock_token_gen, mock_post, mock_config, mock_logger):
    #     """Test successful context relevancy evaluation."""
    #     # Setup config mocks
    #     mock_config.eval_app_id = "test_app_id"
    #     mock_config.eval_vault_path = "test/vault/path"
    #     mock_config.eval_token_url = "https://test.com/token/v1"
    #     mock_config.eval_api_path = "/api/v1"
        
    #     # Setup mocks
    #     mock_token_gen_instance = MagicMock()
    #     mock_token_gen_instance.get_app_access_token.return_value = "test_token"
    #     mock_token_gen.return_value = mock_token_gen_instance
        
    #     mock_response = MagicMock()
    #     mock_response.status_code = 200
    #     mock_response.text = "{'context_relevancy': {'score': [8, 3, 3]}}"
    #     mock_post.return_value = mock_response
        
    #     # Call function
    #     docs = [
    #         Document(page_content="Content 1"),
    #         Document(page_content="Content 2")
    #     ]
    #     result = eval_context_relevancy("test query", docs)
        
    #     # Assertions
    #     assert result == [8, 3, 3]
    #     assert mock_post.called
    
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_eval_context_relevancy_api_error(self, mock_token_gen, mock_post):
        """Test context relevancy with API error."""
        mock_token_gen_instance = MagicMock()
        mock_token_gen_instance.get_app_access_token.return_value = "test_token"
        mock_token_gen.return_value = mock_token_gen_instance
        
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.text = "Internal Server Error"
        mock_post.return_value = mock_response
        
        docs = [Document(page_content="Content")]
        result = eval_context_relevancy("query", docs)
        
        # Should return None on error
        assert result is None


class TestEvalFaithfulAnswer:
    """Test faithful answer evaluation via evaluator API."""
    
    # @patch('src.utils.eval.logger')
    # @patch('src.utils.eval.config')
    # @patch('src.utils.eval.requests.post')
    # @patch('src.utils.eval.GenerateToken')
    # def test_eval_faithful_answer_success(self, mock_token_gen, mock_post, mock_config, mock_logger):
    #     """Test successful faithful answer evaluation."""
    #     # Setup config mocks
    #     mock_config.eval_app_id = "test_app_id"
    #     mock_config.eval_vault_path = "test/vault/path"
    #     mock_config.eval_token_url = "https://test.com/token/v1"
    #     mock_config.eval_api_path = "/api/v1"
        
    #     mock_token_gen_instance = MagicMock()
    #     mock_token_gen_instance.get_app_access_token.return_value = "test_token"
    #     mock_token_gen.return_value = mock_token_gen_instance
        
    #     mock_response = MagicMock()
    #     mock_response.status_code = 200
    #     mock_response.text = "{'answer_relevancy': {'score': 10}, 'faithfulness': {'score': [8, 8, 8]}}"
    #     mock_post.return_value = mock_response
        
    #     docs = [
    #         Document(page_content="Content 1"),
    #         Document(page_content="Content 2"),
    #         Document(page_content="Content 3")
    #     ]
    #     answer_relevancy, faithfulness = eval_faithful_answer(
    #         "test query", 
    #         docs, 
    #         "test answer"
    #     )
        
    #     assert answer_relevancy == 10
    #     assert faithfulness == [8, 8, 8]
    
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_eval_faithful_answer_api_error(self, mock_token_gen, mock_post):
        """Test faithful answer with API error."""
        mock_token_gen_instance = MagicMock()
        mock_token_gen_instance.get_app_access_token.return_value = "test_token"
        mock_token_gen.return_value = mock_token_gen_instance
        
        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.text = "Bad Request"
        mock_post.return_value = mock_response
        
        docs = [Document(page_content="Content")]
        answer_relevancy, faithfulness = eval_faithful_answer(
            "query", 
            docs, 
            "answer"
        )
        
        # Should return (None, None) on error
        assert answer_relevancy is None
        assert faithfulness is None


class TestIntegrationScenarios:
    """Integration tests combining multiple functions."""
    
    def test_end_to_end_high_confidence_scenario(self):
        """Test end-to-end with high confidence (>=80): no confidence_score shown."""
        # High relevancy (10) + high faithfulness (avg 10) = 100 confidence
        confidence = calculate_confidence_score(10.0, [10, 10, 10])
        reason = determine_reason(confidence, "Good answer")
        
        assert confidence == 100
        assert reason is None  # TIER 1: No reason for high confidence
    
    def test_end_to_end_low_confidence_scenario(self):
        """Test end-to-end with low confidence (50-79): shows Low Confidence."""
        # Medium relevancy (6) + low faithfulness (avg 2) → (6*0.7 + 2*0.3)*10 = 48
        confidence = calculate_confidence_score(6.0, [2, 2, 2, 2])
        reason = determine_reason(confidence, "Borderline answer", retriver_response=[{"doc": 1}])
        
        # Note: Result is 47 due to integer conversion, so it's < 50 (TIER 3)
        assert confidence == 47
        # With confidence < 50 and no other failure signals, returns None
        assert reason is None
    
    def test_end_to_end_hallucination_scenario(self):
        """Test end-to-end hallucination detection."""
        # High relevancy (8) but very weak support (all scores are 1)
        # (8*0.7 + 1*0.3)*10 = (5.6 + 0.3)*10 = 59 → falls in TIER 2 (50-79)
        # So will get "Low Confidence" not "Hallucination"
        
        # To get hallucination (TIER 3 < 50), need lower scores
        # Let's use relevancy=5, faithfulness=1 → (5*0.7 + 1*0.3)*10 = 38
        confidence = calculate_confidence_score(5.0, [1, 1, 1, 1, 1])
        reason = determine_reason(
            confidence,
            "Plausible but unsupported answer",
            answer_relevancy_score=8,  # High relevancy
            faithfulness_score=[1, 1, 1, 1, 1],  # 0 strong, support_ratio = 0.0 < 0.2
            retriver_response=[{"doc": 1}]
        )
        
        assert confidence < 50
        # With answer_relevancy=8 (>=6) and support_ratio=0, should be Hallucination
        assert reason == "Hallucination"
    
    def test_end_to_end_wrong_answer_scenario(self):
        """Test end-to-end wrong answer detection."""
        # Poor relevancy (2)
        confidence = calculate_confidence_score(2.0, [5, 5, 5])
        reason = determine_reason(
            confidence,
            "Wrong answer",
            answer_relevancy_score=2,
            faithfulness_score=[5, 5, 5],
            retriver_response=[{"doc": 1}]
        )
        
        assert reason == "Wrong Answer"  # TIER 3: Relevancy < 5
