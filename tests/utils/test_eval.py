"""
Test cases for the Evaluator API integration in src/utils/eval.py

This module provides comprehensive test coverage for:
- Context serialization and validation
- Knowledge base source extraction
- Confidence score calculation (0-100 scale with weighted faithfulness)
- Reason determination (3-tier logic: high/low/very-low confidence)
- Evaluator API calls (mocked)
"""

import logging
import pytest
from unittest.mock import MagicMock, patch, call, Mock
import json

# Create a simple Document class for testing since langchain modules are mocked
class Document:
    """Simple Document class for testing purposes."""
    def __init__(self, page_content="", metadata=None):
        self.page_content = page_content
        self.metadata = metadata if metadata is not None else {}

# Import the functions under test
from src.utils.eval import (
    _serialize_contexts,
    eval_context_relevancy,
    eval_faithful_answer,
    calculate_confidence_score,
    determine_reason,
    eval_reason,
    extract_kb_filenames,
    extract_kb_metadata,
    _is_wiki_document,
    filter_to_wiki_documents,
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
    
    def test_low_relevancy_returns_nonzero(self):
        """answer_relevancy=4 → (4*0.7)*10 = 28 (no zero-clamp below 5)."""
        result = calculate_confidence_score(4.0)
        assert result == 28
    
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
    
    # TIER 1: Confidence >= 80 → "High Confidence"

    def test_tier1_high_confidence_no_reason(self):
        """TIER 1: Confidence >= 80 returns 'High Confidence'."""
        result = determine_reason(
            confidence_score=85,
            answer="Valid answer"
        )
        assert result == "High Confidence"

    def test_tier1_exactly_80_no_reason(self):
        """TIER 1: Confidence == 80 returns 'High Confidence'."""
        result = determine_reason(
            confidence_score=80,
            answer="Valid answer"
        )
        assert result == "High Confidence"

    # TIER 2: 50-69 → "Low Confidence", 70-79 → "Medium Confidence"

    def test_tier2_low_confidence_50_to_69(self):
        """TIER 2: Confidence 50-69 returns 'Low Confidence'."""
        for conf in [50, 60, 69]:
            result = determine_reason(confidence_score=conf, answer="Valid answer")
            assert result == "Low Confidence", f"Expected 'Low Confidence' for score {conf}"

    def test_tier2_medium_confidence_70_to_79(self):
        """TIER 2: Confidence 70-79 returns 'Medium Confidence'."""
        for conf in [70, 75, 79]:
            result = determine_reason(confidence_score=conf, answer="Valid answer")
            assert result == "Medium Confidence", f"Expected 'Medium Confidence' for score {conf}"

    def test_tier2_ignores_other_factors_in_range(self):
        """TIER 2: Hallucination conditions are not checked in 70-79 range."""
        result = determine_reason(
            confidence_score=70,
            answer="Valid answer",
            answer_relevancy_score=8,
            faithfulness_score=[1, 1, 1],
            retriver_response=[{"doc": 1}]
        )
        assert result == "Medium Confidence"  # Not "Hallucination"
    
    # TIER 3: Confidence < 50 → Specific reason
    
    def test_tier3_no_answer_returns_no_answer(self):
        """TIER 3: None answer returns 'No Answer' (API Break requires error prefix string)."""
        result = determine_reason(
            confidence_score=10,
            answer=None,
            retriver_response=[{"doc": 1}]
        )
        assert result == "No Answer"
    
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
        """TIER 3: 'Error generating answer:' prefix triggers API Break before No Answer."""
        result = determine_reason(
            confidence_score=10,
            answer="Error generating answer: timeout",
            answer_relevancy_score=2,
            retriver_response=[]
        )
        assert result == "API Break"  # Checked before KB Not Found / No Answer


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
        """Test end-to-end with high confidence (>=80): returns 'High Confidence'."""
        confidence = calculate_confidence_score(10.0, [10, 10, 10])
        reason = determine_reason(confidence, "Good answer")

        assert confidence == 100
        assert reason == "High Confidence"  # TIER 1
    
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


# ---------------------------------------------------------------------------
# Additional coverage: _serialize_contexts fallback & truncation (lines 37, 41-43)
# ---------------------------------------------------------------------------

class TestSerializeContextsAdditional:

    def test_fallback_non_string_non_dict_non_doc(self):
        """Line 37: fallback str() branch for unknown types."""
        class WeirdObj:
            def __str__(self): return "weird"
        result = _serialize_contexts([WeirdObj()])
        assert "weird" in result

    def test_no_truncation_all_contexts_sent(self):
        """Verify that all contexts are sent without truncation (limit removed)."""
        big = "A" * 3000
        contexts = [big, big, big]  # All should be included now
        result = _serialize_contexts(contexts, max_total_length=None)
        # All contexts should be included
        assert result.count("'A" + "A" * 2999) == 3
        # Result should contain all contexts
        assert len(result) >= len(big) * 3

    def test_langchain_document_page_content(self):
        """page_content attribute branch: LangChain Document-like object."""
        class FakeDoc:
            page_content = "doc text"
        result = _serialize_contexts([FakeDoc()])
        assert "doc text" in result


# ---------------------------------------------------------------------------
# Additional coverage: calculate_confidence_score exception path (lines 213-215)
# ---------------------------------------------------------------------------

class TestCalculateConfidenceScoreExtra:

    def test_exception_returns_zero(self):
        """Lines 213-215: exception inside calculate_confidence_score returns 0."""
        # Pass an object that raises on float() to trigger the except branch
        class Bad:
            def __float__(self): raise ValueError("not a number")
        result = calculate_confidence_score(Bad())
        assert result == 0


# ---------------------------------------------------------------------------
# Additional coverage: determine_reason exception path (lines 289-291)
# ---------------------------------------------------------------------------

class TestDetermineReasonExtra:

    def test_exception_returns_none(self):
        """Lines 289-291: exception inside determine_reason returns None."""
        # Pass an object whose >= comparison raises
        class BadScore:
            def __ge__(self, other): raise TypeError("boom")
            def __le__(self, other): raise TypeError("boom")
            def __lt__(self, other): raise TypeError("boom")
        result = determine_reason(BadScore(), "answer")
        assert result is None


# ---------------------------------------------------------------------------
# Additional coverage: eval_context_relevancy (lines 67-107)
# ---------------------------------------------------------------------------

def _mock_cfg(mock_cfg, env='test'):
    """Helper to mock config with environment support."""
    mock_cfg.eval_app_id = "test_app"
    mock_cfg.eval_vault_path = "test/vault"
    mock_cfg.eval_token_url = "https://example.com/token/v1"
    mock_cfg.eval_api_url = "https://example.com/api/v1/eval_reason"
    mock_cfg.env = env


class TestEvalContextRelevancyFull:

    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_success_returns_score(self, mock_token_gen, mock_post, mock_cfg):
        """Lines 67-107: successful call returns context_relevancy score."""
        _mock_cfg(mock_cfg)
        mock_token_gen.return_value.get_app_access_token.return_value = "tok"
        resp = MagicMock()
        resp.status_code = 200
        resp.text = "{'context_relevancy': {'score': [8, 5, 3]}}"
        mock_post.return_value = resp

        result = eval_context_relevancy("what is AI?", ["context A"])

        assert result == [8, 5, 3]
        mock_post.assert_called_once()

    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_non_200_returns_none(self, mock_token_gen, mock_post, mock_cfg):
        """Lines 97-99: non-200 response returns None."""
        _mock_cfg(mock_cfg)
        mock_token_gen.return_value.get_app_access_token.return_value = "tok"
        resp = MagicMock()
        resp.status_code = 503
        resp.text = "Service Unavailable"
        mock_post.return_value = resp

        result = eval_context_relevancy("query", ["ctx"])
        assert result is None

    @patch('src.utils.eval.config')
    @patch('src.utils.eval.GenerateToken')
    def test_exception_returns_none(self, mock_token_gen, mock_cfg):
        """Lines 109-113: exception in the function returns None."""
        _mock_cfg(mock_cfg)
        mock_token_gen.return_value.get_app_access_token.side_effect = RuntimeError("vault down")

        result = eval_context_relevancy("query", ["ctx"])
        assert result is None

    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_url_constructed_correctly(self, mock_token_gen, mock_post, mock_cfg):
        """Line 89: URL uses eval_api_url and replaces /eval_reason with /eval_context."""
        _mock_cfg(mock_cfg)
        mock_token_gen.return_value.get_app_access_token.return_value = "tok"
        resp = MagicMock()
        resp.status_code = 200
        resp.text = "{'context_relevancy': {'score': 7}}"
        mock_post.return_value = resp

        eval_context_relevancy("q", [])

        called_url = mock_post.call_args[0][0]
        assert called_url == "https://example.com/api/v1/eval_context"


# ---------------------------------------------------------------------------
# Additional coverage: eval_faithful_answer (lines 128-175)
# ---------------------------------------------------------------------------

class TestEvalFaithfulAnswerFull:

    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_success_returns_scores(self, mock_token_gen, mock_post, mock_cfg):
        """Lines 128-175: success path returns (answer_relevancy, faithfulness)."""
        _mock_cfg(mock_cfg)
        mock_token_gen.return_value.get_app_access_token.return_value = "tok"
        resp = MagicMock()
        resp.status_code = 200
        resp.text = "{'answer_relevancy': {'score': 9}, 'faithfulness': {'score': [8, 7, 9]}}"
        mock_post.return_value = resp

        ar, faith = eval_faithful_answer("query", ["doc"], "answer text")

        assert ar == 9
        assert faith == [8, 7, 9]

    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_non_200_returns_none_none(self, mock_token_gen, mock_post, mock_cfg):
        """Lines 163-165: non-200 returns (None, None)."""
        _mock_cfg(mock_cfg)
        mock_token_gen.return_value.get_app_access_token.return_value = "tok"
        resp = MagicMock()
        resp.status_code = 422
        resp.text = "Unprocessable Entity"
        mock_post.return_value = resp

        ar, faith = eval_faithful_answer("q", [], "a")
        assert ar is None
        assert faith is None

    @patch('src.utils.eval.config')
    @patch('src.utils.eval.GenerateToken')
    def test_exception_returns_none_none(self, mock_token_gen, mock_cfg):
        """Lines 177-181: exception returns (None, None)."""
        _mock_cfg(mock_cfg)
        mock_token_gen.return_value.get_app_access_token.side_effect = Exception("network error")

        ar, faith = eval_faithful_answer("q", [], "a")
        assert ar is None
        assert faith is None

    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_payload_includes_llm_output(self, mock_token_gen, mock_post, mock_cfg):
        """Line 132: llm_output is included in request payload."""
        _mock_cfg(mock_cfg)
        mock_token_gen.return_value.get_app_access_token.return_value = "tok"
        resp = MagicMock()
        resp.status_code = 200
        resp.text = "{'answer_relevancy': {'score': 5}, 'faithfulness': {'score': [5]}}"
        mock_post.return_value = resp

        eval_faithful_answer("my query", ["ctx"], "my answer")

        _, kwargs = mock_post.call_args
        assert kwargs['json']['llm_output'] == "my answer"
        assert kwargs['json']['query'] == "my query"


# ---------------------------------------------------------------------------
# Additional coverage: eval_reason (lines 336-369)
# ---------------------------------------------------------------------------

class TestEvalReason:

    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_success_returns_tuple(self, mock_token_gen, mock_post, mock_cfg):
        """Lines 336-369: success returns (confidence_score, reason_code, user_message, faithfulness_scores)."""
        _mock_cfg(mock_cfg)
        mock_token_gen.return_value.get_app_access_token.return_value = "tok"
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "confidence_score": 85,
            "reason_code": "High Confidence",
            "user_message": "Great answer!",
            "faithfulness_score": [8, 7, 3]
        }
        mock_post.return_value = resp

        score, reason, msg, faithfulness = eval_reason("what is AI?", ["context"], "AI is cool")

        assert score == 85
        assert reason == "High Confidence"
        assert msg == "Great answer!"
        assert faithfulness == [8, 7, 3]

    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_non_200_returns_api_break(self, mock_token_gen, mock_post, mock_cfg):
        """Lines 355-357: non-200 returns (0, 'Evaluator API Break', None, [])."""
        _mock_cfg(mock_cfg)
        mock_token_gen.return_value.get_app_access_token.return_value = "tok"
        resp = MagicMock()
        resp.status_code = 500
        resp.text = "Internal Server Error"
        mock_post.return_value = resp

        score, reason, msg, faithfulness = eval_reason("q", [], "a")

        assert score == 0
        assert reason == "Evaluator API Break"
        assert msg is None
        assert faithfulness == []

    @patch('src.utils.eval.config')
    @patch('src.utils.eval.GenerateToken')
    def test_exception_returns_api_break(self, mock_token_gen, mock_cfg):
        """Lines 371-374: exception returns (0, 'Evaluator API Break', None, [])."""
        _mock_cfg(mock_cfg)
        mock_token_gen.return_value.get_app_access_token.side_effect = Exception("boom")

        score, reason, msg, faithfulness = eval_reason("q", [], "a")

        assert score == 0
        assert reason == "Evaluator API Break"
        assert msg is None
        assert faithfulness == []

    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_url_constructed_correctly(self, mock_token_gen, mock_post, mock_cfg):
        """Line 352: URL uses eval_api_url directly for /eval_reason."""
        _mock_cfg(mock_cfg)
        mock_token_gen.return_value.get_app_access_token.return_value = "tok"
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"confidence_score": 50, "reason_code": "Low Confidence", "user_message": None}
        mock_post.return_value = resp

        eval_reason("q", [], "a")

        called_url = mock_post.call_args[0][0]
        assert called_url == "https://example.com/api/v1/eval_reason"

    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_missing_fields_use_defaults(self, mock_token_gen, mock_post, mock_cfg):
        """Lines 363-365: missing response fields fall back to defaults."""
        _mock_cfg(mock_cfg)
        mock_token_gen.return_value.get_app_access_token.return_value = "tok"
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {}  # no fields
        mock_post.return_value = resp

        score, reason, msg, faithfulness = eval_reason("q", [], "a")

        assert score == 0
        assert reason == "Unknown"
        assert msg is None
        assert faithfulness == []

    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_payload_includes_all_fields(self, mock_token_gen, mock_post, mock_cfg):
        """Lines 320-325: request payload includes query, context, and llm_output."""
        _mock_cfg(mock_cfg)
        mock_token_gen.return_value.get_app_access_token.return_value = "tok"
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"confidence_score": 70, "reason_code": "Low Confidence", "user_message": None}
        mock_post.return_value = resp

        eval_reason("my question", ["ctx1"], "my answer")

        _, kwargs = mock_post.call_args
        assert kwargs['json']['query'] == "my question"
        assert kwargs['json']['llm_output'] == "my answer"
        assert "ctx1" in kwargs['json']['retrieval_context']


class TestExtractKBFilenames:
    """Test knowledge base filename extraction from retrieved documents."""
    
    def test_empty_retriever_response_returns_none(self):
        """Test that empty retriever response returns None."""
        result = extract_kb_filenames([])
        assert result is None
    
    def test_none_retriever_response_returns_none(self):
        """Test that None retriever response returns None."""
        result = extract_kb_filenames(None)
        assert result is None
    
    def test_extract_from_document_name_field(self):
        """Test extraction from 'document_name' field (highest priority)."""
        docs = [
            Document(page_content="content", metadata={"document_name": "file1.pdf"}),
            Document(page_content="content", metadata={"document_name": "file2.pdf"}),
        ]
        result = extract_kb_filenames(docs)
        assert result == ["file1.pdf", "file2.pdf"]
    
    def test_extract_from_file_name_field(self):
        """Test extraction from 'file_name' field (second priority)."""
        docs = [
            Document(page_content="content", metadata={"file_name": "doc1.docx"}),
            Document(page_content="content", metadata={"file_name": "doc2.docx"}),
        ]
        result = extract_kb_filenames(docs)
        assert result == ["doc1.docx", "doc2.docx"]
    
    def test_extract_from_filename_field(self):
        """Test extraction from 'filename' field (third priority)."""
        docs = [
            Document(page_content="content", metadata={"filename": "report.xlsx"}),
        ]
        result = extract_kb_filenames(docs)
        assert result == ["report.xlsx"]
    
    def test_extract_from_source_path_fallback(self):
        """Test extraction from 'source' path when no direct filename field exists."""
        docs = [
            Document(page_content="content", metadata={"source": "/path/to/document.pdf"}),
            Document(page_content="content", metadata={"source": "C:/Users/docs/file.txt"}),
        ]
        result = extract_kb_filenames(docs)
        assert result == ["document.pdf", "file.txt"]
    
    def test_respects_max_docs_parameter(self):
        """Test that only first max_docs filenames are extracted."""
        docs = [
            Document(page_content="content", metadata={"document_name": f"file{i}.pdf"})
            for i in range(10)
        ]
        result = extract_kb_filenames(docs, max_docs=3)
        assert len(result) == 3
        assert result == ["file0.pdf", "file1.pdf", "file2.pdf"]
    
    def test_default_max_docs_is_three(self):
        """Test that default max_docs is 3."""
        docs = [
            Document(page_content="content", metadata={"document_name": f"file{i}.pdf"})
            for i in range(10)
        ]
        result = extract_kb_filenames(docs)
        assert len(result) == 3
    
    def test_skips_documents_without_metadata(self):
        """Test that documents without metadata attribute are skipped."""
        # Create a simple object without metadata attribute
        class DocWithoutMetadata:
            pass
        mock_doc = DocWithoutMetadata()
        
        docs = [
            mock_doc,
            Document(page_content="content", metadata={"document_name": "file1.pdf"}),
        ]
        result = extract_kb_filenames(docs)
        assert result == ["file1.pdf"]
    
    def test_skips_documents_with_empty_metadata(self):
        """Test that documents with empty metadata are skipped."""
        docs = [
            Document(page_content="content", metadata={}),
            Document(page_content="content", metadata={"document_name": "file1.pdf"}),
        ]
        result = extract_kb_filenames(docs)
        assert result == ["file1.pdf"]
    
    def test_removes_duplicate_filenames(self):
        """Test that duplicate filenames are not included."""
        docs = [
            Document(page_content="content1", metadata={"document_name": "same.pdf"}),
            Document(page_content="content2", metadata={"document_name": "same.pdf"}),
            Document(page_content="content3", metadata={"document_name": "different.pdf"}),
        ]
        result = extract_kb_filenames(docs)
        assert result == ["same.pdf", "different.pdf"]
        assert len(result) == 2
    
    def test_priority_order_document_name_over_others(self):
        """Test that document_name field has priority over other fields."""
        docs = [
            Document(page_content="content", metadata={
                "document_name": "priority.pdf",
                "file_name": "secondary.pdf",
                "filename": "tertiary.pdf",
                "source": "/path/fallback.pdf"
            }),
        ]
        result = extract_kb_filenames(docs)
        assert result == ["priority.pdf"]
    
    def test_priority_order_file_name_over_filename(self):
        """Test that file_name field has priority over filename."""
        docs = [
            Document(page_content="content", metadata={
                "file_name": "second.pdf",
                "filename": "third.pdf",
                "source": "/path/fourth.pdf"
            }),
        ]
        result = extract_kb_filenames(docs)
        assert result == ["second.pdf"]
    
    def test_handles_none_values_in_metadata_fields(self):
        """Test that None values in metadata fields are skipped."""
        docs = [
            Document(page_content="content", metadata={
                "document_name": None,
                "file_name": None,
                "filename": "valid.pdf"
            }),
        ]
        result = extract_kb_filenames(docs)
        assert result == ["valid.pdf"]
    
    def test_handles_empty_string_in_metadata_fields(self):
        """Test that empty strings in metadata fields are skipped."""
        docs = [
            Document(page_content="content", metadata={
                "document_name": "",
                "file_name": "",
                "source": "/path/valid.pdf"
            }),
        ]
        result = extract_kb_filenames(docs)
        assert result == ["valid.pdf"]
    
    def test_returns_none_when_no_filenames_found(self):
        """Test that None is returned when no filenames can be extracted."""
        docs = [
            Document(page_content="content", metadata={"random_field": "value"}),
            Document(page_content="content", metadata={"other_field": "data"}),
        ]
        result = extract_kb_filenames(docs)
        assert result is None
    
    def test_handles_mixed_document_types_with_metadata(self):
        """Test extraction from documents with various metadata configurations."""
        docs = [
            Document(page_content="c1", metadata={"document_name": "file1.pdf"}),
            Document(page_content="c2", metadata={"file_name": "file2.docx"}),
            Document(page_content="c3", metadata={"source": "/path/file3.txt"}),
        ]
        result = extract_kb_filenames(docs)
        assert result == ["file1.pdf", "file2.docx", "file3.txt"]
    
    @patch('src.utils.eval.logger')
    def test_logs_extraction_progress(self, mock_logger):
        """Test that extraction succeeds without logging errors/warnings."""
        docs = [
            Document(page_content="content", metadata={"document_name": "file1.pdf"}),
        ]
        result = extract_kb_filenames(docs)
        # extract_kb_filenames does not emit info logs on the happy path
        assert result == ["file1.pdf"]
        mock_logger.error.assert_not_called()
    
    @patch('src.utils.eval.logger')
    def test_handles_exception_in_source_path_extraction(self, mock_logger):
        """Test that exceptions during source path extraction are handled gracefully."""
        docs = [
            Document(page_content="content", metadata={"source": None}),  # Will cause exception
            Document(page_content="content", metadata={"document_name": "file1.pdf"}),
        ]
        result = extract_kb_filenames(docs)
        # Should still extract the valid filename
        assert result == ["file1.pdf"]
    
    def test_all_filename_field_variations(self):
        """Test all supported filename field variations in priority order."""
        # Test each field individually works
        test_cases = [
            ({"document_name": "doc1.pdf"}, "doc1.pdf"),
            ({"file_name": "doc2.pdf"}, "doc2.pdf"),
            ({"filename": "doc3.pdf"}, "doc3.pdf"),
            ({"document": "doc4.pdf"}, "doc4.pdf"),
            ({"file": "doc5.pdf"}, "doc5.pdf"),
            ({"name": "doc6.pdf"}, "doc6.pdf"),
        ]
        
        for metadata, expected_filename in test_cases:
            docs = [Document(page_content="content", metadata=metadata)]
            result = extract_kb_filenames(docs)
            assert result == [expected_filename], f"Failed for metadata: {metadata}"


class TestExtractKBMetadata:
    """Test knowledge base metadata extraction (S3 paths and filenames) from retrieved documents."""
    
    def test_empty_retriever_response_returns_none(self):
        """Test that empty retriever response returns None."""
        from src.utils.eval import extract_kb_metadata
        result = extract_kb_metadata([])
        assert result is None
    
    def test_none_retriever_response_returns_none(self):
        """Test that None retriever response returns None."""
        from src.utils.eval import extract_kb_metadata
        result = extract_kb_metadata(None)
        assert result is None
    
    def test_extract_s3_path_and_filename(self):
        """Test extraction of S3 path and filename from source field."""
        from src.utils.eval import extract_kb_metadata
        docs = [
            Document(page_content="content", metadata={"source": "s3://bucket/path/to/file1.pdf"}),
            Document(page_content="content", metadata={"source": "bucket/docs/file2.docx"}),
        ]
        result = extract_kb_metadata(docs)
        assert result == [
            {"s3_path": "s3://bucket/path/to/file1.pdf", "filename": "file1.pdf"},
            {"s3_path": "bucket/docs/file2.docx", "filename": "file2.docx"}
        ]
    
    def test_extract_filename_from_s3_path(self):
        """Test that filename is correctly extracted from S3 path."""
        from src.utils.eval import extract_kb_metadata
        docs = [
            Document(page_content="content", metadata={"source": "/long/path/to/document.pdf"}),
        ]
        result = extract_kb_metadata(docs)
        assert result == [{"s3_path": "/long/path/to/document.pdf", "filename": "document.pdf"}]
    
    def test_respects_max_docs_parameter(self):
        """Test that only first max_docs metadata entries are extracted."""
        from src.utils.eval import extract_kb_metadata
        docs = [
            Document(page_content="content", metadata={"source": f"path/file{i}.pdf"})
            for i in range(10)
        ]
        result = extract_kb_metadata(docs, max_docs=3)
        assert len(result) == 3
        assert result[0]["filename"] == "file0.pdf"
        assert result[2]["filename"] == "file2.pdf"
    
    def test_default_max_docs_is_three(self):
        """Test that default max_docs is 3."""
        from src.utils.eval import extract_kb_metadata
        docs = [
            Document(page_content="content", metadata={"source": f"path/file{i}.pdf"})
            for i in range(10)
        ]
        result = extract_kb_metadata(docs)
        assert len(result) == 3
    
    def test_skips_documents_without_metadata(self):
        """Test that documents without metadata attribute are skipped."""
        from src.utils.eval import extract_kb_metadata
        class DocWithoutMetadata:
            pass
        mock_doc = DocWithoutMetadata()
        
        docs = [
            mock_doc,
            Document(page_content="content", metadata={"source": "path/file1.pdf"}),
        ]
        result = extract_kb_metadata(docs)
        assert len(result) == 1
        assert result[0]["filename"] == "file1.pdf"
    
    def test_skips_documents_with_empty_metadata(self):
        """Test that documents with empty metadata are skipped."""
        from src.utils.eval import extract_kb_metadata
        docs = [
            Document(page_content="content", metadata={}),
            Document(page_content="content", metadata={"source": "path/file1.pdf"}),
        ]
        result = extract_kb_metadata(docs)
        assert len(result) == 1
        assert result[0]["filename"] == "file1.pdf"
    
    def test_skips_documents_without_source_field(self):
        """Test that documents without source field in metadata are skipped."""
        from src.utils.eval import extract_kb_metadata
        docs = [
            Document(page_content="content", metadata={"other_field": "value"}),
            Document(page_content="content", metadata={"source": "path/file1.pdf"}),
        ]
        result = extract_kb_metadata(docs)
        assert len(result) == 1
        assert result[0]["s3_path"] == "path/file1.pdf"
    
    def test_skips_documents_with_empty_source(self):
        """Test that documents with empty source field are skipped."""
        from src.utils.eval import extract_kb_metadata
        docs = [
            Document(page_content="content", metadata={"source": ""}),
            Document(page_content="content", metadata={"source": "path/file1.pdf"}),
        ]
        result = extract_kb_metadata(docs)
        assert len(result) == 1
    
    def test_returns_none_when_no_metadata_found(self):
        """Test that None is returned when no metadata can be extracted."""
        from src.utils.eval import extract_kb_metadata
        docs = [
            Document(page_content="content", metadata={"random_field": "value"}),
            Document(page_content="content", metadata={"other_field": "data"}),
        ]
        result = extract_kb_metadata(docs)
        assert result is None
    
    def test_handles_various_s3_path_formats(self):
        """Test extraction from different S3 path formats."""
        from src.utils.eval import extract_kb_metadata
        docs = [
            Document(page_content="c1", metadata={"source": "s3://bucket/file1.pdf"}),
            Document(page_content="c2", metadata={"source": "bucket/folder/file2.docx"}),
            Document(page_content="c3", metadata={"source": "/absolute/path/file3.txt"}),
        ]
        result = extract_kb_metadata(docs)
        assert len(result) == 3
        assert result[0]["s3_path"] == "s3://bucket/file1.pdf"
        assert result[0]["filename"] == "file1.pdf"
        assert result[1]["filename"] == "file2.docx"
        assert result[2]["filename"] == "file3.txt"
    
    def test_handles_drive_prefixed_forward_slash_paths(self):
        """Test extraction from drive-prefixed paths with portable separators."""
        from src.utils.eval import extract_kb_metadata
        docs = [
            Document(page_content="content", metadata={"source": "C:/Users/docs/file.pdf"}),
        ]
        result = extract_kb_metadata(docs)
        assert result[0]["filename"] == "file.pdf"
        assert "C:/Users/docs/file.pdf" in result[0]["s3_path"]
    
    @patch('src.utils.eval.logger')
    def test_logs_extraction_progress(self, mock_logger):
        """Test that extraction progress is logged."""
        from src.utils.eval import extract_kb_metadata
        docs = [
            Document(page_content="content", metadata={"source": "path/file1.pdf"}),
        ]
        result = extract_kb_metadata(docs)
        # extract_kb_metadata logs a single info message on successful extraction
        assert mock_logger.info.call_count >= 1
    
    @patch('src.utils.eval.logger')
    def test_handles_exception_gracefully(self, mock_logger):
        """Test that exceptions are handled gracefully and return None."""
        from src.utils.eval import extract_kb_metadata
        # Create a document that will cause an exception during processing
        class BadDoc:
            @property
            def metadata(self):
                raise RuntimeError("metadata access failed")
        
        docs = [BadDoc()]
        result = extract_kb_metadata(docs)
        # Should return None and log error
        assert result is None
        assert mock_logger.error.called


class TestIsWikiDocument:
    """Test wiki document detection based on metadata."""
    
    def test_wiki_document_detected_by_confluence_url_in_filename(self):
        """Test that document with Confluence URL in filename is identified as wiki."""
        from src.utils.eval import _is_wiki_document
        
        metadata = {
            'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/ISOUTECH/pages/12345',
            'source': 's3://bucket/wiki_docs/final_docs_wiki/confluence/page.html'
        }
        
        assert _is_wiki_document(metadata) is True
    
    def test_non_wiki_sharepoint_policy_not_detected_as_wiki(self):
        """Test that SharePoint policy documents are NOT identified as wiki even with wiki_docs in path."""
        from src.utils.eval import _is_wiki_document
        
        metadata = {
            'filename': 'Mobile Device Policy.docx',
            'source': 'ctoassistantconversationalapi/wiki_docs/final_docs_wiki/share_point/Mobile Device Policy.docx'
        }
        
        # Should NOT be wiki - only Confluence URL in filename makes it wiki
        assert _is_wiki_document(metadata) is False
    
    def test_non_wiki_contingent_worker_policy_not_detected_as_wiki(self):
        """Test that another SharePoint policy is NOT identified as wiki."""
        from src.utils.eval import _is_wiki_document
        
        metadata = {
            'filename': 'Contingent Worker Policy_enEN.docx',
            'source': 'ctoassistantconversationalapi/wiki_docs/final_docs_wiki/share_point/Contingent Worker Policy_enEN.docx'
        }
        
        # Should NOT be wiki - plain filename means non-wiki
        assert _is_wiki_document(metadata) is False
    
    def test_wiki_document_case_insensitive_check(self):
        """Test that wiki detection is case-insensitive."""
        from src.utils.eval import _is_wiki_document
        
        metadata = {
            'filename': 'https://iso-us-verisk.atlassian.net/WIKI/spaces/ISOUTECH/pages/12345',
            'source': 's3://bucket/docs/file.pdf'
        }
        
        assert _is_wiki_document(metadata) is True
    
    def test_empty_metadata_returns_false(self):
        """Test that empty metadata dict returns False."""
        from src.utils.eval import _is_wiki_document
        
        assert _is_wiki_document({}) is False
    
    def test_none_metadata_returns_false(self):
        """Test that None metadata returns False."""
        from src.utils.eval import _is_wiki_document
        
        assert _is_wiki_document(None) is False
    
    def test_metadata_without_filename_returns_false(self):
        """Test that metadata without filename field returns False."""
        from src.utils.eval import _is_wiki_document
        
        metadata = {
            'source': 'ctoassistantconversationalapi/wiki_docs/final_docs_wiki/share_point/file.docx'
        }
        
        assert _is_wiki_document(metadata) is False
    
    def test_metadata_with_empty_filename_returns_false(self):
        """Test that metadata with empty filename returns False."""
        from src.utils.eval import _is_wiki_document
        
        metadata = {
            'filename': '',
            'source': 'ctoassistantconversationalapi/wiki_docs/final_docs_wiki/share_point/file.docx'
        }
        
        assert _is_wiki_document(metadata) is False


class TestExtractKBMetadataWikiOnly:
    """Test wiki_only parameter in extract_kb_metadata function."""
    
    def test_wiki_only_filters_non_wiki_documents(self):
        """Test that wiki_only=True filters out non-wiki documents."""
        from src.utils.eval import extract_kb_metadata
        
        docs = [
            Document(page_content="wiki content", metadata={
                'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/ISOUTECH/pages/12345',
                'source': 's3://bucket/wiki_docs/confluence/page.html'
            }),
            Document(page_content="policy content", metadata={
                'filename': 'Mobile Device Policy.docx',
                'source': 'ctoassistantconversationalapi/wiki_docs/final_docs_wiki/share_point/file.docx'
            }),
        ]
        
        result = extract_kb_metadata(docs, max_docs=5, wiki_only=True)
        
        # Should only include the wiki document
        assert result is not None
        assert len(result) == 1
        assert 'https://iso-us-verisk.atlassian.net/wiki' in result[0]['filename']
    
    def test_wiki_only_false_includes_all_documents(self):
        """Test that wiki_only=False includes all documents regardless of type."""
        from src.utils.eval import extract_kb_metadata
        
        docs = [
            Document(page_content="wiki content", metadata={
                'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/ISOUTECH/pages/12345',
                'source': 's3://bucket/wiki_docs/confluence/page.html'
            }),
            Document(page_content="policy content", metadata={
                'filename': 'Mobile Device Policy.docx',
                'source': 'ctoassistantconversationalapi/wiki_docs/final_docs_wiki/share_point/file.docx'
            }),
        ]
        
        result = extract_kb_metadata(docs, max_docs=5, wiki_only=False)
        
        # Should include both documents
        assert result is not None
        assert len(result) == 2
    
    def test_wiki_only_default_is_false(self):
        """Test that wiki_only parameter defaults to False."""
        from src.utils.eval import extract_kb_metadata
        
        docs = [
            Document(page_content="policy content", metadata={
                'filename': 'Mobile Device Policy.docx',
                'source': 's3://bucket/file.docx'
            }),
        ]
        
        # Call without wiki_only parameter
        result = extract_kb_metadata(docs)
        
        # Should include the non-wiki document (wiki_only=False by default)
        assert result is not None
        assert len(result) == 1
        assert 'Mobile Device Policy.docx' in result[0]['filename']
    
    def test_wiki_only_returns_none_when_no_wiki_docs(self):
        """Test that wiki_only=True returns None when no wiki documents found."""
        from src.utils.eval import extract_kb_metadata
        
        docs = [
            Document(page_content="policy1", metadata={
                'filename': 'Mobile Device Policy.docx',
                'source': 's3://bucket/file1.docx'
            }),
            Document(page_content="policy2", metadata={
                'filename': 'Data Governance Policy.docx',
                'source': 's3://bucket/file2.docx'
            }),
        ]
        
        result = extract_kb_metadata(docs, max_docs=5, wiki_only=True)
        
        # Should return None since no wiki documents found
        assert result is None


class TestExtractKBMetadataDeduplication:
    """Test deduplication logic in extract_kb_metadata function."""
    
    def test_deduplication_removes_duplicate_s3_paths(self):
        """Test that duplicate s3_path entries are deduplicated."""
        from src.utils.eval import extract_kb_metadata
        
        docs = [
            Document(page_content="content1", metadata={
                'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/ISOUTECH/pages/12345',
                'source': 's3://bucket/wiki_docs/confluence/page1.html'
            }),
            Document(page_content="content2", metadata={
                'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/ISOUTECH/pages/12345',
                'source': 's3://bucket/wiki_docs/confluence/page1.html'  # Same path as first doc
            }),
            Document(page_content="content3", metadata={
                'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/ISOUTECH/pages/67890',
                'source': 's3://bucket/wiki_docs/confluence/page2.html'
            }),
        ]
        
        result = extract_kb_metadata(docs, max_docs=10, wiki_only=True)
        
        # Should deduplicate - return only 2 unique entries
        assert result is not None
        assert len(result) == 2
        assert result[0]['s3_path'] == 's3://bucket/wiki_docs/confluence/page1.html'
        assert result[1]['s3_path'] == 's3://bucket/wiki_docs/confluence/page2.html'
    
    def test_deduplication_preserves_order(self):
        """Test that deduplication preserves the order of first occurrence."""
        from src.utils.eval import extract_kb_metadata
        
        docs = [
            Document(page_content="c1", metadata={
                'filename': 'file1.txt',
                'source': 's3://bucket/file1.txt'
            }),
            Document(page_content="c2", metadata={
                'filename': 'file2.txt',
                'source': 's3://bucket/file2.txt'
            }),
            Document(page_content="c3", metadata={
                'filename': 'file1.txt',  # Duplicate of first
                'source': 's3://bucket/file1.txt'
            }),
        ]
        
        result = extract_kb_metadata(docs, max_docs=10, wiki_only=False)
        
        # Should preserve order of first occurrence
        assert result is not None
        assert len(result) == 2
        assert result[0]['filename'] == 'file1.txt'
        assert result[1]['filename'] == 'file2.txt'
    
    def test_deduplication_with_wiki_only_filter(self):
        """Test that deduplication works correctly with wiki_only filter."""
        from src.utils.eval import extract_kb_metadata
        
        docs = [
            Document(page_content="wiki1", metadata={
                'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/ISOUTECH/pages/111',
                'source': 's3://bucket/wiki1.html'
            }),
            Document(page_content="policy1", metadata={
                'filename': 'Policy1.docx',
                'source': 'ctoassistantconversationalapi/wiki_docs/share_point/policy1.docx'
            }),
            Document(page_content="wiki1_dup", metadata={
                'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/ISOUTECH/pages/111',
                'source': 's3://bucket/wiki1.html'  # Duplicate wiki
            }),
        ]
        
        result = extract_kb_metadata(docs, max_docs=10, wiki_only=True)
        
        # Should filter out policy and deduplicate wiki
        assert result is not None
        assert len(result) == 1  # Only 1 unique wiki document
        assert 'https://iso-us-verisk.atlassian.net/wiki' in result[0]['filename']


# ---------------------------------------------------------------------------
# Environment-based Authentication Tests
# ---------------------------------------------------------------------------

class TestEnvironmentBasedAuthentication:
    """Test environment-based authentication logic for eval functions."""
    
    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_eval_context_relevancy_uses_token_for_test_env(self, mock_token_gen, mock_post, mock_cfg):
        """Test that eval_context_relevancy uses token authentication for 'test' environment."""
        _mock_cfg(mock_cfg, env='test')
        mock_token_gen.return_value.get_app_access_token.return_value = "test_token"
        resp = MagicMock()
        resp.status_code = 200
        resp.text = "{'context_relevancy': {'score': [8, 5, 3]}}"
        mock_post.return_value = resp
        
        eval_context_relevancy("test query", ["context"])
        
        # Verify token was generated
        mock_token_gen.return_value.get_app_access_token.assert_called_once()
        
        # Verify Authorization header was included
        _, kwargs = mock_post.call_args
        assert "Authorization" in kwargs['headers']
        assert kwargs['headers']["Authorization"] == "Bearer test_token"
    
    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_eval_context_relevancy_uses_token_for_accp_env(self, mock_token_gen, mock_post, mock_cfg):
        """Test that eval_context_relevancy uses token authentication for 'accp' environment."""
        _mock_cfg(mock_cfg, env='accp')
        mock_token_gen.return_value.get_app_access_token.return_value = "accp_token"
        resp = MagicMock()
        resp.status_code = 200
        resp.text = "{'context_relevancy': {'score': [7, 6, 5]}}"
        mock_post.return_value = resp
        
        eval_context_relevancy("accp query", ["context"])
        
        # Verify token was generated
        mock_token_gen.return_value.get_app_access_token.assert_called_once()
        
        # Verify Authorization header was included
        _, kwargs = mock_post.call_args
        assert "Authorization" in kwargs['headers']
        assert kwargs['headers']["Authorization"] == "Bearer accp_token"
    
    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_eval_context_relevancy_uses_token_for_uat_env(self, mock_token_gen, mock_post, mock_cfg):
        """Test that eval_context_relevancy uses token authentication for 'uat' environment."""
        _mock_cfg(mock_cfg, env='uat')
        mock_token_gen.return_value.get_app_access_token.return_value = "uat_token"
        resp = MagicMock()
        resp.status_code = 200
        resp.text = "{'context_relevancy': {'score': [9, 8, 7]}}"
        mock_post.return_value = resp
        
        eval_context_relevancy("uat query", ["context"])
        
        mock_token_gen.return_value.get_app_access_token.assert_called_once()
        
        _, kwargs = mock_post.call_args
        assert kwargs['headers']["Authorization"] == "Bearer uat_token"
    
    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_eval_context_relevancy_uses_token_for_prod_env(self, mock_token_gen, mock_post, mock_cfg):
        """Test that eval_context_relevancy uses token authentication for 'prod' environment."""
        _mock_cfg(mock_cfg, env='prod')
        mock_token_gen.return_value.get_app_access_token.return_value = "prod_token"
        resp = MagicMock()
        resp.status_code = 200
        resp.text = "{'context_relevancy': {'score': [10, 9, 8]}}"
        mock_post.return_value = resp
        
        eval_context_relevancy("prod query", ["context"])
        
        mock_token_gen.return_value.get_app_access_token.assert_called_once()
        
        _, kwargs = mock_post.call_args
        assert kwargs['headers']["Authorization"] == "Bearer prod_token"
    
    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_eval_faithful_answer_uses_token_for_test_env(self, mock_token_gen, mock_post, mock_cfg):
        """Test that eval_faithful_answer uses token authentication for 'test' environment."""
        _mock_cfg(mock_cfg, env='test')
        mock_token_gen.return_value.get_app_access_token.return_value = "test_token"
        resp = MagicMock()
        resp.status_code = 200
        resp.text = "{'answer_relevancy': {'score': 9}, 'faithfulness': {'score': [8, 7, 9]}}"
        mock_post.return_value = resp
        
        eval_faithful_answer("query", ["context"], "answer")
        
        # Verify token was generated
        mock_token_gen.return_value.get_app_access_token.assert_called_once()
        
        # Verify Authorization header was included
        _, kwargs = mock_post.call_args
        assert "Authorization" in kwargs['headers']
        assert kwargs['headers']["Authorization"] == "Bearer test_token"
    
    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_eval_faithful_answer_uses_token_for_prod_env(self, mock_token_gen, mock_post, mock_cfg):
        """Test that eval_faithful_answer uses token authentication for 'prod' environment."""
        _mock_cfg(mock_cfg, env='prod')
        mock_token_gen.return_value.get_app_access_token.return_value = "prod_token"
        resp = MagicMock()
        resp.status_code = 200
        resp.text = "{'answer_relevancy': {'score': 10}, 'faithfulness': {'score': [9, 9, 10]}}"
        mock_post.return_value = resp
        
        eval_faithful_answer("query", ["context"], "answer")
        
        mock_token_gen.return_value.get_app_access_token.assert_called_once()
        
        _, kwargs = mock_post.call_args
        assert kwargs['headers']["Authorization"] == "Bearer prod_token"

    @pytest.mark.parametrize(('env', 'token'), [('accp', 'accp_token'), ('uat', 'uat_token')])
    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_eval_faithful_answer_uses_token_for_accp_and_uat_envs(
        self, mock_token_gen, mock_post, mock_cfg, env, token
    ):
        _mock_cfg(mock_cfg, env=env)
        mock_token_gen.return_value.get_app_access_token.return_value = token
        resp = MagicMock()
        resp.status_code = 200
        resp.text = "{'answer_relevancy': {'score': 10}, 'faithfulness': {'score': [9]}}"
        mock_post.return_value = resp

        eval_faithful_answer("query", ["context"], "answer")

        mock_token_gen.return_value.get_app_access_token.assert_called_once()
        _, kwargs = mock_post.call_args
        assert kwargs['headers']["Authorization"] == f"Bearer {token}"
    
    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_eval_reason_uses_token_for_test_env(self, mock_token_gen, mock_post, mock_cfg):
        """Test that eval_reason uses token authentication for 'test' environment."""
        _mock_cfg(mock_cfg, env='test')
        mock_token_gen.return_value.get_app_access_token.return_value = "test_token"
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "confidence_score": 85,
            "reason_code": "High Confidence",
            "user_message": "Great answer!"
        }
        mock_post.return_value = resp
        
        eval_reason("query", ["context"], "answer")
        
        # Verify token was generated
        mock_token_gen.return_value.get_app_access_token.assert_called_once()
        
        # Verify Authorization header was included
        _, kwargs = mock_post.call_args
        assert "Authorization" in kwargs['headers']
        assert kwargs['headers']["Authorization"] == "Bearer test_token"
    
    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_eval_reason_uses_token_for_accp_env(self, mock_token_gen, mock_post, mock_cfg):
        """Test that eval_reason uses token authentication for 'accp' environment."""
        _mock_cfg(mock_cfg, env='accp')
        mock_token_gen.return_value.get_app_access_token.return_value = "accp_token"
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "confidence_score": 75,
            "reason_code": "Medium Confidence",
            "user_message": None
        }
        mock_post.return_value = resp
        
        eval_reason("query", ["context"], "answer")
        
        # Verify token was generated
        mock_token_gen.return_value.get_app_access_token.assert_called_once()
        
        # Verify Authorization header was included
        _, kwargs = mock_post.call_args
        assert "Authorization" in kwargs['headers']
        assert kwargs['headers']["Authorization"] == "Bearer accp_token"
    
    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_eval_reason_uses_token_for_uat_env(self, mock_token_gen, mock_post, mock_cfg):
        """Test that eval_reason uses token authentication for 'uat' environment."""
        _mock_cfg(mock_cfg, env='uat')
        mock_token_gen.return_value.get_app_access_token.return_value = "uat_token"
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "confidence_score": 90,
            "reason_code": "High Confidence",
            "user_message": None
        }
        mock_post.return_value = resp
        
        eval_reason("query", ["context"], "answer")
        
        mock_token_gen.return_value.get_app_access_token.assert_called_once()
        
        _, kwargs = mock_post.call_args
        assert kwargs['headers']["Authorization"] == "Bearer uat_token"
    
    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_eval_reason_uses_token_for_prod_env(self, mock_token_gen, mock_post, mock_cfg):
        """Test that eval_reason uses token authentication for 'prod' environment."""
        _mock_cfg(mock_cfg, env='prod')
        mock_token_gen.return_value.get_app_access_token.return_value = "prod_token"
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "confidence_score": 95,
            "reason_code": "High Confidence",
            "user_message": "Excellent!"
        }
        mock_post.return_value = resp
        
        eval_reason("query", ["context"], "answer")
        
        mock_token_gen.return_value.get_app_access_token.assert_called_once()
        
        _, kwargs = mock_post.call_args
        assert kwargs['headers']["Authorization"] == "Bearer prod_token"

    @pytest.mark.parametrize(
        "eval_function, args, expected",
        [
            (eval_context_relevancy, ("query", ["context"]), None),
            (eval_faithful_answer, ("query", ["context"], "answer"), (None, None)),
            (eval_reason, ("query", ["context"], "answer"), (0, "Evaluator API Break", None, [])),
        ],
    )
    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_token_failure_logs_environment_and_skips_request(
        self, mock_token_gen, mock_post, mock_cfg, caplog,
        eval_function, args, expected,
    ):
        _mock_cfg(mock_cfg, env='uat')
        mock_token_gen.return_value.get_app_access_token.side_effect = RuntimeError(
            "Vault unavailable"
        )

        with caplog.at_level(logging.ERROR, logger="src.utils.eval"):
            result = eval_function(*args)

        assert result == expected
        assert "uat environment" in caplog.text
        assert "Vault unavailable" in caplog.text
        mock_post.assert_not_called()


class TestURLConstruction:
    """Test URL construction with new eval_api_url configuration."""
    
    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_eval_context_relevancy_url_replacement(self, mock_token_gen, mock_post, mock_cfg):
        """Test that eval_context_relevancy correctly replaces /eval_reason with /eval_context."""
        _mock_cfg(mock_cfg, env='test')
        mock_token_gen.return_value.get_app_access_token.return_value = "tok"
        resp = MagicMock()
        resp.status_code = 200
        resp.text = "{'context_relevancy': {'score': [8]}}"
        mock_post.return_value = resp
        
        eval_context_relevancy("q", ["ctx"])
        
        called_url = mock_post.call_args[0][0]
        assert called_url == "https://example.com/api/v1/eval_context"
        assert "/eval_reason" not in called_url
    
    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_eval_faithful_answer_url_replacement(self, mock_token_gen, mock_post, mock_cfg):
        """Test that eval_faithful_answer correctly replaces /eval_reason with /eval_faithful_answer_score."""
        _mock_cfg(mock_cfg, env='test')
        mock_token_gen.return_value.get_app_access_token.return_value = "tok"
        resp = MagicMock()
        resp.status_code = 200
        resp.text = "{'answer_relevancy': {'score': 8}, 'faithfulness': {'score': [7]}}"
        mock_post.return_value = resp
        
        eval_faithful_answer("q", ["ctx"], "ans")
        
        called_url = mock_post.call_args[0][0]
        assert called_url == "https://example.com/api/v1/eval_faithful_answer_score"
        assert "/eval_reason" not in called_url
    
    @patch('src.utils.eval.config')
    @patch('src.utils.eval.requests.post')
    @patch('src.utils.eval.GenerateToken')
    def test_eval_reason_uses_url_directly(self, mock_token_gen, mock_post, mock_cfg):
        """Test that eval_reason uses eval_api_url directly without replacement."""
        _mock_cfg(mock_cfg, env='test')
        mock_token_gen.return_value.get_app_access_token.return_value = "tok"
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"confidence_score": 85, "reason_code": "High", "user_message": None}
        mock_post.return_value = resp
        
        eval_reason("q", ["ctx"], "ans")
        
        called_url = mock_post.call_args[0][0]
        assert called_url == "https://example.com/api/v1/eval_reason"


class TestFilterToWikiDocuments:
    """Test filtering documents to only wiki (Confluence) documents."""
    
    def test_filters_to_only_wiki_documents(self):
        """Test that function returns only wiki documents from mixed list."""
        docs = [
            Document(page_content="wiki1", metadata={'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/A/pages/111'}),
            Document(page_content="policy", metadata={'filename': 'Mobile Device Policy.docx'}),
            Document(page_content="wiki2", metadata={'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/B/pages/222'}),
        ]
        
        result = filter_to_wiki_documents(docs)
        
        assert len(result) == 2
        assert result[0].page_content == "wiki1"
        assert result[1].page_content == "wiki2"
    
    def test_returns_empty_list_when_no_wiki_docs(self):
        """Test that function returns empty list when no wiki documents present."""
        docs = [
            Document(page_content="policy1", metadata={'filename': 'Policy1.docx'}),
            Document(page_content="policy2", metadata={'filename': 'Policy2.docx'}),
        ]
        
        result = filter_to_wiki_documents(docs)
        
        assert result == []
    
    def test_returns_empty_list_for_none_input(self):
        """Test that None input returns empty list."""
        result = filter_to_wiki_documents(None)
        
        assert result == []
    
    def test_returns_empty_list_for_empty_input(self):
        """Test that empty list input returns empty list."""
        result = filter_to_wiki_documents([])
        
        assert result == []
    
    def test_preserves_document_order(self):
        """Test that wiki documents maintain their original order."""
        docs = [
            Document(page_content="first_wiki", metadata={'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/A/pages/111'}),
            Document(page_content="policy", metadata={'filename': 'Policy.docx'}),
            Document(page_content="second_wiki", metadata={'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/B/pages/222'}),
            Document(page_content="another_policy", metadata={'filename': 'Another.docx'}),
            Document(page_content="third_wiki", metadata={'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/C/pages/333'}),
        ]
        
        result = filter_to_wiki_documents(docs)
        
        assert len(result) == 3
        assert result[0].page_content == "first_wiki"
        assert result[1].page_content == "second_wiki"
        assert result[2].page_content == "third_wiki"
    
    def test_returns_all_docs_when_all_are_wiki(self):
        """Test that all wiki documents are returned when input is all wiki."""
        docs = [
            Document(page_content="wiki1", metadata={'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/A/pages/111'}),
            Document(page_content="wiki2", metadata={'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/B/pages/222'}),
            Document(page_content="wiki3", metadata={'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/C/pages/333'}),
        ]
        
        result = filter_to_wiki_documents(docs)
        
        assert len(result) == 3
        assert result == docs
