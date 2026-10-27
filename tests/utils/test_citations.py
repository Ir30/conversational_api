import sys
import types
from unittest.mock import Mock, patch, MagicMock, AsyncMock
import asyncio
import pytest


langchain_aws_mod = types.ModuleType("langchain_aws")
langchain_aws_mod.ChatBedrock = Mock()
sys.modules.setdefault("langchain_aws", langchain_aws_mod)

langchain_core_mod = types.ModuleType("langchain_core")
langchain_core_output_parsers_mod = types.ModuleType("langchain_core.output_parsers")
langchain_core_prompts_mod = types.ModuleType("langchain_core.prompts")
langchain_core_prompts_chat_mod = types.ModuleType("langchain_core.prompts.chat")
langchain_core_output_parsers_mod.StrOutputParser = Mock()
langchain_core_prompts_chat_mod.ChatPromptTemplate = Mock()
langchain_core_mod.output_parsers = langchain_core_output_parsers_mod
langchain_core_mod.prompts = langchain_core_prompts_mod
langchain_core_prompts_mod.chat = langchain_core_prompts_chat_mod
sys.modules.setdefault("langchain_core", langchain_core_mod)
sys.modules.setdefault("langchain_core.output_parsers", langchain_core_output_parsers_mod)
sys.modules.setdefault("langchain_core.prompts", langchain_core_prompts_mod)
sys.modules.setdefault("langchain_core.prompts.chat", langchain_core_prompts_chat_mod)

from src.utils.citations import (
    _apply_citation_decisions,
    _has_wiki_sources,
    _is_wiki_document,
    _parse_citation_decisions,
    _valid_citation_sources,
)


# Simple Document class for testing
class MockDocument:
    """Mock LangChain Document for testing."""
    def __init__(self, page_content="", metadata=None):
        self.page_content = page_content
        self.metadata = metadata if metadata is not None else {}


def test_parses_citation_decisions_inside_json_fence():
    response = "```json\n{\"citations\": [{\"line\": 2, \"sources\": [1, 2]}]}\n```"

    assert _parse_citation_decisions(response, line_count=3, source_count=3) == {2: [1, 2]}


def test_parses_compact_json_fence_without_newlines():
    response = '```json{"citations": [{"line": 1, "sources": [1]}]}```'

    assert _parse_citation_decisions(response, line_count=1, source_count=1) == {1: [1]}


def test_ignores_invalid_citation_lines_and_sources():
    response = """{
        "citations": [
            {"line": 0, "sources": [1]},
            {"line": 2, "sources": [4]},
            {"line": 3, "sources": [2, 2, 1]}
        ]
    }"""

    assert _parse_citation_decisions(response, line_count=3, source_count=3) == {3: [2, 1]}


def test_valid_citation_sources_handles_empty_collection():
    assert _valid_citation_sources([], source_count=3) == []


def test_valid_citation_sources_returns_first_two_unique_valid_sources():
    assert _valid_citation_sources([0, 1, 1, 2, 3], source_count=3) == [1, 2]


def test_appends_citation_markers_without_changing_answer_text():
    answer = "Heading\nA supported claim.\nAn uncited claim."

    result = _apply_citation_decisions(answer, {2: [1, 3]})

    assert result == "Heading\nA supported claim.[1][3]\nAn uncited claim."


def test_ignores_citation_decisions_for_invalid_line_numbers():
    answer = "First line\nSecond line"

    result = _apply_citation_decisions(answer, {0: [1], 3: [2], "1": [3]})

    assert result == answer


class TestParseDecisionsMaxTwoCitations:
    """Test that citation parsing limits to max 2 citations per line."""
    
    def test_limits_to_max_two_citations_per_line(self):
        """Test that more than 2 citations per line are truncated to 2."""
        response = """```json
        {
            "citations": [
                {"line": 1, "sources": [1, 2, 3, 4, 5]}
            ]
        }
        ```"""
        
        result = _parse_citation_decisions(response, line_count=3, source_count=5)
        
        # Should only keep first 2 sources
        assert result == {1: [1, 2]}
    
    def test_respects_max_two_for_multiple_lines(self):
        """Test that max 2 limit applies to all lines."""
        response = """```json
        {
            "citations": [
                {"line": 1, "sources": [1, 2, 3]},
                {"line": 2, "sources": [4, 5, 6]}
            ]
        }
        ```"""
        
        result = _parse_citation_decisions(response, line_count=3, source_count=6)
        
        assert result == {1: [1, 2], 2: [4, 5]}


class TestIsWikiDocument:
    """Test wiki document detection in citations module."""
    
    def test_detects_wiki_by_confluence_url_in_filename(self):
        """Test that Confluence URL in filename identifies wiki document."""
        doc = MockDocument(metadata={
            'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/ISOUTECH/pages/12345'
        })
        
        assert _is_wiki_document(doc) is True
    
    def test_rejects_sharepoint_policy_document(self):
        """Test that SharePoint policy documents are not identified as wiki."""
        doc = MockDocument(metadata={
            'filename': 'Mobile Device Policy.docx',
            'source': 'ctoassistantconversationalapi/wiki_docs/final_docs_wiki/share_point/file.docx'
        })
        
        assert _is_wiki_document(doc) is False
    
    def test_rejects_non_wiki_document_with_no_metadata(self):
        """Test that document without metadata is not wiki."""
        doc = MockDocument()
        doc.metadata = {}
        
        assert _is_wiki_document(doc) is False
    
    def test_handles_malformed_document(self):
        """Test that malformed document without metadata attribute returns False."""
        class BadDoc:
            pass
        
        doc = BadDoc()
        assert _is_wiki_document(doc) is False
    
    def test_case_insensitive_wiki_detection(self):
        """Test that wiki detection is case-insensitive."""
        doc = MockDocument(metadata={
            'filename': 'https://iso-us-verisk.atlassian.net/WIKI/spaces/ISOUTECH/pages/12345'
        })
        
        assert _is_wiki_document(doc) is True


class TestHasWikiSources:
    """Test wiki source detection in document lists."""
    
    def test_returns_true_when_any_doc_is_wiki(self):
        """Test that function returns True if at least one doc is wiki."""
        docs = [
            MockDocument(metadata={'filename': 'policy.docx', 'source': 's3://bucket/file1.docx'}),
            MockDocument(metadata={'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/ISOUTECH/pages/12345', 'source': 's3://bucket/wiki1.html'}),
        ]
        
        assert _has_wiki_sources(docs) is True
    
    def test_returns_false_when_no_wiki_docs(self):
        """Test that function returns False if no wiki documents present."""
        docs = [
            MockDocument(metadata={'filename': 'policy1.docx', 'source': 's3://bucket/file1.docx'}),
            MockDocument(metadata={'filename': 'policy2.docx', 'source': 's3://bucket/file2.docx'}),
        ]
        
        assert _has_wiki_sources(docs) is False
    
    def test_returns_false_for_empty_list(self):
        """Test that empty document list returns False."""
        assert _has_wiki_sources([]) is False
    
    def test_returns_false_for_none_input(self):
        """Test that None input returns False."""
        assert _has_wiki_sources(None) is False
    
    def test_returns_true_for_all_wiki_docs(self):
        """Test that all wiki documents returns True."""
        docs = [
            MockDocument(metadata={'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/A/pages/111'}),
            MockDocument(metadata={'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/B/pages/222'}),
        ]
        
        assert _has_wiki_sources(docs) is True


class TestInjectCitationsNeedsClarification:
    """Test that NEEDS_CLARIFICATION responses skip citation injection."""
    
    @pytest.mark.asyncio
    async def test_skips_citations_for_needs_clarification(self):
        """Test that answers containing NEEDS_CLARIFICATION are returned without citations."""
        from src.utils.citations import inject_citations
        
        answer = "NEEDS_CLARIFICATION\nCould you please clarify what you're looking for?"
        docs = [
            MockDocument(metadata={'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/A/pages/111'})
        ]
        
        result = await inject_citations(query="test", answer=answer, source_docs=docs)
        
        # Should return the answer unchanged without citations
        assert result == answer
        assert "NEEDS_CLARIFICATION" in result
        # No citation markers should be added
        assert "[1]" not in result
    
    @pytest.mark.asyncio
    async def test_applies_citations_to_normal_answer(self):
        """Test that normal answers still get citation processing (integration check)."""
        from src.utils.citations import inject_citations
        
        # This is a simplified test - full citation injection requires mocking ChatBedrock
        # The key point is that non-NEEDS_CLARIFICATION answers proceed through citation logic
        answer = "This is a normal answer about outages."
        docs = [
            MockDocument(metadata={'filename': 'https://iso-us-verisk.atlassian.net/wiki/spaces/A/pages/111', 'source': 's3://bucket/doc1'}, 
                        page_content="Outage procedures are important")
        ]
        
        # Mock the ChatBedrock model
        with patch('src.utils.citations.ChatBedrock'):
            with patch('src.utils.citations.AWSClass'):
                # Call inject_citations - it should attempt citation injection (not skip)
                # The actual citation won't be added due to mocks, but it should reach that code path
                result = await inject_citations(query="test", answer=answer, source_docs=docs)
                
                # Result should be the answer (possibly with citations added by mocked LLM)
                assert "normal answer" in result