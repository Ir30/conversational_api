"""
Additional comprehensive tests for Chains class to improve code coverage.
Focuses on Excel processing, edge cases, and error handling.
"""

import pytest
import asyncio
import json
import tempfile
import os
from unittest.mock import Mock, patch, AsyncMock, MagicMock
import pandas as pd
from src.services.chains import Chains


@pytest.fixture
def mock_bedrock_client():
    """Create a mock Bedrock client"""
    mock_client = Mock()
    mock_client.converse.return_value = {
        "output": {"message": {"content": [{"text": "Mocked response"}]}}
    }
    return mock_client


@pytest.fixture
def mock_aws_class():
    """Mock AWS class"""
    with patch("src.services.chains.AWSClass") as mock_aws:
        instance = mock_aws.return_value
        instance.get_bedrock_client.return_value = Mock()
        yield mock_aws


@pytest.fixture
def mock_chatbedrock():
    """Mock ChatBedrock"""
    with patch("src.services.chains.ChatBedrock") as mock_chat:
        instance = mock_chat.return_value
        instance.ainvoke = AsyncMock(return_value="Test answer")
        instance.__call__ = Mock(return_value="Test answer")
        yield mock_chat


@pytest.fixture(autouse=True)
def mock_config():
    """Mock config"""
    with patch("src.services.chains.config") as cfg:
        cfg.bedrock_haiku_model_id = "haiku-model"
        cfg.bedrock_sonnet_model_id = "sonnet-model"
        cfg.bedrock_sonnet_3_7_model_id = "sonnet-3.7-model"
        yield cfg


@pytest.fixture(autouse=True)
def mock_stroutputparser():
    """Mock StrOutputParser"""
    with patch("src.services.chains.StrOutputParser") as mock_parser:
        mock_inst = mock_parser.return_value
        mock_inst.ainvoke = AsyncMock(return_value="Test answer")
        mock_inst.__call__ = Mock(return_value="Test answer")
        yield mock_parser


@pytest.fixture
def chains(mock_aws_class, mock_chatbedrock):
    """Create a Chains instance with mocked dependencies"""
    return Chains()


class TestExcelProcessing:
    """Tests for Excel file processing in _process_excel"""

    def test_process_excel_single_sheet(self, chains, mock_bedrock_client):
        """Test _process_excel with single sheet"""
        chains.bedrock_client = mock_bedrock_client
        chains.bedrock_client.converse.return_value = {
            "output": {"message": {"content": [{"text": json.dumps({"questions": [{"question": "Q1"}]})}]}}
        }

        # Create a temporary Excel file with one sheet
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
            df = pd.DataFrame({"Column1": ["Value1", "Value2"]})
            df.to_excel(tmp.name, index=False)
            
            try:
                loop = asyncio.new_event_loop()
                try:
                    result = loop.run_until_complete(chains._process_excel(tmp.name))
                    result_data = json.loads(result)
                    assert "questions" in result_data
                    assert len(result_data["questions"]) > 0
                finally:
                    loop.close()
            finally:
                os.unlink(tmp.name)

    def test_process_excel_multiple_sheets(self, chains, mock_bedrock_client):
        """Test _process_excel with multiple sheets"""
        chains.bedrock_client = mock_bedrock_client
        
        # Mock response with questions for each sheet
        mock_responses = [
            {"output": {"message": {"content": [{"text": json.dumps({"questions": [{"question": "Q1"}]})}]}}},
            {"output": {"message": {"content": [{"text": json.dumps({"questions": [{"question": "Q2"}]})}]}}}
        ]
        chains.bedrock_client.converse.side_effect = mock_responses

        # Create a temporary Excel file with multiple sheets
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
            with pd.ExcelWriter(tmp.name) as writer:
                pd.DataFrame({"Col1": ["Val1"]}).to_excel(writer, sheet_name="Sheet1", index=False)
                pd.DataFrame({"Col2": ["Val2"]}).to_excel(writer, sheet_name="Sheet2", index=False)
            
            try:
                loop = asyncio.new_event_loop()
                try:
                    result = loop.run_until_complete(chains._process_excel(tmp.name))
                    result_data = json.loads(result)
                    assert "questions" in result_data
                    # Should have aggregated questions from both sheets
                    assert len(result_data["questions"]) >= 2
                finally:
                    loop.close()
            finally:
                os.unlink(tmp.name)

    def test_process_excel_response_as_list(self, chains, mock_bedrock_client):
        """Test _process_excel when response is a list instead of dict"""
        chains.bedrock_client = mock_bedrock_client
        chains.bedrock_client.converse.return_value = {
            "output": {"message": {"content": [{"text": json.dumps([{"question": "Q1"}, {"question": "Q2"}])}]}}
        }

        # Create a temporary Excel file
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
            df = pd.DataFrame({"Col": ["Val"]})
            df.to_excel(tmp.name, index=False)
            
            try:
                loop = asyncio.new_event_loop()
                try:
                    result = loop.run_until_complete(chains._process_excel(tmp.name))
                    result_data = json.loads(result)
                    # Should still wrap in questions format
                    assert "questions" in result_data
                    assert len(result_data["questions"]) == 2
                finally:
                    loop.close()
            finally:
                os.unlink(tmp.name)

    def test_process_excel_invalid_json_response(self, chains, mock_bedrock_client):
        """Test _process_excel with invalid JSON in response"""
        chains.bedrock_client = mock_bedrock_client
        chains.bedrock_client.converse.return_value = {
            "output": {"message": {"content": [{"text": "Not valid JSON"}]}}
        }

        # Create a temporary Excel file
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
            df = pd.DataFrame({"Col": ["Val"]})
            df.to_excel(tmp.name, index=False)
            
            try:
                loop = asyncio.new_event_loop()
                try:
                    # Should handle JSON decode error gracefully
                    result = loop.run_until_complete(chains._process_excel(tmp.name))
                    result_data = json.loads(result)
                    # Should return empty questions list when parsing fails
                    assert "questions" in result_data
                    assert len(result_data["questions"]) == 0
                finally:
                    loop.close()
            finally:
                os.unlink(tmp.name)

    def test_process_excel_mixed_valid_invalid_sheets(self, chains, mock_bedrock_client):
        """Test _process_excel with mix of valid and invalid responses"""
        chains.bedrock_client = mock_bedrock_client
        
        # First sheet returns valid JSON, second returns invalid
        mock_responses = [
            {"output": {"message": {"content": [{"text": json.dumps({"questions": [{"question": "Q1"}]})}]}}},
            {"output": {"message": {"content": [{"text": "Invalid JSON for sheet 2"}]}}}
        ]
        chains.bedrock_client.converse.side_effect = mock_responses

        # Create a temporary Excel file with multiple sheets
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
            with pd.ExcelWriter(tmp.name) as writer:
                pd.DataFrame({"Col1": ["Val1"]}).to_excel(writer, sheet_name="Sheet1", index=False)
                pd.DataFrame({"Col2": ["Val2"]}).to_excel(writer, sheet_name="Sheet2", index=False)
            
            try:
                loop = asyncio.new_event_loop()
                try:
                    result = loop.run_until_complete(chains._process_excel(tmp.name))
                    result_data = json.loads(result)
                    # Should have at least the valid question from sheet 1
                    assert "questions" in result_data
                    assert any(q.get("question") == "Q1" for q in result_data["questions"])
                finally:
                    loop.close()
            finally:
                os.unlink(tmp.name)


class TestExtractQuestions:
    """Tests for extract_questions method"""

    def test_extract_questions_deterministic_salt(self, chains):
        """Verify extract_questions uses deterministic salt"""
        # Verify no random salt is generated
        with patch('secrets.token_hex') as mock_secrets:
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(chains.extract_questions("test input"))
                # Should not call secrets since we use fixed salt
                mock_secrets.assert_not_called()
            finally:
                loop.close()

    def test_extract_questions_returns_coroutine(self, chains):
        """Test that extract_questions returns an awaitable"""
        result = chains.extract_questions("test input")
        # Should return a coroutine
        assert hasattr(result, '__await__') or asyncio.iscoroutine(result)


class TestDocumentExtraction:
    """Tests for extract_questions_from_document with various file types"""

    def test_extract_pdf_file_detected_correctly(self, chains, mock_bedrock_client):
        """Test that PDF files are detected and processed correctly"""
        chains.bedrock_client = mock_bedrock_client
        chains.bedrock_client.converse.return_value = {
            "output": {"message": {"content": [{"text": "PDF questions"}]}}
        }

        with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
            tmp.write(b"PDF bytes")
            tmp.flush()

            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(
                    chains.extract_questions_from_document(tmp.name)
                )
                assert result == "PDF questions"
                # Verify format was set to 'pdf'
                call_args = chains.bedrock_client.converse.call_args[1]["messages"]
                assert any(msg.get("content", [{}])[0].get("document", {}).get("format") == "pdf" 
                          for msg in call_args if "content" in msg)
            finally:
                loop.close()

    def test_extract_xlsx_triggers_excel_processing(self, chains, mock_bedrock_client):
        """Test that .xlsx files trigger _process_excel"""
        chains.bedrock_client = mock_bedrock_client
        chains.bedrock_client.converse.return_value = {
            "output": {"message": {"content": [{"text": json.dumps({"questions": []})}]}}
        }

        with tempfile.NamedTemporaryFile(suffix=".xlsx") as tmp:
            df = pd.DataFrame({"Col": ["Val"]})
            df.to_excel(tmp.name, index=False)

            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(
                    chains.extract_questions_from_document(tmp.name)
                )
                # Result should be JSON from _process_excel
                result_data = json.loads(result)
                assert "questions" in result_data
            finally:
                loop.close()

    def test_extract_xls_triggers_excel_processing(self, chains, mock_bedrock_client):
        """Test that .xls files trigger _process_excel"""
        chains.bedrock_client = mock_bedrock_client
        chains.bedrock_client.converse.return_value = {
            "output": {"message": {"content": [{"text": json.dumps({"questions": []})}]}}
        }

        with tempfile.NamedTemporaryFile(suffix=".xls") as tmp:
            df = pd.DataFrame({"Col": ["Val"]})
            df.to_excel(tmp.name, index=False)

            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(
                    chains.extract_questions_from_document(tmp.name)
                )
                # Result should be JSON from _process_excel
                result_data = json.loads(result)
                assert "questions" in result_data
            finally:
                loop.close()

    def test_extract_missing_output_key(self, chains, mock_bedrock_client):
        """Test error handling when 'output' key missing from response"""
        chains.bedrock_client = mock_bedrock_client
        chains.bedrock_client.converse.return_value = {"no_output": "key"}

        with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
            tmp.write(b"PDF")
            tmp.flush()

            loop = asyncio.new_event_loop()
            try:
                with pytest.raises(Exception) as exc_info:
                    loop.run_until_complete(
                        chains.extract_questions_from_document(tmp.name)
                    )
                assert "Unexpected response format" in str(exc_info.value)
            finally:
                loop.close()

    def test_extract_missing_message_key(self, chains, mock_bedrock_client):
        """Test error handling when 'message' key missing from response"""
        chains.bedrock_client = mock_bedrock_client
        chains.bedrock_client.converse.return_value = {
            "output": {"no_message": "key"}
        }

        with tempfile.NamedTemporaryFile(suffix=".pdf") as tmp:
            tmp.write(b"PDF")
            tmp.flush()

            loop = asyncio.new_event_loop()
            try:
                with pytest.raises(Exception) as exc_info:
                    loop.run_until_complete(
                        chains.extract_questions_from_document(tmp.name)
                    )
                assert "Unexpected response format" in str(exc_info.value)
            finally:
                loop.close()


class TestAsyncBedrockConverse:
    """Tests for _async_bedrock_converse method"""

    def test_async_bedrock_converse_calls_executor(self, chains, mock_bedrock_client):
        """Test that _async_bedrock_converse uses run_in_executor"""
        chains.bedrock_client = mock_bedrock_client
        expected_response = {"output": {"message": {"content": [{"text": "result"}]}}}
        chains.bedrock_client.converse.return_value = expected_response

        inference_config = {"maxTokens": 1000}
        messages = [{"role": "user", "content": "test"}]

        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(
                chains._async_bedrock_converse(inference_config, messages)
            )
            assert result == expected_response
            # Verify converse was called
            chains.bedrock_client.converse.assert_called_once()
        finally:
            loop.close()

    def test_async_bedrock_converse_passes_model_id(self, chains, mock_bedrock_client):
        """Test that correct model ID is passed to bedrock"""
        chains.bedrock_client = mock_bedrock_client
        chains.bedrock_client.converse.return_value = {"output": {"message": {"content": []}}}

        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(
                chains._async_bedrock_converse({"maxTokens": 1000}, [])
            )
            # Verify modelId matches sonnet_3_7_model_id
            call_kwargs = chains.bedrock_client.converse.call_args[1]
            assert call_kwargs["modelId"] == chains.sonnet_3_7_model_id
        finally:
            loop.close()


class TestInitialization:
    """Tests for Chains initialization"""

    def test_chains_has_prompts_attribute(self, chains):
        """Test that Chains has prompts attribute"""
        assert hasattr(chains, 'prompts')
        assert chains.prompts is not None

    def test_chains_has_extraction_prompts(self, chains):
        """Test that Chains has extraction prompt attributes"""
        assert hasattr(chains, 'extraction_prompt')
        assert hasattr(chains, 'extraction_prompt_byte')
        assert hasattr(chains, 'extraction_prompt_short')

    def test_chains_config_loaded(self, chains):
        """Test that config is properly loaded"""
        assert chains.config is not None
        assert hasattr(chains, 'haiku_model_id')
        assert hasattr(chains, 'sonnet_model_id')
        assert hasattr(chains, 'sonnet_3_7_model_id')


class TestErrorHandling:
    """Tests for error handling in Chains"""

    def test_extract_questions_from_document_case_insensitive_extension(self, chains, mock_bedrock_client):
        """Test that file extension detection is case-insensitive"""
        chains.bedrock_client = mock_bedrock_client
        chains.bedrock_client.converse.return_value = {
            "output": {"message": {"content": [{"text": "result"}]}}
        }

        # Create file with uppercase extension
        with tempfile.NamedTemporaryFile(suffix=".PDF") as tmp:
            tmp.write(b"PDF")
            tmp.flush()

            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(
                    chains.extract_questions_from_document(tmp.name)
                )
                # Should work despite uppercase extension
                assert result == "result"
            finally:
                loop.close()

    def test_extract_questions_from_document_mixed_case_extension(self, chains, mock_bedrock_client):
        """Test mixed case extension handling"""
        chains.bedrock_client = mock_bedrock_client
        chains.bedrock_client.converse.return_value = {
            "output": {"message": {"content": [{"text": "result"}]}}
        }

        # Create file with mixed case extension
        with tempfile.NamedTemporaryFile(suffix=".DoCx") as tmp:
            tmp.write(b"DOCX")
            tmp.flush()

            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(
                    chains.extract_questions_from_document(tmp.name)
                )
                assert result == "result"
            finally:
                loop.close()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
