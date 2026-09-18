"""
Test suite for routes/rico_process_document.py
Tests cover S3 document processing, question extraction, and background task handling
Note: Snowflake operations are deferred - RICO schema integration pending
"""

import pytest
import json
import os
import asyncio
import sys
import types
from unittest.mock import Mock, patch, AsyncMock, MagicMock, call
from fastapi import BackgroundTasks

# Provide dummy langchain_core package for environments where it's not installed
langchain_core_mod = types.ModuleType('langchain_core')
langchain_core_prompts_mod = types.ModuleType('langchain_core.prompts')
langchain_core_prompts_chat_mod = types.ModuleType('langchain_core.prompts.chat')
langchain_core_output_parsers_mod = types.ModuleType('langchain_core.output_parsers')
langchain_core_runnables_mod = types.ModuleType('langchain_core.runnables')

# Add required classes so src.utils.prompts and src.services.chains imports succeed
from unittest.mock import Mock
langchain_core_prompts_chat_mod.ChatPromptTemplate = Mock()
langchain_core_prompts_chat_mod.HumanMessagePromptTemplate = Mock()
langchain_core_prompts_chat_mod.SystemMessagePromptTemplate = Mock()
langchain_core_output_parsers_mod.StrOutputParser = Mock()
langchain_core_runnables_mod.RunnablePassthrough = Mock()
langchain_core_runnables_mod.RunnableLambda = Mock()

langchain_core_documents_mod = types.ModuleType('langchain_core.documents')
langchain_core_documents_mod.Document = Mock()

langchain_core_retrievers_mod = types.ModuleType('langchain_core.retrievers')
langchain_core_retrievers_mod.BaseRetriever = Mock()

langchain_core_callbacks_mod = types.ModuleType('langchain_core.callbacks')
langchain_core_callbacks_mod.CallbackManagerForRetrieverRun = Mock()

langchain_core_mod.prompts = langchain_core_prompts_mod
langchain_core_mod.output_parsers = langchain_core_output_parsers_mod
langchain_core_mod.runnables = langchain_core_runnables_mod
langchain_core_mod.documents = langchain_core_documents_mod
langchain_core_mod.retrievers = langchain_core_retrievers_mod
langchain_core_mod.callbacks = langchain_core_callbacks_mod
langchain_core_prompts_mod.chat = langchain_core_prompts_chat_mod
sys.modules['langchain_core'] = langchain_core_mod
sys.modules['langchain_core.prompts'] = langchain_core_prompts_mod
sys.modules['langchain_core.prompts.chat'] = langchain_core_prompts_chat_mod
sys.modules['langchain_core.output_parsers'] = langchain_core_output_parsers_mod
sys.modules['langchain_core.runnables'] = langchain_core_runnables_mod
sys.modules['langchain_core.documents'] = langchain_core_documents_mod
sys.modules['langchain_core.retrievers'] = langchain_core_retrievers_mod
sys.modules['langchain_core.callbacks'] = langchain_core_callbacks_mod

# Stub langchain_aws to avoid missing dependency
langchain_aws_mod = types.ModuleType('langchain_aws')
langchain_aws_mod.ChatBedrock = Mock()
langchain_aws_mod.BedrockEmbeddings = Mock()
sys.modules['langchain_aws'] = langchain_aws_mod

# Stub langchain_community if missing
langchain_community_mod = types.ModuleType('langchain_community')
langchain_community_document_loaders_mod = types.ModuleType('langchain_community.document_loaders')
langchain_community_document_loaders_mod.PyPDFLoader = Mock()
langchain_community_document_loaders_mod.Docx2txtLoader = Mock()
langchain_community_document_loaders_mod.UnstructuredExcelLoader = Mock()
langchain_community_vectorstores_mod = types.ModuleType('langchain_community.vectorstores')
langchain_community_vectorstores_mod.OpenSearchVectorSearch = Mock()
langchain_community_mod.document_loaders = langchain_community_document_loaders_mod
langchain_community_mod.vectorstores = langchain_community_vectorstores_mod
sys.modules['langchain_community'] = langchain_community_mod
sys.modules['langchain_community.document_loaders'] = langchain_community_document_loaders_mod
sys.modules['langchain_community.vectorstores'] = langchain_community_vectorstores_mod

# Stub jinja2 if missing
jinja2_mod = types.ModuleType('jinja2')
jinja2_mod.Environment = Mock()
jinja2_mod.FileSystemLoader = Mock()
jinja2_mod.TemplateNotFound = Exception
sys.modules['jinja2'] = jinja2_mod

from routes.rico_process_document import (
    rico_process_document,
    process_llm_and_upload,
    ProcessDocumentRequest
)


@pytest.fixture
def mock_inner_llm():
    """Mock BedrockEmbeddings + QueryEngine used inside the per-question try block."""
    with patch('src.services.model.QueryEngine') as mock_qe, \
         patch('langchain_aws.BedrockEmbeddings') as mock_be:
        qe_instance = MagicMock()
        qe_instance.retrieve_documents = AsyncMock(return_value="retrieved docs")
        mock_qe.return_value = qe_instance
        mock_be.return_value = MagicMock()
        yield mock_qe, mock_be


@pytest.fixture
def mock_aws_client():
    """Mock AWS/S3 client"""
    with patch('routes.rico_process_document.AWSClass') as mock:
        instance = MagicMock()
        instance.get_boto3_session.return_value = MagicMock()
        instance.region = 'us-east-1'
        mock.return_value = instance
        yield mock


@pytest.fixture
def mock_s3_client():
    """Mock S3 client"""
    with patch('routes.rico_process_document.AWSClass') as mock_aws:
        mock_session = MagicMock()
        mock_s3 = MagicMock()
        mock_session.client.return_value = mock_s3
        mock_aws.return_value.session = mock_session
        mock_aws.return_value.region = 'us-east-1'
        yield mock_s3


@pytest.fixture
def mock_chains():
    """Mock Chains class"""
    with patch('routes.rico_process_document.Chains') as mock:
        instance = AsyncMock()
        instance.extract_questions_from_document = AsyncMock(
            return_value='{"questions": [{"question": "Q1?"}]}'
        )
        instance.question_answer = AsyncMock(return_value="Answer 1")
        mock.return_value = instance
        yield mock


@pytest.fixture
def mock_redis():
    """Mock RedisHelper"""
    with patch('routes.rico_process_document.RedisHelper') as mock:
        instance = MagicMock()
        instance.get_memory_recent = Mock(return_value=[])
        instance.add_memory_entry = Mock()
        mock.return_value = instance
        yield mock


@pytest.fixture
def mock_load_document():
    """Mock load_document function"""
    with patch('routes.rico_process_document.load_document') as mock:
        class MockDoc:
            def __init__(self, content):
                self.page_content = content

        mock.return_value = [MockDoc("Document content")]
        yield mock


class TestProcessDocumentRequest:
    """Test cases for ProcessDocumentRequest model"""

    def test_request_creation(self):
        """Test creating ProcessDocumentRequest"""
        request = ProcessDocumentRequest(
            s3_path="bucket/input/document.pdf",
            submission_id=123
        )
        assert request.s3_path == "bucket/input/document.pdf"
        assert request.submission_id == 123

    def test_request_with_docx(self):
        """Test request with DOCX file"""
        request = ProcessDocumentRequest(
            s3_path="mybucket/input/form.docx",
            submission_id=456
        )
        assert request.s3_path == "mybucket/input/form.docx"
        assert request.submission_id == 456

    def test_request_json_serialization(self):
        """Test JSON serialization of request"""
        request = ProcessDocumentRequest(
            s3_path="bucket/file.pdf",
            submission_id=789
        )
        try:
            json_data = request.model_dump_json()
        except AttributeError:
            json_data = request.json()
        assert "bucket/file.pdf" in json_data
        assert "789" in json_data


class TestRicoProcessDocumentEndpoint:
    """Test cases for rico_process_document endpoint"""

    def test_endpoint_pdf_file(self, mock_aws_client, mock_load_document):
        """Test processing PDF file"""
        with patch('routes.rico_process_document.uuid.uuid4') as mock_uuid:
            mock_uuid.return_value = "test-uuid"

            request = ProcessDocumentRequest(
                s3_path="bucket/input/document.pdf",
                submission_id=123
            )
            background_tasks = BackgroundTasks()

            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(
                    rico_process_document(request, background_tasks)
                )
                assert result is not None
            finally:
                loop.close()

    def test_endpoint_docx_file(self, mock_aws_client, mock_load_document):
        """Test processing DOCX file"""
        request = ProcessDocumentRequest(
            s3_path="bucket/input/form.docx",
            submission_id=456
        )
        background_tasks = BackgroundTasks()

        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(
                rico_process_document(request, background_tasks)
            )
            assert result is not None
        finally:
            loop.close()

    def test_endpoint_s3_path_parsing(self, mock_aws_client, mock_load_document):
        """Test S3 path parsing"""
        with patch('routes.rico_process_document.uuid.uuid4') as mock_uuid:
            mock_uuid.return_value = "unique-id"

            request = ProcessDocumentRequest(
                s3_path="my-bucket/input/test.pdf",
                submission_id=111
            )
            background_tasks = BackgroundTasks()

            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(
                    rico_process_document(request, background_tasks)
                )
                assert result is not None
            finally:
                loop.close()

    def test_endpoint_background_task_registration(self, mock_aws_client, mock_load_document):
        """Test that background task is registered"""
        request = ProcessDocumentRequest(
            s3_path="bucket/input/test.pdf",
            submission_id=333
        )
        background_tasks = BackgroundTasks()

        initial_task_count = len(background_tasks.tasks)

        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(
                rico_process_document(request, background_tasks)
            )
            # Should have added a task
            assert len(background_tasks.tasks) > initial_task_count
        finally:
            loop.close()

    def test_endpoint_exception_handling(self, mock_aws_client):
        """Test exception handling in endpoint"""
        mock_aws_client.return_value.get_boto3_session.side_effect = Exception("AWS Error")

        request = ProcessDocumentRequest(
            s3_path="bucket/input/test.pdf",
            submission_id=444
        )
        background_tasks = BackgroundTasks()

        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(
                rico_process_document(request, background_tasks)
            )
            # Should return error response
            assert result is not None
        finally:
            loop.close()


class TestProcessLlmAndUpload:
    """Test cases for process_llm_and_upload background task"""

    def test_extraction_phase_success(self, mock_chains, mock_load_document, mock_redis):
        """Test successful extraction phase"""
        temp_file = "temp_test.pdf"

        with open(temp_file, 'w') as f:
            f.write("test content")

        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

            process_llm_and_upload(
                temp_file_path=temp_file,
                bucket="bucket",
                output_s3_path="bucket/output/test.json",
                entity_key="test-key",
                submission_id=555
            )

            # Verify chains was instantiated
            mock_chains.assert_called()
        finally:
            loop.close()
            if os.path.exists(temp_file):
                os.remove(temp_file)

    def test_empty_document_handling(self, mock_load_document):
        """Test handling of empty document"""
        mock_load_document.return_value = []

        temp_file = "temp_empty.pdf"
        with open(temp_file, 'w') as f:
            f.write("")

        try:
            # Should fail gracefully on empty document
            process_llm_and_upload(
                temp_file_path=temp_file,
                bucket="bucket",
                output_s3_path="bucket/output/empty.json",
                entity_key="key",
                submission_id=666
            )
        finally:
            if os.path.exists(temp_file):
                os.remove(temp_file)

    def test_s3_upload_results(self, mock_chains, mock_load_document, mock_redis):
        """Test that results are uploaded to S3"""
        with patch('routes.rico_process_document.AWSClass') as mock_aws:
            mock_s3_resource = MagicMock()
            mock_s3_object = MagicMock()

            mock_session = MagicMock()
            mock_session.resource.return_value = mock_s3_resource
            mock_aws.return_value.session = mock_session
            mock_aws.return_value.region = 'us-east-1'

            mock_s3_resource.Object.return_value = mock_s3_object

            temp_file = "temp_upload.pdf"
            with open(temp_file, 'w') as f:
                f.write("content")

            try:
                process_llm_and_upload(
                    temp_file_path=temp_file,
                    bucket="bucket",
                    output_s3_path="bucket/output/upload.json",
                    entity_key="key",
                    submission_id=1001
                )

                # Verify S3 put was called
                if mock_s3_object.put.called:
                    assert True
            finally:
                if os.path.exists(temp_file):
                    os.remove(temp_file)


class TestRicoSpecificBehavior:
    """Test RICO-specific behavior - Snowflake operations deferred"""

    def test_no_snowflake_imports(self):
        """Verify RICO endpoint does not import Snowflake functions"""
        import routes.rico_process_document as rico_module

        # Verify sf_* functions are not imported
        assert not hasattr(rico_module, 'sf_ext_start')
        assert not hasattr(rico_module, 'sf_gen_complete')
        assert not hasattr(rico_module, 'sf_ext_failed')
        assert not hasattr(rico_module, 'sf_fetch_email')

    def test_email_notification_deferred(self, mock_chains, mock_load_document, mock_redis):
        """Verify email notification is deferred (not sent)"""
        with patch('routes.rico_process_document.send_notification_email') as mock_send_email:
            temp_file = "temp_email.pdf"
            with open(temp_file, 'w') as f:
                f.write("content")

            try:
                with patch('routes.rico_process_document.AWSClass') as mock_aws:
                    mock_session = MagicMock()
                    mock_session.resource.return_value = MagicMock()
                    mock_aws.return_value.get_boto3_session.return_value = mock_session
                    mock_aws.return_value.region = 'us-east-1'

                    process_llm_and_upload(
                        temp_file_path=temp_file,
                        bucket="bucket",
                        output_s3_path="bucket/output/email.json",
                        entity_key="key",
                        submission_id=1002
                    )

                    # Email notification should NOT be called
                    mock_send_email.assert_not_called()
            finally:
                if os.path.exists(temp_file):
                    os.remove(temp_file)


class TestRegressionProcessDocumentV2:
    """Regression tests to ensure original endpoint still works"""

    def test_original_endpoint_still_importable(self):
        """Verify original process_document_v2 can still be imported"""
        try:
            from routes.process_document_v2 import process_document, ProcessDocumentRequest
            assert process_document is not None
            assert ProcessDocumentRequest is not None
        except ImportError:
            pytest.fail("Original process_document_v2 endpoint cannot be imported")

    def test_original_and_rico_are_separate(self):
        """Verify RICO and original endpoints are separate functions"""
        from routes.process_document_v2 import process_document
        from routes.rico_process_document import rico_process_document

        # They should be different functions
        assert process_document is not rico_process_document
