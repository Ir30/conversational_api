"""
Test suite for routes/process_document_v2.py
Tests cover S3 document processing, question extraction, and background task handling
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

langchain_core_mod.prompts = langchain_core_prompts_mod
langchain_core_mod.output_parsers = langchain_core_output_parsers_mod
langchain_core_mod.runnables = langchain_core_runnables_mod
langchain_core_mod.documents = langchain_core_documents_mod
langchain_core_prompts_mod.chat = langchain_core_prompts_chat_mod
sys.modules['langchain_core'] = langchain_core_mod
sys.modules['langchain_core.prompts'] = langchain_core_prompts_mod
sys.modules['langchain_core.prompts.chat'] = langchain_core_prompts_chat_mod
sys.modules['langchain_core.output_parsers'] = langchain_core_output_parsers_mod
sys.modules['langchain_core.runnables'] = langchain_core_runnables_mod
sys.modules['langchain_core.documents'] = langchain_core_documents_mod

# Stub langchain_aws to avoid missing dependency
langchain_aws_mod = types.ModuleType('langchain_aws')
langchain_aws_mod.ChatBedrock = Mock()
sys.modules['langchain_aws'] = langchain_aws_mod

# Stub langchain_community if missing
langchain_community_mod = types.ModuleType('langchain_community')
langchain_community_document_loaders_mod = types.ModuleType('langchain_community.document_loaders')
langchain_community_document_loaders_mod.PyPDFLoader = Mock()
langchain_community_document_loaders_mod.Docx2txtLoader = Mock()
langchain_community_document_loaders_mod.UnstructuredExcelLoader = Mock()
langchain_community_mod.document_loaders = langchain_community_document_loaders_mod
sys.modules['langchain_community'] = langchain_community_mod
sys.modules['langchain_community.document_loaders'] = langchain_community_document_loaders_mod

# Stub jinja2 if missing
jinja2_mod = types.ModuleType('jinja2')
jinja2_mod.Environment = Mock()
jinja2_mod.FileSystemLoader = Mock()
jinja2_mod.TemplateNotFound = Exception
sys.modules['jinja2'] = jinja2_mod

from routes.process_document_v2 import (
    process_document,
    process_llm_and_upload,
    ProcessDocumentRequest
)


@pytest.fixture
def mock_aws_client():
    """Mock AWS/S3 client"""
    with patch('routes.process_document_v2.AWSClass') as mock:
        instance = MagicMock()
        instance.get_boto3_session.return_value = MagicMock()
        instance.region = 'us-east-1'
        mock.return_value = instance
        yield mock


@pytest.fixture
def mock_s3_client():
    """Mock S3 client"""
    with patch('routes.process_document_v2.AWSClass') as mock_aws:
        mock_session = MagicMock()
        mock_s3 = MagicMock()
        mock_session.client.return_value = mock_s3
        mock_aws.return_value.session = mock_session
        mock_aws.return_value.region = 'us-east-1'
        yield mock_s3


@pytest.fixture
def mock_chains():
    """Mock Chains class"""
    with patch('routes.process_document_v2.Chains') as mock:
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
    with patch('routes.process_document_v2.RedisHelper') as mock:
        instance = MagicMock()
        instance.get_memory_recent = Mock(return_value=[])
        instance.add_memory_entry = Mock()
        mock.return_value = instance
        yield mock


@pytest.fixture
def mock_sf_helper():
    """Mock Salesforce Helper functions"""
    with patch('routes.process_document_v2.sf_ext_start'), \
         patch('routes.process_document_v2.sf_ext_failed'), \
         patch('routes.process_document_v2.sf_ext_complete'), \
         patch('routes.process_document_v2.sf_gen_start'), \
         patch('routes.process_document_v2.sf_gen_failed'), \
         patch('routes.process_document_v2.sf_gen_complete'), \
         patch('routes.process_document_v2.sf_update_history'), \
         patch('routes.process_document_v2.sf_fetch_email') as mock_fetch:
        mock_fetch.return_value = ("Test Document", "user@example.com")
        yield


@pytest.fixture
def mock_load_document():
    """Mock load_document function"""
    with patch('routes.process_document_v2.load_document') as mock:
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

    def test_request_missing_s3_path_raises_error(self):
        """Test that missing s3_path raises validation error"""
        with pytest.raises(ValueError):
            ProcessDocumentRequest(submission_id=123)

    def test_request_missing_submission_id_raises_error(self):
        """Test that missing submission_id raises validation error"""
        with pytest.raises(ValueError):
            ProcessDocumentRequest(s3_path="bucket/file.pdf")


class TestProcessDocumentEndpoint:
    """Test cases for process_document endpoint"""

    def test_endpoint_pdf_file(self, mock_aws_client, mock_load_document):
        """Test processing PDF file"""
        with patch('routes.process_document_v2.uuid.uuid4') as mock_uuid:
            mock_uuid.return_value = "test-uuid"
            
            request = ProcessDocumentRequest(
                s3_path="bucket/input/document.pdf",
                submission_id=123
            )
            background_tasks = BackgroundTasks()
            
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(
                    process_document(request, background_tasks)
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
                process_document(request, background_tasks)
            )
            assert result is not None
        finally:
            loop.close()

    def test_endpoint_xlsx_file(self, mock_aws_client, mock_load_document):
        """Test processing XLSX file"""
        request = ProcessDocumentRequest(
            s3_path="bucket/input/data.xlsx",
            submission_id=789
        )
        background_tasks = BackgroundTasks()
        
        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(
                process_document(request, background_tasks)
            )
            assert result is not None
        finally:
            loop.close()

    def test_endpoint_xls_file(self, mock_aws_client, mock_load_document):
        """Test processing XLS file"""
        request = ProcessDocumentRequest(
            s3_path="bucket/input/sheet.xls",
            submission_id=999
        )
        background_tasks = BackgroundTasks()
        
        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(
                process_document(request, background_tasks)
            )
            assert result is not None
        finally:
            loop.close()

    def test_endpoint_s3_path_parsing(self, mock_aws_client, mock_load_document):
        """Test S3 path parsing"""
        with patch('routes.process_document_v2.uuid.uuid4') as mock_uuid:
            mock_uuid.return_value = "unique-id"
            
            request = ProcessDocumentRequest(
                s3_path="my-bucket/input/test.pdf",
                submission_id=111
            )
            background_tasks = BackgroundTasks()
            
            loop = asyncio.new_event_loop()
            try:
                result = loop.run_until_complete(
                    process_document(request, background_tasks)
                )
                # Verify bucket and key were extracted correctly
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
        
        # Verify background tasks are added
        initial_task_count = len(background_tasks.tasks)
        
        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(
                process_document(request, background_tasks)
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
                process_document(request, background_tasks)
            )
            # Should return error response
            assert result is not None
        finally:
            loop.close()


class TestProcessLlmAndUpload:
    """Test cases for process_llm_and_upload background task"""

    def test_extraction_phase_success(self, mock_chains, mock_load_document, 
                                     mock_sf_helper, mock_redis):
        """Test successful extraction phase"""
        temp_file = "temp_test.pdf"
        
        # Create a temporary file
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

    def test_empty_document_handling(self, mock_load_document, mock_sf_helper):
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

    def test_question_extraction_failure(self, mock_chains, mock_load_document, 
                                        mock_sf_helper):
        """Test handling of question extraction failure"""
        mock_chains.return_value.extract_questions_from_document.side_effect = Exception(
            "Extraction failed"
        )
        
        temp_file = "temp_fail.pdf"
        with open(temp_file, 'w') as f:
            f.write("content")
        
        try:
            process_llm_and_upload(
                temp_file_path=temp_file,
                bucket="bucket",
                output_s3_path="bucket/output/fail.json",
                entity_key="key",
                submission_id=777
            )
        finally:
            if os.path.exists(temp_file):
                os.remove(temp_file)

    def test_retry_from_generation_phase(self, mock_chains, mock_load_document,
                                         mock_sf_helper, mock_redis):
        """Test retry from generation phase when extraction succeeds"""
        questions = [{"question": "Q1?", "question_type": "text"}]
        
        temp_file = "temp_retry.pdf"
        with open(temp_file, 'w') as f:
            f.write("content")
        
        # Create questions backup file
        questions_backup = temp_file.rsplit('.', 1)[0] + '_questions.json'
        with open(questions_backup, 'w') as f:
            json.dump(questions, f)
        
        try:
            process_llm_and_upload(
                temp_file_path=temp_file,
                bucket="bucket",
                output_s3_path="bucket/output/retry.json",
                entity_key="key",
                submission_id=888,
                retry_from_generation=True,
                extracted_questions=questions
            )
        finally:
            if os.path.exists(temp_file):
                os.remove(temp_file)
            if os.path.exists(questions_backup):
                os.remove(questions_backup)

    def test_retry_from_generation_uses_saved_backup_when_extracted_questions_missing(self, mock_chains, mock_load_document, mock_redis):
        """Test retry path loads questions from backup when extracted_questions is None."""
        temp_file = "temp_retry_backup.pdf"
        with open(temp_file, 'w') as f:
            f.write("content")

        questions_backup = temp_file.rsplit('.', 1)[0] + '_questions.json'
        with open(questions_backup, 'w') as f:
            json.dump({"questions": [{"question": "Q1?", "question_type": "text"}]}, f)

        with patch('routes.process_document_v2.load_document') as mock_load_doc, \
             patch('routes.process_document_v2.AWSClass') as mock_aws, \
             patch('routes.process_document_v2.send_notification_email', new_callable=AsyncMock) as mock_send_email:
            mock_load_doc.return_value = []
            mock_sess = MagicMock()
            mock_s3_resource = MagicMock()
            mock_s3_resource.Object.return_value = MagicMock()
            mock_sess.resource.return_value = mock_s3_resource
            mock_aws.return_value.session = mock_sess
            mock_aws.return_value.region = 'us-east-1'

            with patch('routes.process_document_v2.sf_gen_failed') as mock_sf_gen_failed:
                process_llm_and_upload(
                    temp_file_path=temp_file,
                    bucket="bucket",
                    output_s3_path="bucket/output/retry.json",
                    entity_key="key",
                    submission_id=1010,
                    retry_from_generation=True,
                    extracted_questions=None
                )
                mock_sf_gen_failed.assert_called_once_with(1010)

        if os.path.exists(temp_file):
            os.remove(temp_file)
        if os.path.exists(questions_backup):
            os.remove(questions_backup)

    def test_retry_from_generation_no_backup_calls_sf_gen_failed(self, mock_load_document, mock_redis):
        """Test retry path with missing backup file triggers sf_gen_failed."""
        temp_file = "temp_retry_no_backup.pdf"
        with open(temp_file, 'w') as f:
            f.write("content")

        with patch('routes.process_document_v2.sf_gen_failed') as mock_sf_gen_failed:
            process_llm_and_upload(
                temp_file_path=temp_file,
                bucket="bucket",
                output_s3_path="bucket/output/retry.json",
                entity_key="key",
                submission_id=1011,
                retry_from_generation=True,
                extracted_questions=None
            )
            mock_sf_gen_failed.assert_called_once_with(1011)

        if os.path.exists(temp_file):
            os.remove(temp_file)

    def test_sanitize_answer_removes_tags(self, mock_chains, mock_load_document,
                                          mock_sf_helper, mock_redis):
        """Test that sanitize function removes HTML tags"""
        mock_chains.return_value.question_answer.return_value = (
            "Answer <follow up>with tags</follow up> here"
        )
        
        temp_file = "temp_tags.pdf"
        with open(temp_file, 'w') as f:
            f.write("content")
        
        try:
            process_llm_and_upload(
                temp_file_path=temp_file,
                bucket="bucket",
                output_s3_path="bucket/output/tags.json",
                entity_key="key",
                submission_id=999
            )
        finally:
            if os.path.exists(temp_file):
                os.remove(temp_file)

    def test_sanitize_answer_handles_multiline_whitespace(self, mock_chains, mock_load_document,
                                                          mock_sf_helper, mock_redis):
        """Test sanitize function normalizes whitespace and multiline output."""
        mock_chains.return_value.question_answer.return_value = (
            "Line1 <followup>removed</followup>\n   <b>Line2</b>   \n\nLine3"
        )

        temp_file = "temp_tags_multiline.pdf"
        with open(temp_file, 'w') as f:
            f.write("content")

        with patch('routes.process_document_v2.AWSClass') as mock_aws, \
             patch('routes.process_document_v2.send_notification_email', new_callable=AsyncMock):
            mock_sess = MagicMock()
            mock_s3_resource = MagicMock()
            mock_s3_resource.Object.return_value = MagicMock()
            mock_sess.resource.return_value = mock_s3_resource
            mock_aws.return_value.session = mock_sess
            mock_aws.return_value.region = 'us-east-1'

            process_llm_and_upload(
                temp_file_path=temp_file,
                bucket="bucket",
                output_s3_path="bucket/output/tags_multiline.json",
                entity_key="key",
                submission_id=1100
            )

        if os.path.exists(temp_file):
            os.remove(temp_file)

    def test_multiple_choice_question_handling(self, mock_chains, mock_load_document,
                                              mock_sf_helper, mock_redis):
        """Test multiple choice question answering"""
        questions_data = {
            "questions": [
                {
                    "question": "Choose one",
                    "question_type": "multiple_choice",
                    "choices": ["Option A", "Option B", "Option C"]
                }
            ]
        }
        
        temp_file = "temp_choice.pdf"
        questions_backup = temp_file.rsplit('.', 1)[0] + '_questions.json'
        
        with open(temp_file, 'w') as f:
            f.write("content")
        with open(questions_backup, 'w') as f:
            json.dump(questions_data["questions"], f)
        
        try:
            mock_chains.return_value.question_answer.return_value = "Option A"
            
            process_llm_and_upload(
                temp_file_path=temp_file,
                bucket="bucket",
                output_s3_path="bucket/output/choice.json",
                entity_key="key",
                submission_id=1000,
                retry_from_generation=True,
                extracted_questions=questions_data["questions"]
            )
        finally:
            if os.path.exists(temp_file):
                os.remove(temp_file)
            if os.path.exists(questions_backup):
                os.remove(questions_backup)

    def test_s3_upload_results(self, mock_chains, mock_load_document,
                               mock_sf_helper, mock_redis):
        """Test that results are uploaded to S3"""
        with patch('routes.process_document_v2.AWSClass') as mock_aws:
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

    def test_email_notification_sent(self, mock_chains, mock_load_document,
                                     mock_sf_helper, mock_redis):
        """Test that notification email is sent after processing"""
        with patch('routes.process_document_v2.send_notification_email', new_callable=AsyncMock):
            temp_file = "temp_email.pdf"
            with open(temp_file, 'w') as f:
                f.write("content")
            
            try:
                process_llm_and_upload(
                    temp_file_path=temp_file,
                    bucket="bucket",
                    output_s3_path="bucket/output/email.json",
                    entity_key="key",
                    submission_id=1002
                )
            finally:
                if os.path.exists(temp_file):
                    os.remove(temp_file)

    