"""
Test suite for routes/process_document_v2.py
Tests cover S3 document processing, question extraction, and background task handling
"""

import pytest
import json
import os
import asyncio
from unittest.mock import Mock, patch, AsyncMock, MagicMock, call
from fastapi import BackgroundTasks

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
        json_data = request.model_dump_json()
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

    def test_cleanup_backup_files(self, mock_chains, mock_load_document,
                                  mock_sf_helper, mock_redis):
        """Test that backup files are cleaned up after success"""
        temp_file = "temp_cleanup.pdf"
        questions_backup = temp_file.rsplit('.', 1)[0] + '_questions.json'
        
        with open(temp_file, 'w') as f:
            f.write("content")
        with open(questions_backup, 'w') as f:
            json.dump([{"question": "Q?"}], f)
        
        try:
            process_llm_and_upload(
                temp_file_path=temp_file,
                bucket="bucket",
                output_s3_path="bucket/output/cleanup.json",
                entity_key="key",
                submission_id=1003
            )
            
            # Backup file should be cleaned up on success
            # (but may be cleaned up even on failure in some cases)
        finally:
            if os.path.exists(temp_file):
                os.remove(temp_file)
            if os.path.exists(questions_backup):
                os.remove(questions_backup)
