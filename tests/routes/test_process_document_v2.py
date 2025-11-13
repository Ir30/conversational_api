import sys
import types
import os
import json

# Set up mocks for external dependencies
from tests.mocks.snowflake_mock import mock_snowflake
from tests.mocks.aws_mock import MockAWSClass
from tests.mocks.redis_mock import MockRedisHelper
# Do not install fake modules at import time. We'll set them up in setUpModule

# Patch sys.modules for langchain and submodules before other imports
class FakeDocument:
    def __init__(self, *args, **kwargs):
        self.page_content = kwargs.get('page_content', '')
        self.metadata = kwargs.get('metadata', {})

fake_langchain = types.ModuleType("langchain")
fake_schema = types.ModuleType("langchain.schema")
fake_schema.Document = FakeDocument
fake_langchain.schema = fake_schema

class DummyEnsembleRetriever:
    pass

fake_retrievers = types.ModuleType("langchain.retrievers")
fake_retrievers.EnsembleRetriever = DummyEnsembleRetriever

# langchain fakes will be installed in setUpModule to avoid masking real modules

# Shim for src.db.redisHelper to avoid real Redis/network calls during import
fake_redis_mod = types.ModuleType("src.db.redisHelper")
fake_redis_mod.RedisHelper = type("DummyRedisHelper", (), {})  # dummy class
# fake redis shim will be installed in setUpModule

import unittest
from unittest.mock import patch, MagicMock, mock_open, AsyncMock
import sys
import types

# We'll populate these in setUpModule()
routes = None
client = None

def setUpModule():
    global routes, client
    # install minimal fake modules needed during import of routes.process_document_v2
    # (these are limited to this test module's runtime)
    sys.modules["snowflake"] = mock_snowflake
    sys.modules["snowflake.connector"] = mock_snowflake.connector
    sys.modules["src.auth.aws"] = type('MockAWSModule', (), {'AWSClass': MockAWSClass})
    sys.modules["src.db.redisHelper"] = type('MockRedisModule', (), {'RedisHelper': MockRedisHelper})
    # langchain fakes
    class FakeDocument:
        def __init__(self, *args, **kwargs):
            self.page_content = kwargs.get('page_content', '')
            self.metadata = kwargs.get('metadata', {})
    fake_langchain = types.ModuleType("langchain")
    fake_schema = types.ModuleType("langchain.schema")
    fake_schema.Document = FakeDocument
    fake_langchain.schema = fake_schema
    class DummyEnsembleRetriever:
        pass
    fake_retrievers = types.ModuleType("langchain.retrievers")
    fake_retrievers.EnsembleRetriever = DummyEnsembleRetriever
    sys.modules["langchain"] = fake_langchain
    sys.modules["langchain.schema"] = fake_schema
    sys.modules["langchain.retrievers"] = fake_retrievers
    # dummy redis module
    fake_redis_mod = types.ModuleType("src.db.redisHelper")
    fake_redis_mod.RedisHelper = type("DummyRedisHelper", (), {})
    sys.modules["src.db.redisHelper"] = fake_redis_mod

    # Now import the module under test and create test client
    import importlib
    # import the package and submodule so tests can reference routes.process_document_v2
    routes = importlib.import_module('routes')
    importlib.import_module('routes.process_document_v2')
    from fastapi.testclient import TestClient
    from main import app as main_app
    client = TestClient(main_app)

def tearDownModule():
    # remove fakes to avoid affecting other tests
    for name in ["snowflake", "snowflake.connector", "src.auth.aws", "src.db.redisHelper", "langchain", "langchain.schema", "langchain.retrievers"]:
        if name in sys.modules:
            del sys.modules[name]

class TestProcessDocumentV2(unittest.TestCase):
    @patch('routes.process_document_v2.AWSClass')
    @patch('routes.process_document_v2.RedisHelper')
    @patch('routes.process_document_v2.Chains')
    @patch('routes.process_document_v2.load_document')
    @patch('routes.process_document_v2.sf_ext_start')
    @patch('routes.process_document_v2.sf_update_history')
    @patch('routes.process_document_v2.sf_ext_failed')
    @patch('routes.process_document_v2.sf_gen_start')
    @patch('routes.process_document_v2.sf_gen_failed')
    @patch('routes.process_document_v2.sf_gen_complete')
    def test_process_document_success(self, mock_gen_complete, mock_gen_failed, mock_gen_start, mock_ext_failed, mock_update_history, mock_ext_start, mock_load_document, mock_chains, mock_redis, mock_aws):
        # Mock AWS S3 client and session
        mock_s3 = MagicMock()
        mock_session = MagicMock()
        mock_aws.return_value.get_boto3_session.return_value = mock_session
        mock_session.client.return_value = mock_s3
        mock_session.resource.return_value.Object.return_value.put.return_value = None
        mock_s3.download_file.return_value = None
        # Mock Chains and document loading
        mock_chains.return_value.extract_questions_from_document.return_value = '[{"question": "Q1", "question_type": "text"}]'
        mock_chains.return_value.question_answer.return_value = 'A1'
        mock_load_document.return_value = [MagicMock(page_content="doc text")]
        # Mock Redis
        mock_redis.return_value.get_memory_recent.return_value = []
        mock_redis.return_value.add_memory_entry.return_value = None
        # Send request
        payload = {"s3_path": "bucket/input/test.docx", "submission_id": 123}
        response = client.post("/process_document_v2", json=payload)
        self.assertEqual(response.status_code, 200)
        self.assertIn("output_s3_path", response.json())

    @patch('routes.process_document_v2.AWSClass')
    def test_process_document_error(self, mock_aws):
        # Simulate S3 download error
        mock_s3 = MagicMock()
        mock_session = MagicMock()
        mock_aws.return_value.get_boto3_session.return_value = mock_session
        mock_session.client.return_value = mock_s3
        mock_s3.download_file.side_effect = Exception("S3 error")
        payload = {"s3_path": "bucket/input/test.docx", "submission_id": 123}
        response = client.post("/process_document_v2", json=payload)
        self.assertEqual(response.status_code, 500)
        self.assertIn("error", response.text.lower())

    @patch('routes.process_document_v2.AWSClass')
    def test_file_extension_handling(self, mock_aws):
        """Test handling of various file extensions"""
        mock_s3 = MagicMock()
        mock_session = MagicMock()
        mock_aws.return_value.get_boto3_session.return_value = mock_session
        mock_session.client.return_value = mock_s3
        mock_s3.download_file.return_value = None
        mock_s3.upload_file.return_value = None

        # Test each extension
        for test_case in [
            {'input': 'test.docx', 'expected': 'test.json'},
            {'input': 'test.pdf', 'expected': 'test.json'},
            {'input': 'test.xlsx', 'expected': 'test.json'},
            {'input': 'test.xls', 'expected': 'test.json'},
            {'input': 'test.txt', 'expected': 'test.txt'},  # Unknown extensions stay as-is
        ]:
            payload = {"s3_path": f"bucket/input/{test_case['input']}", "submission_id": 123}
            response = client.post("/process_document_v2", json=payload)
            self.assertEqual(response.status_code, 200)
            output_path = response.json()["output_s3_path"]
            expected = test_case['expected'].replace('test', 'bucket/output/test')
            self.assertEqual(output_path, expected)

    @patch('routes.process_document_v2.AWSClass')
    @patch('routes.process_document_v2.sf_gen_failed')
    @patch('routes.process_document_v2.sf_ext_start')
    @patch('routes.process_document_v2.sf_update_history')
    @patch('routes.process_document_v2.sf_ext_failed')
    @patch('routes.process_document_v2.load_document')
    def test_empty_document_handling(self, mock_load, mock_ext_failed, mock_update_history, mock_ext_start, mock_gen_failed, mock_aws):
        """Test handling empty document case"""
        # Mock AWS
        mock_s3 = MagicMock()
        mock_session = MagicMock()
        mock_aws.return_value.get_boto3_session.return_value = mock_session
        mock_session.client.return_value = mock_s3
        mock_session.resource.return_value.Object.return_value.put.return_value = None

        # Mock empty document
        mock_load.return_value = []

        # Run process and verify
        routes.process_document_v2.process_llm_and_upload(
            "temp.docx", "bucket", "output.json", "key", 123
        )
        mock_ext_failed.assert_called_with(123)

    @patch('routes.process_document_v2.AWSClass')
    @patch('routes.process_document_v2.sf_gen_complete')
    def test_cleanup_error_handling(self, mock_gen_complete, mock_aws):
        """Test error handling during final cleanup"""
        # Mock AWS
        mock_s3 = MagicMock()
        mock_session = MagicMock()
        mock_aws.return_value.get_boto3_session.return_value = mock_session
        mock_session.client.return_value = mock_s3
        mock_session.resource.return_value.Object.return_value.put.return_value = None

        # Use AsyncMock for async methods and tempfile for files to avoid OS-specific chmod
        from unittest.mock import AsyncMock
        import tempfile
        import routes.process_document_v2 as pdv2

        # Mock chains and async methods
        mock_chain_inst = MagicMock()
        mock_chain_inst.extract_questions_from_document = AsyncMock(return_value='[{"question": "test?"}]')
        mock_chain_inst.question_answer = AsyncMock(return_value="answer")

        # Create temporary files for the test and a backup questions file
        tf = tempfile.NamedTemporaryFile(suffix='.docx', delete=False)
        temp_file = tf.name
        tf.close()
        questions_backup = temp_file.rsplit('.', 1)[0] + '_questions.json'
        with open(questions_backup, 'w') as f:
            f.write('[]')

        # Patch Chains and load_document
        try:
            with patch('routes.process_document_v2.Chains', return_value=mock_chain_inst), \
                 patch('routes.process_document_v2.load_document', return_value=[MagicMock(page_content="test")]), \
                 patch('routes.process_document_v2.os.remove', side_effect=Exception('remove fail')):

                routes.process_document_v2.process_llm_and_upload(
                    temp_file, "bucket", "output.json", "key", 123
                )

                # Verify we still marked it complete despite cleanup error
                mock_gen_complete.assert_called_with(123)
        finally:
            # Cleanup our test files if they exist
            try:
                os.remove(temp_file)
            except Exception:
                pass
            try:
                os.remove(questions_backup)
            except Exception:
                pass

    @patch('routes.process_document_v2.AWSClass')
    @patch('routes.process_document_v2.RedisHelper')
    def test_redis_errors_in_question_answer(self, mock_redis, mock_aws):
        """Test handling of Redis errors during question answering"""
        # Mock AWS
        mock_s3 = MagicMock()
        mock_session = MagicMock()
        mock_aws.return_value.get_boto3_session.return_value = mock_session
        mock_session.client.return_value = mock_s3
        mock_session.resource.return_value.Object.return_value.put.return_value = None

        # Mock Redis failure
        mock_redis.return_value.get_memory_recent.side_effect = Exception("redis error")

        # Setup async event loop
        import asyncio
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        try:
            # Mock chains and document
            mock_chains = MagicMock()
            async def mock_extract(*args, **kwargs):
                return '[{"question": "test?"}]'
            async def mock_qa(*args, **kwargs):
                return "answer"
            mock_chains.extract_questions_from_document.side_effect = mock_extract
            mock_chains.question_answer.side_effect = mock_qa

            with patch('routes.process_document_v2.Chains', return_value=mock_chains), \
                 patch('routes.process_document_v2.load_document', return_value=[MagicMock(page_content="test")]):
                
                routes.process_document_v2.process_llm_and_upload(
                    "temp.docx", "bucket", "output.json", "key", 123
                )

                # Verify Redis error was handled
                mock_redis.return_value.get_memory_recent.assert_called_once()

        finally:
            loop.close()
            asyncio.set_event_loop(None)

    @patch('routes.process_document_v2.AWSClass')
    @patch('routes.process_document_v2.sf_gen_failed')
    @patch('routes.process_document_v2.sf_ext_start')
    @patch('routes.process_document_v2.sf_update_history')
    @patch('routes.process_document_v2.sf_ext_failed')
    def test_question_extraction_error_handling(self, mock_ext_failed, mock_update_history, mock_ext_start, mock_gen_failed, mock_aws):
        """Test handling of question extraction errors and retry logic"""
        
        # Mock AWS
        mock_s3 = MagicMock()
        mock_session = MagicMock()
        mock_aws.return_value.get_boto3_session.return_value = mock_session
        mock_session.client.return_value = mock_s3
        mock_session.resource.return_value.Object.return_value.put.return_value = None

        # Create a real event loop
        import asyncio
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        try:
            # Mock Chains
            mock_chains = MagicMock()
            async def extract_error(*args, **kwargs):
                raise Exception("extraction error")
            mock_chains.extract_questions_from_document.side_effect = extract_error

            with patch('routes.process_document_v2.Chains', return_value=mock_chains), \
                 patch('routes.process_document_v2.load_document', return_value=[MagicMock(page_content="test")]):
                
                # Test retry path
                with patch('builtins.open', MagicMock()) as mock_file:
                    mock_file.side_effect = FileNotFoundError()
                    routes.process_document_v2.process_llm_and_upload(
                        "temp.docx", "bucket", "output.json", "key", 123,
                        retry_from_generation=True
                    )
                
                mock_gen_failed.assert_called_with(123)

        finally:
            loop.close()
            asyncio.set_event_loop(None)

    @patch('routes.process_document_v2.sf_ext_failed')
    @patch('routes.process_document_v2.load_document')
    def test_empty_document(self, mock_load_document, mock_ext_failed):
        """Test handling of empty document"""
        mock_load_document.return_value = None
        routes.process_document_v2.process_llm_and_upload(
            "temp.docx", "bucket", "output.json", "key", 123
        )
        mock_ext_failed.assert_called_once_with(123)

    #@patch('routes.process_document_v2.Chains')
    #@patch('routes.process_document_v2.load_document')
    #@patch('routes.process_document_v2.sf_gen_failed')
    #@patch('routes.process_document_v2.os.path.exists')
    # def test_question_extraction_failure_no_backup(self, mock_exists, mock_gen_failed, mock_load_document, mock_chains):
    #     """Test failure during question extraction with no backup available"""
    #     mock_load_document.return_value = [MagicMock(page_content="doc text")]
    #     mock_chains.return_value.extract_questions_from_document.side_effect = Exception("extraction error")
    #     mock_exists.return_value = False
        
    #     routes.process_document_v2.process_llm_and_upload(
    #         "temp.docx", "bucket", "output.json", "key", 123
    #     )
    #     mock_gen_failed.assert_called_with(123)

    #@patch('routes.process_document_v2.Chains')
    #@patch('routes.process_document_v2.load_document')
    #@patch('routes.process_document_v2.sf_gen_failed')
    #@patch('routes.process_document_v2.os.path.exists')
    # def test_backup_load_failure(self, mock_exists, mock_gen_failed, mock_load_document, mock_chains):
    #     """Test failure when loading backup questions"""
    #     mock_load_document.return_value = [MagicMock(page_content="doc text")]
    #     mock_chains.return_value.extract_questions_from_document.side_effect = Exception("extraction error")
    #     mock_exists.return_value = True  # backup exists but can't be loaded
        
    #     with patch("builtins.open", mock_open()) as mock_file:
    #         mock_file.side_effect = Exception("file error")
    #         routes.process_document_v2.process_llm_and_upload(
    #             "temp.docx", "bucket", "output.json", "key", 123, retry_from_generation=True
    #         )
    #     mock_gen_failed.assert_called_with(123)

    @patch('routes.process_document_v2.Chains')
    @patch('routes.process_document_v2.load_document')
    @patch('routes.process_document_v2.sf_gen_failed')
    def test_question_answering_error(self, mock_gen_failed, mock_load_document, mock_chains):
        """Test error during question answering using AsyncMock"""
        from unittest.mock import AsyncMock
        # Setup
        mock_load_document.return_value = [MagicMock(page_content="doc text")]

        mock_chain_inst = MagicMock()
        mock_chain_inst.extract_questions_from_document = AsyncMock(return_value='[{"question": "Q1"}]')
        mock_chain_inst.question_answer = AsyncMock(side_effect=Exception("qa error"))
        mock_chains.return_value = mock_chain_inst

        # Run
        routes.process_document_v2.process_llm_and_upload(
            "temp.docx", "bucket", "output.json", "key", 123
        )

        # Expect generation failed handler called due to QA error
        mock_gen_failed.assert_called_with(123)

    #@patch('routes.process_document_v2.sf_gen_failed')
    #@patch('routes.process_document_v2.load_document')
    #@patch('routes.process_document_v2.sf_ext_failed')
    # def test_final_retry_failure(self, mock_ext_failed, mock_load_document, mock_gen_failed):
    #     """Test final retry failure handling"""
    #     mock_load_document.return_value = [MagicMock(page_content="doc text")]
    #     # First call fails during extraction
    #     mock_load_document.side_effect = [None, Exception("retry failed")]
        
    #     routes.process_document_v2.process_llm_and_upload(
    #         "temp.docx", "bucket", "output.json", "key", 123
    #     )
    #     mock_ext_failed.assert_called_with(123)

    # def test_process_llm_and_upload_multiple_choice_and_sanitize(self):
    #     # Prepare temp paths
    #     temp_file = "temp_testfile.docx"
    #     # Ensure no leftover backup
    #     try:
    #         import os
    #         backup = temp_file.rsplit('.', 1)[0] + '_questions.json'
    #         if os.path.exists(backup):
    #             os.remove(backup)
    #     except Exception:
    #         pass

    #     # Mock Chains with async methods
    #     class MockChains:
    #         async def extract_questions_from_document(self, path):
    #             return '[{"question": "ChoiceQ", "question_type": "multiple_choice", "choices": ["Yes","No"]}]'

    #         async def question_answer(self, docs, question_text, chat_history):
    #             # include followup and html tags to trigger sanitize
    #             return 'Yes <followup>inner</followup> <b>more</b>'

    #     # Patch dependencies directly on the module
    #     import routes.process_document_v2 as pdv2
    #     pdv2.Chains = MockChains
    #     pdv2.load_document = lambda path: [types.SimpleNamespace(page_content='doc', metadata={})]
    #     pdv2.RedisHelper = lambda: types.SimpleNamespace(get_memory_recent=lambda k, n=3: [], add_memory_entry=lambda *a, **k: None)
    #     # Patch AWSClass to provide session.resource().Object().put
        # class MockS3Object:
        #     def put(self, Body=None):
        #         MockS3Object.put_called = True

        # class MockResource:
        #     def Object(self, bucket, key):
        #         return MockS3Object()

        # class MockSession:
        #     def resource(self, name, region_name=None, verify=None):
        #         return MockResource()

        # class MockAWS:
        #     region = 'us-west-2'
        #     def get_boto3_session(self):
        #         return MockSession()

        # pdv2.AWSClass = MockAWS
        # # Patch sf helpers to no-op
        # pdv2.sf_gen_start = lambda sid: None
        # pdv2.sf_gen_complete = lambda sid: None
        # pdv2.sf_update_history = lambda sid: None
        # pdv2.sf_ext_start = lambda sid: None
        # pdv2.sf_ext_complete = lambda sid: None
        # pdv2.sf_ext_failed = lambda sid: None
        # pdv2.sf_gen_failed = lambda sid: None

        # # Call the function under test
        # pdv2.process_llm_and_upload(temp_file, 'bucket', 'bucket/output/test.json', 'bucket/input/test.docx', 999)

        # # Verify put was called
        # assert getattr(MockS3Object, 'put_called', False) is True

#     def test_process_llm_and_upload_retry_loads_backup_questions(self):
#         # Create a backup questions file
#         temp_file = "temp_retry.docx"
#         backup_path = temp_file.rsplit('.', 1)[0] + '_questions.json'
#         import json, os
#         questions = [{"question": "Q1", "question_type": "text"}]
#         with open(backup_path, 'w') as f:
#             json.dump(questions, f)

#         # Prepare mocks similar to previous test
#         class MockChains2:
#             async def question_answer(self, docs, question_text, chat_history):
#                 return 'Answer text'

#         import routes.process_document_v2 as pdv2
#         pdv2.Chains = MockChains2
#         pdv2.load_document = lambda path: [types.SimpleNamespace(page_content='doc', metadata={})]
#         pdv2.RedisHelper = lambda: None

#         class MockS3Object2:
#             def put(self, Body=None):
#                 MockS3Object2.put_called = True

#         class MockResource2:
#             def Object(self, bucket, key):
#                 return MockS3Object2()

#         class MockSession2:
#             def resource(self, name, region_name=None, verify=None):
#                 return MockResource2()

#         class MockAWS2:
#             region = 'us-west-2'
#             def get_boto3_session(self):
#                 return MockSession2()

#         pdv2.AWSClass = MockAWS2
#         # Patch sf helpers to no-op
#         pdv2.sf_gen_start = lambda sid: None
#         pdv2.sf_gen_complete = lambda sid: None
#         pdv2.sf_update_history = lambda sid: None
#         pdv2.sf_ext_start = lambda sid: None
#         pdv2.sf_ext_complete = lambda sid: None
#         pdv2.sf_ext_failed = lambda sid: None
#         pdv2.sf_gen_failed = lambda sid: None

#         # Run retry path
#         pdv2.process_llm_and_upload(temp_file, 'bucket', 'bucket/output/retry.json', 'bucket/input/retry.docx', 1001, retry_from_generation=True)

#         # Verify put was called
#         assert getattr(MockS3Object2, 'put_called', False) is True

#     def test_process_document_extension_handling(self):
#         # Test that various input extensions are converted to .json in the output path
#         import routes.process_document_v2 as pdv2

#         class MockS3:
#             def download_file(self, bucket, key, dest):
#                 return None
#             def upload_file(self, local, bucket, key):
#                 # emulate successful upload
#                 return None

#         class MockSession:
#             def client(self, *args, **kwargs):
#                 return MockS3()
#             def resource(self, *args, **kwargs):
#                 return None

#         class MockAWS:
#             region = 'us-west-2'
#             def get_boto3_session(self):
#                 return MockSession()

#         pdv2.AWSClass = MockAWS

#         # try multiple extensions
#         for ext in ('.docx', '.pdf', '.xlsx', '.xls'):
#             s3_path = f'bucket/input/test{ext}'
#             resp = client.post('/process_document_v2', json={"s3_path": s3_path, "submission_id": 10})
#             assert resp.status_code == 200
#             out = resp.json().get('output_s3_path')
#             assert out is not None
#             # ensure '/output/' used and extension normalized to .json
#             assert '/output/' in out
#             assert out.lower().endswith('.json')

#     def test_process_llm_and_upload_empty_docs_marks_failed(self):
#         # If load_document returns empty, process should mark extraction failed and return None
#         import routes.process_document_v2 as pdv2
#         called = {"sf_ext_failed": False}

#         pdv2.load_document = lambda path: []
#         def mark_failed(sid):
#             called['sf_ext_failed'] = True
#         pdv2.sf_ext_failed = mark_failed

#         res = pdv2.process_llm_and_upload('temp_empty.docx', 'bucket', 'bucket/output/empty.json', 'bucket/input/empty.docx', 55)
#         assert res is None
#         assert called['sf_ext_failed'] is True

#     def test_process_llm_and_upload_retry_with_provided_questions(self):
#         # When retry_from_generation=True and extracted_questions provided, function should use them
#         import routes.process_document_v2 as pdv2

#         # Mock Chains for answering
#         class MockChains3:
#             async def question_answer(self, docs, question_text, chat_history):
#                 return 'ok answer'

#         pdv2.Chains = MockChains3
#         pdv2.load_document = lambda path: [types.SimpleNamespace(page_content='doc', metadata={})]

#         # AWS mocks for upload
#         class MockS3Obj3:
#             def put(self, Body=None):
#                 MockS3Obj3.put_called = True

#         class MockRes3:
#             def Object(self, bucket, key):
#                 return MockS3Obj3()

#         class MockSess3:
#             def resource(self, name, region_name=None, verify=None):
#                 return MockRes3()

#         class MockAWS3:
#             region = 'us-west-2'
#             def get_boto3_session(self):
#                 return MockSess3()

#         pdv2.AWSClass = MockAWS3
#         # no redis
#         pdv2.RedisHelper = lambda: None
#         # patch sf helpers
#         pdv2.sf_gen_start = lambda sid: None
#         pdv2.sf_gen_complete = lambda sid: None
#         pdv2.sf_update_history = lambda sid: None

#         extracted_qs = [{"question": "Qretry", "question_type": "text"}]
#         pdv2.process_llm_and_upload('temp_retry2.docx', 'bucket', 'bucket/output/retry2.json', 'bucket/input/retry2.docx', 77, retry_from_generation=True, extracted_questions=extracted_qs)
#         assert getattr(MockS3Obj3, 'put_called', False) is True

#     def test_process_document_validation_error(self):
#         # Missing required fields
#         payload = {"submission_id": 123}
#         response = client.post("/process_document_v2", json=payload)
#         self.assertEqual(response.status_code, 422)

#     # def test_extract_questions_failure_triggers_retry_and_no_backup(self):
#     #     # Chains.extract_questions_from_document raises -> should call sf_gen_failed during retry
#     #     import routes.process_document_v2 as pdv2
#     #     import types

#     #     temp_file = 'temp_fail.docx'

#     #     pdv2.load_document = lambda path: [types.SimpleNamespace(page_content='doc', metadata={})]

#     #     class MockChainsFail:
#     #         async def extract_questions_from_document(self, path):
#     #             raise Exception('generation failure')

#     #     pdv2.Chains = MockChainsFail

#     #     called = {'sf_gen_failed': 0}
#     #     def mark_failed(sid):
#     #         called['sf_gen_failed'] += 1
#     #     pdv2.sf_gen_failed = mark_failed
#     #     pdv2.sf_ext_start = lambda sid: None
#     #     pdv2.sf_ext_complete = lambda sid: None
#     #     pdv2.sf_update_history = lambda sid: None

#     #     # minimal AWS mock for upload (should not be reached)
#     #     class MockS3Obj:
#     #         def put(self, Body=None):
#     #             MockS3Obj.put_called = True
#     #     class MockRes:
#     #         def Object(self, bucket, key):
#     #             return MockS3Obj()
#     #     class MockSess:
#     #         def resource(self, *a, **k):
#     #             return MockRes()
#     #     class MockAWS:
#     #         region = 'us-east-1'
#     #         def get_boto3_session(self):
#     #             return MockSess()
#     #     pdv2.AWSClass = MockAWS

#     #     # Run
#     #     pdv2.process_llm_and_upload(temp_file, 'bucket', 'bucket/output/f.json', 'input/key', 900)

#     #     assert called['sf_gen_failed'] >= 1

#     def test_retry_backup_invalid_json_marks_failed(self):
#         import routes.process_document_v2 as pdv2
#         import types, os

#         temp_file = 'temp_badbackup.docx'
#         backup = temp_file.rsplit('.',1)[0] + '_questions.json'
#         with open(backup, 'w') as f:
#             f.write('not a json')

#         pdv2.load_document = lambda path: [types.SimpleNamespace(page_content='doc', metadata={})]

#         called = {'sf_gen_failed': False}
#         pdv2.sf_gen_failed = lambda sid: called.__setitem__('sf_gen_failed', True)

#         # AWS mock
#         class MockS3Obj2:
#             def put(self, Body=None):
#                 MockS3Obj2.put_called = True
#         class MockRes2:
#             def Object(self, bucket, key):
#                 return MockS3Obj2()
#         class MockSess2:
#             def resource(self, *a, **k):
#                 return MockRes2()
#         class MockAWS2:
#             region = 'us-east-1'
#             def get_boto3_session(self):
#                 return MockSess2()
#         pdv2.AWSClass = MockAWS2

#         # Run retry path (no extracted_questions) so it tries to load backup and fails JSON parse
#         pdv2.process_llm_and_upload(temp_file, 'bucket', 'bucket/output/x.json', 'input/key', 901, retry_from_generation=True)

#         assert called['sf_gen_failed'] is True
#         try:
#             os.remove(backup)
#         except Exception:
#             pass

#     def test_retry_empty_docs_marks_failed(self):
#         import routes.process_document_v2 as pdv2
#         import types

#         temp_file = 'temp_retry_empty.docx'
#         backup = temp_file.rsplit('.',1)[0] + '_questions.json'
#         with open(backup, 'w') as f:
#             json.dump([{"question":"Q"}], f)

#         pdv2.load_document = lambda path: []

#         called = {'sf_gen_failed': False}
#         pdv2.sf_gen_failed = lambda sid: called.__setitem__('sf_gen_failed', True)

#         class MockS3Obj3:
#             def put(self, Body=None):
#                 MockS3Obj3.put_called = True
#         class MockRes3:
#             def Object(self, bucket, key):
#                 return MockS3Obj3()
#         class MockSess3:
#             def resource(self, *a, **k):
#                 return MockRes3()
#         class MockAWS3:
#             region = 'us-east-1'
#             def get_boto3_session(self):
#                 return MockSess3()
#         pdv2.AWSClass = MockAWS3

#         pdv2.process_llm_and_upload(temp_file, 'bucket', 'bucket/output/x2.json', 'input/key', 902, retry_from_generation=True)

#         assert called['sf_gen_failed'] is True
#         try:
#             os.remove(backup)
#         except Exception:
#             pass

#     def test_redis_get_memory_recent_raises_does_not_crash(self):
#         import routes.process_document_v2 as pdv2
#         import types

#         temp_file = 'temp_redis.docx'
#         pdv2.load_document = lambda path: [types.SimpleNamespace(page_content='doc', metadata={})]

#         class BrokenRedis:
#             def __init__(self):
#                 pass
#             def get_memory_recent(self, *a, **k):
#                 raise Exception('redis error')
#             def add_memory_entry(self, *a, **k):
#                 pass

#         pdv2.RedisHelper = BrokenRedis

#         class MockS3Obj4:
#             def put(self, Body=None):
#                 MockS3Obj4.put_called = True
#         class MockRes4:
#             def Object(self, bucket, key):
#                 return MockS3Obj4()
#         class MockSess4:
#             def resource(self, *a, **k):
#                 return MockRes4()
#         class MockAWS4:
#             region = 'us-east-1'
#             def get_boto3_session(self):
#                 return MockSess4()
#         pdv2.AWSClass = MockAWS4

#         # Chains answering
#         class MockChains4:
#             async def question_answer(self, docs, question_text, chat_history):
#                 return 'ans'
#         pdv2.Chains = MockChains4

#         # Provide questions via extracted_questions
#         qs = [{"question":"Q","question_type":"text"}]
#         pdv2.process_llm_and_upload(temp_file, 'bucket', 'bucket/output/redis.json', 'input/key', 903, retry_from_generation=True, extracted_questions=qs)

#         assert getattr(MockS3Obj4, 'put_called', False) is True

#     def test_sanitize_exception_and_cleanup_remove_exception(self):
#         # Ensure sanitize raises (patch re.sub) and os.remove raises during cleanup
#         import routes.process_document_v2 as pdv2
#         import types, re, os

#         temp_file = 'temp_sanitize.docx'
#         # create a backup questions file so cleanup will attempt to remove it
#         backup = temp_file.rsplit('.', 1)[0] + '_questions.json'
#         with open(backup, 'w') as f:
#             json.dump([{"question": "Q"}], f)

#         pdv2.load_document = lambda path: [types.SimpleNamespace(page_content='doc', metadata={})]

#         class MockChains5:
#             async def question_answer(self, docs, question_text, chat_history):
#                 return 'Answer with <followup>inner</followup>'

#         pdv2.Chains = MockChains5

#         # Patch re.sub to raise to exercise sanitize try/except
#         original_re_sub = pdv2.re.sub
#         def raiser(*a, **k):
#             raise Exception('re error')
#         pdv2.re.sub = raiser

#         # Patch os.remove to raise
#         original_remove = os.remove
#         def remove_raiser(p):
#             raise Exception('remove fail')
#         os.remove = remove_raiser

#         # AWS mock for upload
#         class MockS3Obj5:
#             def put(self, Body=None):
#                 MockS3Obj5.put_called = True
#                 MockS3Obj5.last_body = Body
#         class MockRes5:
#             def Object(self, bucket, key):
#                 return MockS3Obj5()
#         class MockSess5:
#             def resource(self, *a, **k):
#                 return MockRes5()
#         class MockAWS5:
#             region = 'us-east-1'
#             def get_boto3_session(self):
#                 return MockSess5()
#         pdv2.AWSClass = MockAWS5

#         # run
#         pdv2.process_llm_and_upload(temp_file, 'bucket', 'bucket/output/s.json', 'input/key', 910, retry_from_generation=True, extracted_questions=[{"question":"Q"}])

#         assert getattr(MockS3Obj5, 'put_called', False) is True

#         # restore
#         pdv2.re.sub = original_re_sub
#         os.remove = original_remove
#         try:
#             os.remove(backup)
#         except Exception:
#             pass

#     def test_per_question_answer_exception_records_error_in_output(self):
#         import routes.process_document_v2 as pdv2
#         import types

#         temp_file = 'temp_qaerr.docx'
#         pdv2.load_document = lambda path: [types.SimpleNamespace(page_content='doc', metadata={})]

#         class MockChainsErr:
#             async def question_answer(self, docs, question_text, chat_history):
#                 raise Exception('qa error')

#         pdv2.Chains = MockChainsErr

#         class MockS3Obj6:
#             def put(self, Body=None):
#                 MockS3Obj6.put_called = True
#                 MockS3Obj6.last_body = Body
#         class MockRes6:
#             def Object(self, bucket, key):
#                 return MockS3Obj6()
#         class MockSess6:
#             def resource(self, *a, **k):
#                 return MockRes6()
#         class MockAWS6:
#             region = 'us-east-1'
#             def get_boto3_session(self):
#                 return MockSess6()
#         pdv2.AWSClass = MockAWS6

#         qs = [{"question":"Qerr","question_type":"text"}]
#         pdv2.process_llm_and_upload(temp_file, 'bucket', 'bucket/output/err.json', 'input/key', 920, retry_from_generation=True, extracted_questions=qs)

#         assert getattr(MockS3Obj6, 'put_called', False) is True
#         body = MockS3Obj6.last_body.decode('utf-8')
#         assert 'Error generating answer' in body or 'qa error' in body

    # def test_redis_memory_history_is_used_in_chat_history(self):
    #     import routes.process_document_v2 as pdv2
    #     import types

    #     temp_file = 'temp_mem.docx'
    #     pdv2.load_document = lambda path: [types.SimpleNamespace(page_content='doc', metadata={})]

    #     class MockChainsMem:
    #         def __init__(self):
    #             self.captured = []
    #         async def question_answer(self, docs, question_text, chat_history):
    #             self.captured.append(chat_history)
    #             return 'ans'

    #     chains_inst = MockChainsMem()
    #     pdv2.Chains = lambda: chains_inst

    #     class RedisWithHistory:
    #         def get_memory_recent(self, key, n=3):
    #             return [{'question':'Qp','answer':'Ap'}]
    #         def add_memory_entry(self, *a, **k):
    #             pass
    #     pdv2.RedisHelper = RedisWithHistory

    #     class MockS3Obj7:
    #         def put(self, Body=None):
    #             MockS3Obj7.put_called = True
    #     class MockRes7:
    #         def Object(self, bucket, key):
    #             return MockS3Obj7()
    #     class MockSess7:
    #         def resource(self, *a, **k):
    #             return MockRes7()
    #     class MockAWS7:
    #         region = 'us-east-1'
    #         def get_boto3_session(self):
    #             return MockSess7()
    #     pdv2.AWSClass = MockAWS7

    #     qs = [{"question":"Q1","question_type":"text"}]
    #     pdv2.process_llm_and_upload(temp_file, 'bucket', 'bucket/output/mem.json', 'input/key', 930, retry_from_generation=True, extracted_questions=qs)

    #     # ensure chat_history was passed and includes previous QA
    #     assert chains_inst.captured
    #     assert 'Qp' in chains_inst.captured[0]

if __name__ == '__main__':
    unittest.main()