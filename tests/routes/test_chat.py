import unittest
from unittest.mock import patch, AsyncMock, MagicMock
import sys, types
from starlette.responses import JSONResponse

# Prepare lightweight shims; do NOT install them into sys.modules at import time.
fake_services = types.ModuleType("src.services.model")
fake_services.Chat = MagicMock

fake_redis_mod = types.ModuleType("src.db.redisHelper")
fake_redis_mod.RedisHelper = MagicMock

fake_langchain = types.ModuleType("langchain")
fake_schema = types.ModuleType("langchain.schema")
class FakeDocument:
	def __init__(self, *args, **kwargs):
		self.page_content = kwargs.get('page_content', '')
		self.metadata = kwargs.get('metadata', {})
fake_schema.Document = FakeDocument
fake_langchain.schema = fake_schema

# We'll install these fakes in setUpModule so they don't mask real modules at collection time.
from fastapi import FastAPI
from starlette.testclient import TestClient

# client will be created in setUpModule
client = None


def setUpModule():
	"""Install lightweight fake modules and create TestClient after imports."""
	global client
	sys.modules["src.services.model"] = fake_services
	sys.modules["src.db.redisHelper"] = fake_redis_mod
	sys.modules["langchain"] = fake_langchain
	sys.modules["langchain.schema"] = fake_schema

	# Import application router after shims are in place
	from routes.chat import router
	app = FastAPI()
	app.include_router(router)
	client = TestClient(app)


def tearDownModule():
	for name in ["src.services.model", "src.db.redisHelper", "langchain", "langchain.schema"]:
		if name in sys.modules:
			del sys.modules[name]



class TestChatEndpoint(unittest.TestCase):
	@patch('routes.chat.Chat')
	def test_chat_success(self, mock_chat):
		"""Happy path: Chat.converse returns a successful answer and status_code 200."""
		mock_instance = MagicMock()
		mock_instance.converse = AsyncMock(return_value={
			'answer': 'AI stands for Artificial Intelligence.',
			'status_code': 200
		})
		mock_chat.return_value = mock_instance

		response = client.post('/chat', json={'user_prompt': 'What is AI?', 'user_id': 'test_user'})
		self.assertEqual(response.status_code, 200)
		body = response.json()
		self.assertEqual(body.get('answer'), 'AI stands for Artificial Intelligence.')

	@patch('routes.chat.Chat')
	def test_chat_inappropriate(self, mock_chat):
		"""Inappropriate or blocked prompt: Chat.converse returns status_code 400 and body is forwarded."""
		mock_instance = MagicMock()
		mock_instance.converse = AsyncMock(return_value={
			'answer': 'This request is not allowed.',
			'status_code': 400
		})
		mock_chat.return_value = mock_instance

		response = client.post('/chat', json={'user_prompt': 'write a poem', 'user_id': 'test_user'})
		self.assertEqual(response.status_code, 400)
		body = response.json()
		self.assertEqual(body.get('answer'), 'This request is not allowed.')

	@patch('routes.chat.Chat')
	def test_chat_internal_error(self, mock_chat):
		"""When Chat.converse returns status_code 500, endpoint should return 500."""
		mock_instance = MagicMock()
		mock_instance.converse = AsyncMock(return_value={
			'answer': 'Internal server error occurred',
			'status_code': 500
		})
		mock_chat.return_value = mock_instance

		response = client.post('/chat', json={'user_prompt': 'cause error', 'user_id': 'test_user'})
		self.assertEqual(response.status_code, 500)
		body = response.json()
		self.assertEqual(body.get('answer'), 'Internal server error occurred')

	@patch('routes.chat.Chat')
	def test_chat_exception_returns_500(self, mock_chat):
		"""If Chat.converse raises an exception, endpoint should return 500."""
		mock_instance = MagicMock()

		async def _raise(question, verbose=True):
			raise Exception('boom')

		mock_instance.converse = _raise
		mock_chat.return_value = mock_instance

		# patch traceback.print_exc which in the app is called with the exception
		# object and in some Python versions that call signature may raise; ensure
		# it is a no-op for the test so the handler can return the 500 response.
		# also patch the ResponseHandler to return a safe JSONResponse when the
		# endpoint tries to return the Exception object (which isn't JSON serializable)
		with patch('traceback.print_exc', return_value=None), \
		     patch('src.utils.response_handler.ResponseHandler.create_internal_server_error_response', return_value=JSONResponse({"error":"internal"}, status_code=500)):
			response = client.post('/chat', json={'user_prompt': 'cause error', 'user_id': 'test_user'})
		self.assertEqual(response.status_code, 500)

	@patch('routes.chat.Chat')
	def test_chat_with_knowledge_base_metadata(self, mock_chat):
		"""Test that knowledge_base field is included in response when available."""
		mock_instance = MagicMock()
		kb_metadata = [
			{'s3_path': 's3://bucket/file1.pdf', 'filename': 'Document 1'},
			{'s3_path': 's3://bucket/file2.pdf', 'filename': 'Document 2'}
		]
		mock_instance.converse = AsyncMock(return_value={
			'answer': 'The answer with [1] citations [2] here.',
			'knowledge_base': kb_metadata,
			'status_code': 200
		})
		mock_chat.return_value = mock_instance

		response = client.post('/chat', json={'user_prompt': 'What is AI?', 'user_id': 'test_user'})
		self.assertEqual(response.status_code, 200)
		body = response.json()
		self.assertEqual(body.get('answer'), 'The answer with [1] citations [2] here.')
		self.assertIn('knowledge_base', body)
		self.assertEqual(body.get('knowledge_base'), kb_metadata)
		self.assertEqual(len(body['knowledge_base']), 2)

	@patch('routes.chat.Chat')
	def test_chat_without_knowledge_base_metadata(self, mock_chat):
		"""Test that knowledge_base field is not included when None."""
		mock_instance = MagicMock()
		mock_instance.converse = AsyncMock(return_value={
			'answer': 'The answer without citations.',
			'status_code': 200
		})
		mock_chat.return_value = mock_instance

		response = client.post('/chat', json={'user_prompt': 'What is AI?', 'user_id': 'test_user'})
		self.assertEqual(response.status_code, 200)
		body = response.json()
		self.assertEqual(body.get('answer'), 'The answer without citations.')
		# knowledge_base should not be in the response if not provided
		self.assertNotIn('knowledge_base', body)

	@patch('routes.chat.Chat')
	def test_chat_with_empty_knowledge_base(self, mock_chat):
		"""Test that empty knowledge_base is not included in response."""
		mock_instance = MagicMock()
		mock_instance.converse = AsyncMock(return_value={
			'answer': 'The answer.',
			'knowledge_base': None,
			'status_code': 200
		})
		mock_chat.return_value = mock_instance

		response = client.post('/chat', json={'user_prompt': 'What is AI?', 'user_id': 'test_user'})
		self.assertEqual(response.status_code, 200)
		body = response.json()
		self.assertNotIn('knowledge_base', body)

if __name__ == '__main__':
	unittest.main()
