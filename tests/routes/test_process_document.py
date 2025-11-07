import sys
import types
import unittest
from fastapi.testclient import TestClient

# Shim langchain.schema used by src.utils.helper to avoid import errors
fake_langchain = types.ModuleType("langchain")
fake_schema = types.ModuleType("langchain.schema")
class DummyDoc:
    def __init__(self, *args, **kwargs):
        self.page_content = kwargs.get('page_content', '')
        self.metadata = kwargs.get('metadata', {})
fake_schema.Document = DummyDoc

# We'll install fakes in setUpModule to avoid masking real modules at collection time
fake_model = types.ModuleType("src.services.model")

def install_chat_class(chat_class):
    fake_model.Chat = chat_class


def setUpModule():
    # Install fake modules needed for this test module's runtime
    import sys
    # langchain fakes
    sys.modules["langchain"] = fake_langchain
    sys.modules["langchain.schema"] = fake_schema
    # shim redis and services
    fake_redis_mod = types.ModuleType("src.db.redisHelper")
    class DummyRedis:
        def get_disabled_conversation(self, *a, **k):
            return False
        def get_conversation_recent(self, *a, **k):
            return []
        def add_conversation(self, *a, **k):
            return None
        def disable_conversation(self, *a, **k):
            return None
    fake_redis_mod.RedisHelper = DummyRedis
    sys.modules["src.db.redisHelper"] = fake_redis_mod
    sys.modules["src.services.model"] = fake_model


def tearDownModule():
    import sys
    for name in ["langchain", "langchain.schema", "src.db.redisHelper", "src.services.model"]:
        if name in sys.modules:
            del sys.modules[name]

class TestProcessDocumentEndpoint(unittest.TestCase):
    def setUp(self):
        # default dummy Chat that returns 200
        class DummyChat:
            def __init__(self, user_id, conversation_id, chat_type):
                pass

            async def process_docs(self, questions):
                return [{"question": q.question if hasattr(q, 'question') else str(q), "answer": "ok", "status_code": 200} for q in questions]

        install_chat_class(DummyChat)
        # Ensure the already-imported routes.process_document uses this DummyChat
        try:
            import routes.process_document as pd
            pd.Chat = DummyChat
        except Exception:
            pass

        # import app after shim
        from main import app
        self.client = TestClient(app)


    def test_process_document_success(self):
        payload = {"questions": [{"question": "What is X?"}]}
        resp = self.client.post('/process_document', json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn('results', data)
        self.assertEqual(data['results'][0]['status_code'], 200)

    def test_process_document_returns_400_if_any_bad(self):
        # install Chat that returns one 400
        class DummyChat400:
            def __init__(self, user_id, conversation_id, chat_type):
                pass

            async def process_docs(self, questions):
                return [{"question": "q1", "answer": "", "status_code": 400}]
        import routes.process_document as pd
        pd.Chat = DummyChat400
        payload = {"questions": [{"question": "bad?"}]}
        resp = self.client.post('/process_document', json=payload)
        self.assertEqual(resp.status_code, 400)

    def test_process_document_returns_500_if_any_server_error(self):
        class DummyChat500:
            def __init__(self, user_id, conversation_id, chat_type):
                pass

            async def process_docs(self, questions):
                return [{"question": "q1", "answer": "err", "status_code": 500}]
        import routes.process_document as pd
        pd.Chat = DummyChat500
        payload = {"questions": [{"question": "err?"}]}
        resp = self.client.post('/process_document', json=payload)
        self.assertEqual(resp.status_code, 500)

    def test_process_document_exception_returns_500(self):
        class DummyChatRaise:
            def __init__(self, user_id, conversation_id, chat_type):
                pass

            async def process_docs(self, questions):
                raise Exception("boom")
        import routes.process_document as pd
        pd.Chat = DummyChatRaise
        payload = {"questions": [{"question": "err?"}]}
        resp = self.client.post('/process_document', json=payload)
        self.assertEqual(resp.status_code, 500)
