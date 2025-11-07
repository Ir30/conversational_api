import pytest
from fastapi.testclient import TestClient
from fastapi import FastAPI
from unittest.mock import Mock, patch, AsyncMock
import io
import json
from langchain_core.documents import Document
from fastapi import UploadFile
import sys
from unittest.mock import MagicMock

# Prepare mocks but don't install them at import time
_fake_services = MagicMock()
_fake_aws = MagicMock()
_fake_retrievers = MagicMock()
_fake_langchain_aws = MagicMock()
_mock_redis_helper = MagicMock()
_mock_redis_module = MagicMock()
_mock_redis_module.RedisHelper = _mock_redis_helper

# Global client will be set by setup_module_fakes fixture
client = None

@pytest.fixture(scope="module", autouse=True)
def setup_module_fakes():
    """Install module-scoped fake modules and create TestClient after imports."""
    global client
    # Install fakes into sys.modules
    _saved = {}
    for name, mod in [
        ('src.services.model', _fake_services),
        ('src.auth.aws', _fake_aws),
        ('langchain.retrievers', _fake_retrievers),
        ('langchain_aws', _fake_langchain_aws),
        ('src.db.redisHelper', _mock_redis_module),
    ]:
        if name in sys.modules:
            _saved[name] = sys.modules[name]
        sys.modules[name] = mod

    # Import routes and create app/client after fakes are present
    from routes.extraction import router
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    yield

    # Restore saved modules
    for name in _saved:
        sys.modules[name] = _saved[name]
    for name in ['src.services.model', 'src.auth.aws', 'langchain.retrievers', 'langchain_aws', 'src.db.redisHelper']:
        if name not in _saved and name in sys.modules:
            del sys.modules[name]

@pytest.fixture
def mock_redis():
    with patch('routes.extraction.RedisHelper') as mock:
        redis_instance = Mock()
        mock.return_value = redis_instance
        yield redis_instance

@pytest.fixture
def mock_helper():
    with patch('routes.extraction.helper') as mock:
        yield mock

@pytest.fixture
def mock_chains():
    with patch('routes.extraction.Chains') as mock:
        chains_instance = Mock()
        chains_instance.extract_questions = AsyncMock()
        mock.return_value = chains_instance
        yield chains_instance
@pytest.fixture(autouse=True)
def mock_response_handler():
    with patch('routes.extraction.ResponseHandler.create_internal_server_error_response') as m:
        def _side(e):
            from fastapi.responses import JSONResponse
            return JSONResponse(content={"error": str(e)}, status_code=500)
        m.side_effect = _side
        yield m

async def mock_save_upload_file_tmp(upload_file: UploadFile) -> str:
    return "mock_path"

def create_test_file(filename, content=b"test content"):
    file = io.BytesIO(content)
    file.name = filename
    return {"file": file}

def test_extraction_unsupported_file_type(mock_helper):
    # Arrange
    test_file = io.BytesIO(b"test content")
    test_file.name = "test.txt"
    mock_helper.allowed_file.return_value = False

    # Act
    response = client.post(
        "/extraction",
        files={"file": ("test.txt", test_file, "text/plain")}
    )

    # Assert
    assert response.status_code == 400
    assert response.json() == "Unsupported file type"
    mock_helper.allowed_file.assert_called_once_with("test.txt")

def test_extraction_empty_document(mock_helper):
    # Arrange
    test_file = io.BytesIO(b"test content")
    test_file.name = "test.pdf"
    mock_helper.allowed_file.return_value = True
    mock_helper.load_document.return_value = []

    # Act
    response = client.post(
        "/extraction",
        files={"file": ("test.pdf", test_file, "application/pdf")}
    )

    # Assert
    assert response.status_code == 400
    assert response.json() == "File extraction failed: empty or corrupted document."
    mock_helper.load_document.assert_called_once()

def test_extraction_success_pdf(mock_helper, mock_chains):
    # Arrange
    test_file = io.BytesIO(b"test content")
    test_file.name = "test.pdf"
    mock_helper.allowed_file.return_value = True
    mock_helper.load_document.return_value = [
        Document(page_content="test content", metadata={"source": "test.pdf"})
    ]
    expected_questions = ["What is this?", "How does it work?"]
    mock_chains.extract_questions.return_value = json.dumps(expected_questions)

    # Act
    response = client.post(
        "/extraction",
        files={"file": ("test.pdf", test_file, "application/pdf")}
    )

    # Assert
    assert response.status_code == 200
    assert response.json() == {"questions": expected_questions}
    mock_helper.load_document.assert_called_once()
    mock_chains.extract_questions.assert_awaited_once()

def test_extraction_success_docx(mock_helper, mock_chains):
    # Arrange
    test_file = io.BytesIO(b"test content")
    test_file.name = "test.docx"
    mock_helper.allowed_file.return_value = True
    mock_helper.load_document.return_value = [
        Document(page_content="test content", metadata={"source": "test.docx"})
    ]
    expected_questions = ["What is the document about?", "Who wrote it?"]
    mock_chains.extract_questions.return_value = json.dumps(expected_questions)

    # Act
    response = client.post(
        "/extraction",
        files={"file": ("test.docx", test_file, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")}
    )

    # Assert
    assert response.status_code == 200
    assert response.json() == {"questions": expected_questions}
    mock_helper.load_document.assert_called_once()
    mock_chains.extract_questions.assert_awaited_once()

def test_extraction_success_xlsx(mock_helper, mock_chains):
    # Arrange
    test_file = io.BytesIO(b"test content")
    test_file.name = "test.xlsx"
    mock_helper.allowed_file.return_value = True
    mock_helper.load_document.return_value = [
        Document(page_content="test content", metadata={"source": "test.xlsx"})
    ]
    expected_questions = ["What data is in the spreadsheet?", "How many rows are there?"]
    mock_chains.extract_questions.return_value = json.dumps(expected_questions)

    # Act
    response = client.post(
        "/extraction",
        files={"file": ("test.xlsx", test_file, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}
    )

    # Assert
    assert response.status_code == 200
    assert response.json() == {"questions": expected_questions}
    mock_helper.load_document.assert_called_once()
    mock_chains.extract_questions.assert_awaited_once()

def test_extraction_document_load_error(mock_helper):
    # Arrange
    test_file = io.BytesIO(b"test content")
    test_file.name = "test.pdf"
    mock_helper.allowed_file.return_value = True
    mock_helper.load_document.side_effect = Exception("Failed to load document")

    # Act
    response = client.post(
        "/extraction",
        files={"file": ("test.pdf", test_file, "application/pdf")}
    )

    # Assert
    assert response.status_code == 500
    assert "Failed to load document" in str(response.json())

def test_extraction_chain_error(mock_helper, mock_chains):
    # Arrange
    test_file = io.BytesIO(b"test content")
    test_file.name = "test.pdf"
    mock_helper.allowed_file.return_value = True
    mock_helper.load_document.return_value = [
        Document(page_content="test content", metadata={"source": "test.pdf"})
    ]
    mock_chains.extract_questions.side_effect = Exception("Chain processing failed")

    # Act
    response = client.post(
        "/extraction",
        files={"file": ("test.pdf", test_file, "application/pdf")}
    )

    # Assert
    assert response.status_code == 500
    assert "Chain processing failed" in str(response.json())

def test_extraction_invalid_json_response(mock_helper, mock_chains):
    # Arrange
    test_file = io.BytesIO(b"test content")
    test_file.name = "test.pdf"
    mock_helper.allowed_file.return_value = True
    mock_helper.load_document.return_value = [
        Document(page_content="test content", metadata={"source": "test.pdf"})
    ]
    mock_chains.extract_questions.return_value = "invalid json"

    # Act
    response = client.post(
        "/extraction",
        files={"file": ("test.pdf", test_file, "application/pdf")}
    )

    # Assert
    assert response.status_code == 500
    assert "Expecting value" in str(response.json())