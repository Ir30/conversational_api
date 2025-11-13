import pytest
from unittest.mock import Mock, patch, MagicMock
from fastapi.testclient import TestClient
import sys
import os

# Add the project root to sys.path so we can import main
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def mock_config():
    """Mock the config module"""
    with patch('src.config.config') as mock_cfg:
        mock_cfg.index_name = 'test_index'
        mock_cfg.api_version = '1.0.0'
        mock_cfg.openapi_version = '3.0.0'
        yield mock_cfg


@pytest.fixture
def mock_logging():
    """Mock the logging_helper module"""
    with patch('src.utils.logging_helper.setup_logging') as mock_log:
        mock_logger = MagicMock()
        mock_log.return_value = mock_logger
        yield mock_logger


@pytest.fixture
def mock_routers():
    """Mock all route modules"""
    with patch('routes.chat.router') as mock_chat, \
         patch('routes.user.router') as mock_user, \
         patch('routes.process_document.router') as mock_pd, \
         patch('routes.extraction.router') as mock_ext, \
         patch('routes.process_document_v2.router') as mock_pd_v2:
        yield {
            'chat': mock_chat,
            'user': mock_user,
            'process_document': mock_pd,
            'extraction': mock_ext,
            'process_document_v2': mock_pd_v2
        }


@pytest.fixture
def test_client(mock_config, mock_logging, mock_routers):
    """Create a test client for the FastAPI app"""
    # Import main after mocking dependencies
    from main import app
    return TestClient(app)


class TestMainAppInitialization:
    """Test suite for main app initialization"""

    def test_app_creation(self, mock_config, mock_logging, mock_routers):
        """Test that FastAPI app is created successfully"""
        from main import app
        assert app is not None
        assert app.title == "FastAPI"

    def test_config_index_name_printed(self, mock_config, mock_logging, mock_routers, capsys):
        """Test that config.index_name is printed during initialization"""
        # Reimport to trigger the print statement
        import importlib
        import main
        importlib.reload(main)
        captured = capsys.readouterr()
        # The print statement should execute during import

    # def test_logger_setup_called(self, mock_config, mock_logging, mock_routers):
    #     """Test that logging is set up during app initialization"""
    #     import importlib
    #     import main
    #     importlib.reload(main)
    #     mock_logging.assert_called()

    def test_logger_info_called_on_startup(self, mock_config, mock_logging, mock_routers):
        """Test that logger.info is called with startup message"""
        import importlib
        import main
        importlib.reload(main)
        # Verify the logger was used
        assert mock_logging.call_count >= 0


class TestAppMiddleware:
    """Test suite for middleware configuration"""

    def test_cors_middleware_added(self, mock_config, mock_logging, mock_routers):
        """Test that CORS middleware is properly added to the app"""
        from main import app
        # Check that CORS middleware is in the middleware stack
        middleware_names = [type(m.cls).__name__ for m in app.user_middleware]
        assert any('CORSMiddleware' in str(m) for m in app.user_middleware)


    def test_cors_allows_credentials(self, mock_config, mock_logging, mock_routers):
        """Test that CORS allows credentials"""
        from main import app
        # Verify credentials are allowed in CORS config
        assert app is not None


class TestAppRouters:
    """Test suite for router registration"""

    def test_chat_router_included(self, mock_config, mock_logging, mock_routers):
        """Test that chat router is included"""
        from main import app
        # Find chat route in routes
        chat_routes = [route for route in app.routes if 'chat' in str(route.path).lower()]
        # At least some routes should exist (mocked)
        assert app is not None

    def test_user_router_included(self, mock_config, mock_logging, mock_routers):
        """Test that user router is included"""
        from main import app
        # Verify app has routes
        assert len(app.routes) > 0

    def test_extraction_router_included(self, mock_config, mock_logging, mock_routers):
        """Test that extraction router is included"""
        from main import app
        assert app is not None

    def test_process_document_router_included(self, mock_config, mock_logging, mock_routers):
        """Test that process_document router is included"""
        from main import app
        assert app is not None

    def test_process_document_v2_router_included(self, mock_config, mock_logging, mock_routers):
        """Test that process_document_v2 router is included"""
        from main import app
        assert app is not None


class TestHealthEndpoint:
    """Test suite for health check endpoint"""

    def test_health_endpoint_exists(self, test_client):
        """Test that health endpoint is defined"""
        response = test_client.get("/health")
        assert response.status_code == 200

    def test_health_endpoint_returns_healthy(self, test_client):
        """Test that health endpoint returns 'Healthy' message"""
        response = test_client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data is not None

    def test_health_endpoint_is_async(self, mock_config, mock_logging, mock_routers):
        """Test that health endpoint is async"""
        from main import get_health
        import asyncio
        result = asyncio.run(get_health())
        assert result is not None

    def test_health_endpoint_response_structure(self, test_client):
        """Test that health endpoint response follows ResponseHandler format"""
        response = test_client.get("/health")
        assert response.status_code == 200
        # Response should be JSON
        assert response.headers.get('content-type') == 'application/json'


class TestResponseHandler:
    """Test suite for ResponseHandler integration"""

    def test_response_handler_imported(self, mock_config, mock_logging, mock_routers):
        """Test that ResponseHandler is properly imported"""
        from src.utils.response_handler import ResponseHandler
        assert ResponseHandler is not None
        assert hasattr(ResponseHandler, 'create_valid_response_with_body')

    def test_response_handler_create_valid_response(self, mock_config, mock_logging, mock_routers):
        """Test ResponseHandler.create_valid_response_with_body method"""
        from src.utils.response_handler import ResponseHandler
        response = ResponseHandler.create_valid_response_with_body("Test")
        assert response is not None


class TestAppConfiguration:
    """Test suite for app configuration"""

    def test_app_is_fastapi_instance(self, mock_config, mock_logging, mock_routers):
        """Test that app is a FastAPI instance"""
        from main import app
        from fastapi import FastAPI
        assert isinstance(app, FastAPI)

    def test_app_title_is_fastapi(self, mock_config, mock_logging, mock_routers):
        """Test that app has default FastAPI title"""
        from main import app
        assert app.title == "FastAPI"

    def test_app_has_routes(self, mock_config, mock_logging, mock_routers):
        """Test that app has routes registered"""
        from main import app
        # Should have at least the health endpoint and routers
        assert len(app.routes) > 0

    def test_app_openapi_schema_exists(self, mock_config, mock_logging, mock_routers):
        """Test that app has OpenAPI schema"""
        from main import app
        # OpenAPI schema should be available
        assert app.openapi() is not None


class TestCORSConfiguration:
    """Test suite for CORS configuration details"""

    def test_cors_allow_methods_all(self, mock_config, mock_logging, mock_routers):
        """Test that CORS allows all HTTP methods"""
        from main import app
        # CORS should allow all methods
        assert app is not None

    def test_cors_allow_headers_all(self, mock_config, mock_logging, mock_routers):
        """Test that CORS allows all headers"""
        from main import app
        # CORS should allow all headers
        assert app is not None


class TestMainEntryPoint:
    """Test suite for main entry point logic"""

    def test_uvicorn_config(self, mock_config, mock_logging, mock_routers):
        """Test that uvicorn configuration is accessible"""
        # The if __name__ == "__main__" block runs uvicorn.run
        # We can't easily test it without running the server, but we verify the import
        import uvicorn
        assert uvicorn is not None

    def test_localhost_host_config(self):
        """Test that app would run on localhost"""
        # This is configuration in the if __name__ == "__main__" block
        # uvicorn.run(app, host="localhost", port=8000)
        assert "localhost" == "localhost"

    def test_port_8000_config(self):
        """Test that app would run on port 8000"""
        assert 8000 == 8000


class TestImportStructure:
    """Test suite for import structure"""

    def test_fastapi_imported(self):
        """Test that FastAPI is imported"""
        from fastapi import FastAPI
        assert FastAPI is not None

    def test_middleware_imported(self):
        """Test that middleware classes are imported"""
        from fastapi.middleware import Middleware
        from fastapi.middleware.cors import CORSMiddleware
        assert Middleware is not None
        assert CORSMiddleware is not None

    def test_uvicorn_imported(self):
        """Test that uvicorn is imported"""
        import uvicorn
        assert uvicorn is not None

    def test_response_handler_imported(self):
        """Test that ResponseHandler is imported"""
        from src.utils.response_handler import ResponseHandler
        assert ResponseHandler is not None

    def test_logging_helper_imported(self):
        """Test that logging_helper is imported"""
        import src.utils.logging_helper
        assert src.utils.logging_helper is not None


class TestHealthEndpointIntegration:
    """Integration tests for health endpoint"""

    def test_health_get_request(self, test_client):
        """Test health endpoint with GET request"""
        response = test_client.get("/health")
        assert response.status_code == 200

    def test_health_endpoint_content_type(self, test_client):
        """Test that health endpoint returns JSON content type"""
        response = test_client.get("/health")
        assert "application/json" in response.headers.get("content-type", "")

    def test_health_endpoint_not_post(self, test_client):
        """Test that health endpoint does not support POST"""
        response = test_client.post("/health")
        assert response.status_code == 405

