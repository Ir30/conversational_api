import pytest
from unittest.mock import AsyncMock, Mock
from starlette.responses import Response
from src.auth.middleware import SecurityHeadersMiddleware

@pytest.fixture
def mock_response():
    """Create a mock response with headers dict."""
    response = Mock(spec=Response)
    response.headers = {}
    return response

@pytest.fixture
def middleware():
    """Create a SecurityHeadersMiddleware instance."""
    return SecurityHeadersMiddleware(app=None)

@pytest.mark.asyncio
async def test_security_headers_added(middleware, mock_response):
    """Test that all security headers are added to the response."""
    # Setup
    mock_request = Mock()
    mock_call_next = AsyncMock(return_value=mock_response)

    # Execute
    response = await middleware.dispatch(mock_request, mock_call_next)

    # Verify all security headers are present with correct values
    expected_headers = {
        "Strict-Transport-Security": "max-age=2592000",
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "frame-ancestors 'self'",
        "X-Frame-Options": "Deny",
        "Referrer-Policy": "no-referrer",
        "X-XSS-Protection": "1; mode=block",
        "X-Download-Options": "noopen",
        "X-Permitted-Cross-Domain-Policies": "none"
    }

    for header, value in expected_headers.items():
        assert response.headers[header] == value

@pytest.mark.asyncio
async def test_call_next_executed(middleware, mock_response):
    """Test that the next middleware in chain is called."""
    # Setup
    mock_request = Mock()
    mock_call_next = AsyncMock(return_value=mock_response)

    # Execute
    await middleware.dispatch(mock_request, mock_call_next)

    # Verify call_next was called with the request
    mock_call_next.assert_called_once_with(mock_request)

@pytest.mark.asyncio
async def test_original_headers_preserved(middleware):
    """Test that existing response headers are preserved."""
    # Setup
    mock_request = Mock()
    mock_response = Mock(spec=Response)
    mock_response.headers = {"Existing-Header": "value"}
    mock_call_next = AsyncMock(return_value=mock_response)

    # Execute
    response = await middleware.dispatch(mock_request, mock_call_next)

    # Verify original header still exists
    assert response.headers["Existing-Header"] == "value"

    # And security headers were added
    assert response.headers["Strict-Transport-Security"] == "max-age=2592000"
    assert response.headers["X-Content-Type-Options"] == "nosniff"