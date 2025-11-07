import pytest
from fastapi.responses import JSONResponse
from src.utils.response_handler import ResponseHandler

def test_headers_consistent():
    """Test that all response methods use the correct headers."""
    expected_headers = {
        "Content-Type": "application/json",
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, PUT, POST, DELETE, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type, AccessToken"
    }
    assert ResponseHandler.headers == expected_headers

def test_create_invalid_response():
    """Test creating an invalid request response (400)."""
    error = {"message": "Invalid request"}
    response = ResponseHandler.create_invalid_response(error)
    
    assert isinstance(response, JSONResponse)
    assert response.status_code == 400
    assert response.body == b'{"message":"Invalid request"}'
    for key, value in ResponseHandler.headers.items():
        assert response.headers[key] == value

def test_create_not_found_response():
    """Test creating a not found response (404)."""
    error = {"message": "Resource not found"}
    response = ResponseHandler.create_not_found_response(error)
    
    assert isinstance(response, JSONResponse)
    assert response.status_code == 404
    assert response.body == b'{"message":"Resource not found"}'
    for key, value in ResponseHandler.headers.items():
        assert response.headers[key] == value

def test_create_internal_server_error_response():
    """Test creating an internal server error response (500)."""
    error = {"message": "Internal error"}
    response = ResponseHandler.create_internal_server_error_response(error)
    
    assert isinstance(response, JSONResponse)
    assert response.status_code == 500
    assert response.body == b'{"message":"Internal error"}'
    for key, value in ResponseHandler.headers.items():
        assert response.headers[key] == value

def test_create_unauthorized_response():
    """Test creating an unauthorized response (401)."""
    # Test with string error
    error = "Unauthorized access"
    response = ResponseHandler.create_unauthorized_response(error)
    
    assert isinstance(response, JSONResponse)
    assert response.status_code == 401
    assert response.body == b'"Unauthorized access"'
    for key, value in ResponseHandler.headers.items():
        assert response.headers[key] == value
    
    # Test with object error to verify str() conversion
    error_obj = Exception("Access denied")
    response = ResponseHandler.create_unauthorized_response(error_obj)
    assert response.body == b'"Access denied"'

def test_create_valid_response():
    """Test creating a valid response (200) without body."""
    response = ResponseHandler.create_valid_response()
    
    assert isinstance(response, JSONResponse)
    assert response.status_code == 200
    assert response.body == b'{}'
    for key, value in ResponseHandler.headers.items():
        assert response.headers[key] == value

def test_create_valid_response_with_body():
    """Test creating a valid response (200) with body."""
    data = {"result": "success", "items": [1, 2, 3]}
    response = ResponseHandler.create_valid_response_with_body(data)
    
    assert isinstance(response, JSONResponse)
    assert response.status_code == 200
    assert response.body == b'{"result":"success","items":[1,2,3]}'
    for key, value in ResponseHandler.headers.items():
        assert response.headers[key] == value

def test_create_unauthorized_response_with_different_error_types():
    """Test unauthorized response with different error types to ensure str() conversion."""
    test_cases = [
        (ValueError("Invalid token"), b'"Invalid token"'),
        ({"error": "Missing token"}, b'"{\'error\': \'Missing token\'}"'),
        (123, b'"123"'),
        (None, b'"None"')
    ]
    
    for error, expected_body in test_cases:
        response = ResponseHandler.create_unauthorized_response(error)
        assert response.status_code == 401
        assert response.body == expected_body