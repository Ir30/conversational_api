from fastapi.responses import JSONResponse


class ResponseHandler:
    headers={
        "Content-Type": "application/json",
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, PUT, POST, DELETE, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type, AccessToken"
    }
    
    @staticmethod
    def create_invalid_response(error):
        return JSONResponse(
            status_code=400,
            content=error,
            headers=ResponseHandler.headers
        )
    
    @staticmethod
    def create_not_found_response(error):
        return JSONResponse(
            status_code=404,
            content=error,
            headers=ResponseHandler.headers
        )

    @staticmethod
    def create_internal_server_error_response(error):
        return JSONResponse(
            status_code=500,
            content=error,
            headers=ResponseHandler.headers
        )

    @staticmethod
    def create_unauthorized_response(error):
        """
        Create an unauthorized response.

        Returns:
            dict: The response dictionary.
        """
        return JSONResponse(
            status_code=401,
            content=str(error),
            headers=ResponseHandler.headers
        )

    @staticmethod
    def create_valid_response():
        return JSONResponse(
            status_code=200,
            content={},
            headers=ResponseHandler.headers
        )

    @staticmethod
    def create_valid_response_with_body(data):
        return JSONResponse(
            status_code=200,
            content=data,
            headers=ResponseHandler.headers
        )

