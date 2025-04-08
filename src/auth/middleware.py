from starlette.middleware.base import BaseHTTPMiddleware

class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """
    Middleware for adding security headers to HTTP responses.
    """

    async def dispatch(self,request, call_next):
        """
        Add security headers to the HTTP response.

        Args:
            request: The HTTP request.
            call_next: The next middleware in the chain.

        Returns:
            Response: The HTTP response with added security headers.
        """
        #Execute the next middleware in the chain and get the response
        response = await call_next(request)

        # Add security headers to the response
        response.headers["Strict-Transport-Security"] = "max-age=2592000"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = "frame-ancestors 'self'"
        response.headers["X-Frame-Options"] = "Deny"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["X-Download-Options"] = "noopen"
        response.headers["X-Permitted-Cross-Domain-Policies"] = "none"

        return response