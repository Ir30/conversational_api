from fastapi import FastAPI
from fastapi.middleware import Middleware
from fastapi.middleware.cors import CORSMiddleware
from llmops_observability import (
    LLMOpsASGIMiddleware,
    TraceManager)
import uvicorn
from src.auth.middleware import SecurityHeadersMiddleware
from src.utils.response_handler import ResponseHandler
from fastapi.openapi.utils import get_openapi
import src.utils.logging_helper as logging_helper
import src.config.config as config
from routes.chat import router
from routes.chat import router as chat_router
from routes.user import router as user_router
from routes import chat, process_document, extraction
from routes import process_document_v2, rico_process_document
from routes import sf_connection_test

print(config.index_name)


logger = logging_helper.setup_logging()
logger.info("Starting the application")


middleware = [
    Middleware(SecurityHeadersMiddleware)
]

#app = FastAPI(middleware=middleware)
app = FastAPI()
app.include_router(chat.router, tags=["chat"])
app.include_router(process_document.router, tags=["process_document"])
app.include_router(chat_router)
app.include_router(user_router)
app.include_router(extraction.router, tags=["extraction"])
app.include_router(process_document_v2.router, tags=["process_document_v2"])
app.include_router(rico_process_document.router, tags=["rico_process_document"])
app.include_router(sf_connection_test.router, tags=["sf_connection_test"])

    
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(LLMOpsASGIMiddleware)

SDK_CONFIG = {
    "project_id": (config.app_id),
    "env": (config.env),
    "llmops_sns": {"east": (config.llmops_sns_url)},
    "aws_region": (config.region),
    # "aws_profile": "isonpcto",
    "s3_bucket": {"east": (config.llmops_s3_bucket)},
    "enable_log": False,
}

TraceManager.configuration(
    project_id=SDK_CONFIG["project_id"],
    env=SDK_CONFIG["env"],
    llmops_sns={
        "east": SDK_CONFIG["llmops_sns"]["east"],
        "west": SDK_CONFIG["llmops_sns"]["east"],
    },
    aws_region=SDK_CONFIG["aws_region"],
    # aws_profile="isonpcto", #use this only in ur local
    s3_bucket={
        "east": SDK_CONFIG["s3_bucket"]["east"],
        "west": SDK_CONFIG["s3_bucket"]["east"],
    },
    enable_log=False,
    
   
)
##Downgrading the Document OpenAPI version from 3.1.0 to specified version
#def custom_openapi():
#    if app.openapi_schema:
#        return app.openapi_schema
#    openapi_schema = get_openapi(
#        title="FastAPI",
#        version=config.api_version,
#        openapi_version=config.openapi_version,
#        routes=app.routes,
#    )
#    app.openapi_schema = openapi_schema
#    return app.openapi_schema
#
#app.openapi = custom_openapi
#
@app.get("/health")
async def get_health():
    return ResponseHandler.create_valid_response_with_body("Healthy end point")

if __name__ == "__main__":
    uvicorn.run(app,host="localhost",port=8000)