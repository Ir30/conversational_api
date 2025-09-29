import traceback
import logging
import uuid
import warnings

from fastapi import APIRouter
from models.process_document import DocumentRequest
from src.services.model import Chat
from src.utils import helper
from src.utils.response_handler import ResponseHandler

logger = logging.getLogger(__name__)
router = APIRouter()

warnings.filterwarnings('ignore')

@router.post('/process_document')
async def process_document_endpoint(request: DocumentRequest):
    try:
        user_id = "test_user"
        conversation_id = str(uuid.uuid4())
        chat_type = "techops"  #put it as default for now
        chat = Chat(user_id, conversation_id, chat_type)
        results = await chat.process_docs(request.questions)
        # logger.info(f"Response: {results}")
        body = {
            # "conversationId": conversation_id,
            "results": results
        }

        if any(r.get('status_code') == 400 for r in results):
            logger.info("400 Bad Request in one or more questions")
            return ResponseHandler.create_invalid_response(body)
        if any(r.get('status_code') == 500 for r in results):
            logger.info("500 Internal Server Error in one or more questions")
            return ResponseHandler.create_internal_server_error_response(body)
        return ResponseHandler.create_valid_response_with_body(body) 

    except Exception as e:
        logger.error(f"Error in process_document endpoint: {e}")
        traceback.print_exc()
        return ResponseHandler.create_internal_server_error_response(str(e))