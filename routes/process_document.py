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
        chat = Chat(user_id, conversation_id)
        results = []
        results = await chat.process_docs(request.questions)
        logger.info(f"Response: {results}")

        return {"status": "Processed", "results": results}

    except Exception as e:
        logger.error(f"Error in process_document endpoint: {e}")
        traceback.print_exc()
        return ResponseHandler.create_internal_server_error_response(e)
        # return {"status": "error", "message": str(e)}


