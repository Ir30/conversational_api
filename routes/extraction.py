from fastapi import APIRouter, UploadFile, File
from models.extraction import ExtractionModel
from src.utils.response_handler import ResponseHandler
import traceback
import uuid
from src.services.model import Chat
from src.utils import helper
from src.config import config
from src.services.chains import Chains
import logging
from src.db.redisHelper import RedisHelper
import shutil
from tempfile import NamedTemporaryFile
import os

logger = logging.getLogger(__name__)
router = APIRouter()
redis_helper = RedisHelper()

@router.post('/extraction')
async def extraction_endpoint(file: UploadFile = File(...)): 
    filename = file.filename
    extension = os.path.splitext(filename)[1].lower()
    try:
        if not helper.allowed_file(file.filename):
            return ResponseHandler.create_invalid_response("Unsupported file type")
        
        # Get documents based on processing mode
        with NamedTemporaryFile(delete=False, suffix=extension) as tmp:
            temp_file_path = tmp.name
            shutil.copyfileobj(file.file, tmp)
        docs = helper.load_document(temp_file_path)
        # print(docs)
        result = await Chains().extract_questions(docs)
        print(result)

        return ResponseHandler.create_valid_response_with_body({"extracted_questions": result})
        

        
        # file_path = [file.filename]  # Replace with actual file paths after saving uploaded files
        # docs.extend(load_document(file_path))

        # # Process documents
        # if not docs:
        #     # print("No documents found to process")
        #     return ResponseHandler.create_invalid_response("No documents found to process")
    except Exception as e:
        logger.error(f"Error occurred: {e}")
        return ResponseHandler.create_internal_server_error_response(e)