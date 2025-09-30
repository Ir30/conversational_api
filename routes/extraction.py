from fastapi import APIRouter, UploadFile, File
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
import json
import asyncio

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
        with NamedTemporaryFile(delete=False, suffix=extension) as tmp:
            temp_file_path = tmp.name
            shutil.copyfileobj(file.file, tmp)
        docs = helper.load_document(temp_file_path)
        if not docs:
            logger.error("Loaded document is empty.")
            return ResponseHandler.create_invalid_response("File extraction failed: empty or corrupted document.")
        result = await Chains().extract_questions(docs)
        response = json.loads(result)

        return ResponseHandler.create_valid_response_with_body({"Extracted Questions": response})
    except Exception as e:
        logger.error(f"Error occurred: {e}")
        return ResponseHandler.create_internal_server_error_response(e)