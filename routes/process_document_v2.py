import os
import uuid
import json
import logging
import traceback
import re
from fastapi import APIRouter, BackgroundTasks
from pydantic import BaseModel
from src.utils.response_handler import ResponseHandler
from src.auth.aws import AWSClass
from src.services.chains import Chains
from src.db.redisHelper import RedisHelper
from src.utils.helper import load_document
from src.db.sfHelper import sf_status_start, sf_status_complete, sf_update_history

router = APIRouter()
logger = logging.getLogger(__name__)

class ProcessDocumentRequest(BaseModel):
    s3_path: str
    submission_id: int

@router.post('/process_document_v2')
async def process_document(request: ProcessDocumentRequest, background_tasks: BackgroundTasks):
    try:
        s3_path = request.s3_path
        submission_id = request.submission_id
        extension = os.path.splitext(s3_path)[1].lower()
        temp_file_path = f"temp_{uuid.uuid4()}{extension}"
        aws = AWSClass()
        session = aws.get_boto3_session() if hasattr(aws, "get_boto3_session") else aws.session
        s3 = session.client("s3", region_name=aws.region, verify=False)
        bucket, key = s3_path.split('/', 1)
        s3.download_file(bucket, key, temp_file_path)
        output_s3_path = s3_path.replace('/input/', '/output/')
        if output_s3_path.lower().endswith('.docx'):
            output_s3_path = output_s3_path[:-5] + '.json'
        elif output_s3_path.lower().endswith('.pdf'):
            output_s3_path = output_s3_path[:-4] + '.json'
        elif output_s3_path.lower().endswith('.xlsx'):
            output_s3_path = output_s3_path[:-5] + '.json'
        elif output_s3_path.lower().endswith('.xls'):
            output_s3_path = output_s3_path[:-4] + '.json'
        # Create a placeholder file in S3
        placeholder_json = json.dumps({"status": "processing"})
        local_json_path = temp_file_path.rsplit('.', 1)[0] + '.json'
        with open(local_json_path, "w") as f:
            f.write(placeholder_json)
        s3.upload_file(local_json_path, bucket, output_s3_path)
        background_tasks.add_task(process_llm_and_upload, temp_file_path, bucket, output_s3_path, key, submission_id)
        return ResponseHandler.create_valid_response_with_body({"output_s3_path": output_s3_path})
    except Exception as e:
        logger.error(f"Error in process_document endpoint: {e}")
        traceback.print_exc()
        return ResponseHandler.create_internal_server_error_response(str(e))

def process_llm_and_upload(temp_file_path, bucket, output_s3_path, entity_key, submission_id):
    try:
        sf_status_start(submission_id)
        sf_update_history(submission_id)
        docs = load_document(temp_file_path)
        if not docs:
            logger.error("Loaded document is empty.")
            return
        extracted_text = "\n\n".join([doc.page_content for doc in docs])
        import asyncio
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        # questions_result = loop.run_until_complete(Chains().extract_questions(extracted_text))
        questions_result = loop.run_until_complete(Chains().extract_questions_from_document(temp_file_path))
        questions = json.loads(questions_result)
        chains = Chains()
        answers = []
        # initialize Redis (optional) and load last 3 memory entries for this entity
        try:
            redis = RedisHelper()
        except Exception:
            redis = None
        memory_history = []
        if redis:
            try:
                memory_history = redis.get_memory_recent(entity_key, n=3) or []
            except Exception:
                memory_history = []

        def sanitize(text: str) -> str:
            if not isinstance(text, str):
                return text
            # Replace variants of <followup>...</followup> with inner text (handles 'follow up' and 'follow-up')
            try:
                text = re.sub(r"<\s*follow[-_\s]?up\s*>(.*?)<\s*/\s*follow[-_\s]?up\s*>", r"\1", text, flags=re.DOTALL | re.IGNORECASE)
            except Exception:
                pass
            # Remove any remaining HTML/XML tags
            text = re.sub(r"<[^>]+>", "", text)
            # Normalize whitespace and strip
            return "\n".join([ln.strip() for ln in text.splitlines() if ln.strip()]).strip()
 
        for q in questions:
            question_text = q["question"] if isinstance(q, dict) and "question" in q else str(q)
            question_type = q.get("question_type", "text") if isinstance(q, dict) else "text"
            choices = q.get("choices") if isinstance(q, dict) and "choices" in q else None
            try:
            # Build chat_history string from last up to 3 Q&A pairs
                chat_history = ""
                if memory_history:
                    last_three = memory_history[-3:]
                    chat_history = "\n".join([f"Q: {item['question']}\nA: {item['answer']}" for item in last_three])
                # logger.info(f"Passing chat_history to Chains.question_answer for entity {entity_key}: {chat_history}")

                answer = loop.run_until_complete(chains.question_answer(docs, question_text, chat_history))
                if question_type == "multiple_choice" and choices:
                    selected = None
                    for choice in choices:
                        if choice.strip().lower() in answer.strip().lower():
                            selected = choice
                            break
                # sanitize final answer
                try:
                    answer = sanitize(answer)
                except Exception:
                    pass
            except Exception as e:
                answer = f"Error generating answer: {str(e)}"
            answer_obj = {"question": question_text, "question_type": question_type, "answer": answer}
            if choices:
                answer_obj["choices"] = choices
            answers.append(answer_obj)
            # Persist this Q/A to Redis so future runs can use it, and append locally for this run
            try:
                if redis:
                    redis.add_memory_entry(entity_key, question_text, answer, max_len=50)
                memory_history.append({"question": question_text, "answer": answer})
            except Exception:
                pass
        answers_json = json.dumps(answers, indent=2)
        aws = AWSClass()
        session = aws.get_boto3_session() if hasattr(aws, "get_boto3_session") else aws.session
        s3_resource = session.resource('s3', region_name=aws.region, verify=False)
        output_s3_path = output_s3_path.replace(bucket + '/',"")
        s3object = s3_resource.Object(bucket, output_s3_path)
        s3object.put(Body=bytes(answers_json.encode('UTF-8')))
        sf_status_complete(submission_id)
        sf_update_history(submission_id)
        logger.info(f"Background LLM processing complete. Uploaded answers to S3: {output_s3_path}")
    except Exception as e:
        logger.error(f"Error in background LLM processing: {e}")