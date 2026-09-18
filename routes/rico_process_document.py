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
from src.db.rico_sf_helper import RicoSnowflake, rico_sf_ext_complete, rico_sf_ext_failed, rico_sf_ext_start, rico_sf_gen_complete, rico_sf_gen_failed,rico_sf_gen_start, rico_sf_get_status_ids, rico_sf_insert_output_artifact, rico_sf_update_history, rico_sf_fetch_email
from src.services.email_notification import send_notification_email
from src.utils.eval import eval_reason, extract_kb_filenames, extract_kb_metadata, add_faithfulness_to_docs, filter_by_faithfulness, sort_by_relevance_score
from src.utils.citations import inject_citations
from src.config import config
from src.config.config import rico_from_addr

#DEBUG ONLY - Uncomment to enable LLM interaction logging (DO NOT PUSH)
# from routes.debug_llm_logger import LLMDebugLogger

router = APIRouter()
logger = logging.getLogger(__name__)

class ProcessDocumentRequest(BaseModel):
    s3_path: str
    submission_id: int

@router.post('/rico_process_document')
async def rico_process_document(request: ProcessDocumentRequest, background_tasks: BackgroundTasks):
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
        elif output_s3_path.lower().endswith('.txt'):
            output_s3_path = output_s3_path[:-4] + '.json'
        # Create a placeholder file in S3
        placeholder_json = json.dumps({"status": "processing"})
        local_json_path = temp_file_path.rsplit('.', 1)[0] + '.json'
        with open(local_json_path, "w") as f:
            f.write(placeholder_json)
        s3.upload_file(local_json_path, bucket, output_s3_path)
        # pass the original object key so we can scope short-term memory in Redis per-document
        background_tasks.add_task(process_llm_and_upload, temp_file_path, bucket, output_s3_path, key,submission_id)
        return ResponseHandler.create_valid_response_with_body({"output_s3_path": output_s3_path})
    except Exception as e:
        logger.error(f"Error in rico_process_document endpoint: {e}")
        traceback.print_exc()
        return ResponseHandler.create_internal_server_error_response(str(e))


def process_llm_and_upload(temp_file_path, bucket, output_s3_path, entity_key, submission_id, retry_from_generation=False, extracted_questions=None):
    rico_connection = RicoSnowflake().conn
    try:
        return _process_llm_and_upload(
            temp_file_path,
            bucket,
            output_s3_path,
            entity_key,
            submission_id,
            retry_from_generation,
            extracted_questions,
            rico_connection,
        )
    finally:
        rico_connection.close()


def _process_llm_and_upload(temp_file_path, bucket, output_s3_path, entity_key, submission_id, retry_from_generation=False, extracted_questions=None, rico_sf_connection=None):
    extraction_complete = False
    questions = None

    try:
        # Skip extraction if retrying from generation phase
        if not retry_from_generation:
            from_status_id, to_status_id = rico_sf_get_status_ids(
                submission_id,
                "AI_EXT_START",
                rico_sf_connection,
            )
            rico_sf_ext_start(submission_id, rico_sf_connection)
            rico_sf_update_history(submission_id, from_status_id, to_status_id, rico_sf_connection)

            docs = load_document(temp_file_path)
            if not docs:
                logger.error("Loaded document is empty.")
                rico_sf_ext_failed(submission_id, rico_sf_connection)
                return
            extracted_text = "\n\n".join([doc.page_content for doc in docs])

            # Extract questions
            import asyncio
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

            try:
                questions_result = loop.run_until_complete(Chains().extract_questions_from_document(temp_file_path))
                questions = json.loads(questions_result)
                from_status_id, to_status_id = rico_sf_get_status_ids(
                    submission_id,
                    "AI_EXT_COMPLETE",
                    rico_sf_connection,
                )
                rico_sf_ext_complete(submission_id, rico_sf_connection)
                rico_sf_update_history(submission_id, from_status_id, to_status_id, rico_sf_connection)
                extraction_complete = True

                # Save extracted questions to a temporary file for potential retry
                questions_backup_path = temp_file_path.rsplit('.', 1)[0] + '_questions.json'
                with open(questions_backup_path, 'w') as f:
                    json.dump(questions, f)
                logger.info(f"Questions extracted and saved to backup: {questions_backup_path}")

            except Exception as e:
                logger.error(f"Error during question extraction: {e}")
                rico_sf_ext_failed(submission_id, rico_sf_connection)
                raise
        else:
            # Retry scenario - use provided questions or load from backup
            if extracted_questions:
                questions = extracted_questions
                logger.info("Using provided extracted questions for retry")
            else:
                # Try to load questions from backup file
                questions_backup_path = temp_file_path.rsplit('.', 1)[0] + '_questions.json'
                try:
                    with open(questions_backup_path, 'r') as f:
                        questions = json.load(f)
                    logger.info(f"Loaded questions from backup: {questions_backup_path}")
                except FileNotFoundError:
                    logger.error("No backup questions found and none provided. Cannot retry.")
                    rico_sf_gen_failed(submission_id, rico_sf_connection)
                    return
                except Exception as e:
                    logger.error(f"Error loading backup questions: {e}")
                    rico_sf_gen_failed(submission_id, rico_sf_connection)
                    return

            # Load documents for question answering
            docs = load_document(temp_file_path)
            if not docs:
                logger.error("Loaded document is empty during retry.")
                rico_sf_gen_failed(submission_id, rico_sf_connection)
                return

            import asyncio
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            extraction_complete = True

        # Generation phase starts here
        from_status_id, to_status_id = rico_sf_get_status_ids(
            submission_id,
            "AI_GEN_START",
            rico_sf_connection,
        )
        rico_sf_gen_start(submission_id, rico_sf_connection)
        rico_sf_update_history(submission_id, from_status_id, to_status_id, rico_sf_connection)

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

        #DEBUG ONLY - Uncomment to enable LLM interaction logging (DO NOT PUSH)
        # debug_logger = LLMDebugLogger()

        # Extract the actual questions list from the questions dictionary
        questions_list = questions.get('questions', []) if isinstance(questions, dict) else questions

        for q in questions_list:
            question_text = q["question"] if isinstance(q, dict) and "question" in q else str(q)
            question_type = q.get("question_type", "text") if isinstance(q, dict) else "text"
            question_label = q.get("question_label") if isinstance(q, dict) else None
            choices = q.get("choices") if isinstance(q, dict) and "choices" in q else None
            section_title = q.get("section_title") if isinstance(q, dict) else None

            try:
                # Build chat_history string from last up to 3 Q&A pairs
                chat_history = ""
                if memory_history:
                    last_three = memory_history[-3:]
                    chat_history = "\n".join([f"Q: {item['question']}\nA: {item['answer']}" for item in last_three])
                from src.services.model import QueryEngine
                from langchain_aws import BedrockEmbeddings
                bedrock_client = AWSClass().get_bedrock_client()
                embedding_function = BedrockEmbeddings(client=bedrock_client, model_id="amazon.titan-embed-text-v2:0")
                qr_eng_obj = QueryEngine(embedding_function)
                retriver_response = loop.run_until_complete(qr_eng_obj.retrieve_documents(question_text))

                # LLM uses original retrieval order (unchanged behavior)
                answer = loop.run_until_complete(chains.question_answer(retriver_response, question_text, chat_history))

                # Create sorted copy for evaluation and metadata (by relevance score)
                retriver_response_sorted = sort_by_relevance_score(retriver_response, size=config.retrieved_document_size)
                if question_type == "multiple_choice" and choices:
                    answer = answer.strip()
                    selected = next((choice for choice in choices if choice.strip().lower() == answer.lower()), None)
                    if not selected:
                        selected = next((choice for choice in choices if choice.strip().lower() in answer.lower()), choices[0])
                    answer = selected
                try:
                    answer = sanitize(answer)
                except Exception:
                    pass
            except Exception as e:
                answer = f"Error generating answer: {str(e)}"
                logger.error(f"Error generating answer for question '{question_text}': {e}")
                retriver_response_sorted = []  # Set to empty if retrieval/answer generation failed
                # Don't fail the entire process for one question, continue with others

            # Evaluate the answer and calculate confidence score
            confidence_score = 0
            reason = None

            # Check for edge cases that should skip eval API call
            if not isinstance(answer, str) or not answer.strip():
                # Empty answer: skip evaluation
                confidence_score = 0
                reason = "No Answer - Empty response"
                logger.info(f"[PROCESS] Empty answer detected for question '{question_text}', skipping eval API")
            elif answer.startswith("Error generating answer:"):
                # Answer generation failed: skip evaluation
                confidence_score = 0
                reason = "API Break - Answer generation failed"
                logger.info(f"[PROCESS] Answer generation error detected for question '{question_text}', skipping eval API")
            elif not retriver_response_sorted:
                # Retrieval failed, no sorted results available
                confidence_score = 0
                reason = "No Answer - Retrieval failed"
                logger.info(f"[PROCESS] No retrieval results available for question '{question_text}', skipping eval API")
            else:
                # Valid answer (including NEEDS_CLARIFICATION): call eval API
                try:
                    logger.info(f"[PROCESS] Calling eval_reason API for question: {question_text}")
                    # Use sorted version for evaluation (best chunks prioritized)
                    confidence_score, reason_code, user_message, faithfulness_scores = eval_reason(question_text, retriver_response_sorted, answer)

                    # Combine reason_code and user_message into single reason field
                    if user_message:
                        reason = f"{reason_code}: {user_message}"
                    else:
                        reason = reason_code

                    logger.info(f"[PROCESS] Eval API results - Confidence: {confidence_score}, Reason: {reason}")

                    # Add faithfulness scores to document metadata
                    if faithfulness_scores:
                        add_faithfulness_to_docs(retriver_response_sorted, faithfulness_scores)

                except Exception as eval_error:
                    logger.error(f"[PROCESS] Evaluator API call failed: {eval_error}")
                    confidence_score = 0
                    reason = "Evaluator API Break"
                    faithfulness_scores = []

            answer_obj = {"question": question_text, "question_type": question_type, "answer": answer}
            answer_obj["answered"] = 0 if (
                not isinstance(answer, str) or
                not answer.strip() or
                "NEEDS_CLARIFICATION" in answer or
                answer.startswith("Error generating answer:")
            ) else 1
            if question_label is not None:
                answer_obj["question_label"] = question_label
            if choices:
                answer_obj["choices"] = choices
            if section_title is not None:
                answer_obj["section_title"] = section_title
            # Always include confidence_score for all responses
            answer_obj["confidence_score"] = confidence_score
            if reason is not None:
                answer_obj["reason"] = reason
            #filename only
            # kb_filenames = extract_kb_filenames(retriver_response, max_docs=3)
            # answer_obj["knowledge_base"] = kb_filenames

            # Extract S3 paths and filenames from high-faithfulness documents (top 3 contributors)
            # Use faithfulness-based filtering to show chunks that actually contributed to the answer
            high_faithfulness_docs = filter_by_faithfulness(retriver_response_sorted, min_faithfulness=6) if retriver_response_sorted else []

            # If we have high-faithfulness docs, use them; otherwise fall back to top 3 by relevance
            kb_source_docs = high_faithfulness_docs if high_faithfulness_docs else retriver_response_sorted
            displayed_kb_docs = kb_source_docs[:3] if kb_source_docs else []
            kb_metadata = extract_kb_metadata(displayed_kb_docs, max_docs=3) if displayed_kb_docs else None
            answer_obj["knowledge_base"] = kb_metadata  # Will be list like [{"s3_path": "...", "filename": "..."}] or None
            if question_type == "text" and answer_obj["answered"] and kb_metadata and len(kb_metadata) == len(displayed_kb_docs):
                answer = loop.run_until_complete(inject_citations(question_text, answer, displayed_kb_docs))
                answer_obj["answer"] = answer

            #DEBUG ONLY - Uncomment to log LLM interactions (DO NOT PUSH)
            # debug_logger.log_interaction(question_text, answer, retriver_response_sorted)

            answers.append(answer_obj)

            # Persist this Q/A to Redis so future runs can use it, and append locally for this run
            try:
                if redis:
                    redis.add_memory_entry(entity_key, question_text, answer, max_len=50)
                memory_history.append({"question": question_text, "answer": answer})
            except Exception:
                pass

        # Upload results
        answers_json = json.dumps(answers, indent=2)

        #DEBUG ONLY - Uncomment to save LLM interaction logs (DO NOT PUSH)
        # debug_logger.save_logs(temp_file_path)

        aws = AWSClass()
        session = aws.get_boto3_session() if hasattr(aws, "get_boto3_session") else aws.session
        s3_resource = session.resource('s3', region_name=aws.region, verify=False)
        bucket_prefix = f"{bucket}/"
        output_object_key = (
            output_s3_path[len(bucket_prefix):]
            if output_s3_path.startswith(bucket_prefix)
            else output_s3_path
        )
        artifact_s3_path = f"{bucket}/{output_object_key}"
        s3object = s3_resource.Object(bucket, output_object_key)
        s3object.put(Body=bytes(answers_json.encode('UTF-8')))

        from_status_id, to_status_id = rico_sf_get_status_ids(
            submission_id,
            "AI_GEN_COMPLETE",
            rico_sf_connection,
        )
        rico_sf_gen_complete(submission_id, rico_sf_connection)
        rico_sf_update_history(submission_id, from_status_id, to_status_id, rico_sf_connection)
        artifact_rows = rico_sf_insert_output_artifact(
            submission_id,
            os.path.basename(output_object_key),
            artifact_s3_path,
            rico_sf_connection,
        )
        if artifact_rows != 1:
            raise RuntimeError(
                f"Failed to insert RICO output artifact for submission "
                f"{submission_id}; affected rows: {artifact_rows}"
            )

        email_id = rico_sf_fetch_email(submission_id, rico_sf_connection)
        logger.info("Email fetched for submission_id %s: %s", submission_id, email_id)

        # Extract document name from output path (without extension)
        document_name = os.path.splitext(os.path.basename(output_object_key))[0]
        try:
            loop.run_until_complete(
                send_notification_email(
                    submission_id,
                    email_id,
                    document_name,
                    sender_address=rico_from_addr,
                )
            )
        except Exception as email_error:
            logger.error(f"Failed to send notification email: {email_error}")
            # Processing and database updates already succeeded.

        logger.info(
            "Background LLM processing complete. Uploaded answers to S3: %s",
            artifact_s3_path,
        )

        # Clean up backup files on success
        try:
            questions_backup_path = temp_file_path.rsplit('.', 1)[0] + '_questions.json'
            if os.path.exists(questions_backup_path):
                os.remove(questions_backup_path)
        except Exception:
            pass

    except Exception as e:
        logger.error(f"Error in background LLM processing: {e}")

        # Implement retry logic based on where the failure occurred
        if extraction_complete and not retry_from_generation:
            logger.info("Extraction was successful, retrying from generation phase...")
            try:
                # Attempt retry from generation phase
                return _process_llm_and_upload(temp_file_path, bucket, output_s3_path, entity_key, submission_id, retry_from_generation=True, extracted_questions=questions, rico_sf_connection=rico_sf_connection)
            except Exception as retry_e:
                logger.error(f"Retry also failed: {retry_e}")
                rico_sf_gen_failed(submission_id, rico_sf_connection)
        else:
            # Extraction failed or this is already a retry
            if not extraction_complete:
                rico_sf_ext_failed(submission_id, rico_sf_connection)
            else:
                rico_sf_gen_failed(submission_id, rico_sf_connection)
