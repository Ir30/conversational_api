from llmops_observability import track_function
from src.auth.aws import AWSClass
from langchain_aws import BedrockEmbeddings
from src.config import config
from src.utils import helper
from src.db.osHelper import OpenSearchHelper, OSRetriver
from functools import partial
from src.utils.ensemble_retriever import EnsembleRetriever
import time
from src.services.chains import Chains
import asyncio
from src.db.redisHelper import RedisHelper
from src.utils import prompts
import logging
import re
import json
from src.utils.process_docs_prompts import MULTIPLE_CHOICE_PROMPT, TEXT_PROMPT
from src.utils.citations import inject_citations
from src.utils.eval import extract_kb_metadata, filter_by_faithfulness, sort_by_relevance_score, filter_to_wiki_documents

logger = logging.getLogger(__name__)

class QueryEngine():
    def __init__(self, embedding_function):
        self.embedding_function = embedding_function
        self.opensearch_url = config.opensearch_host
        self.prompts = prompts

    def construct_retriever(self, size):
        os_helper = OpenSearchHelper(self.embedding_function)
        os_client = os_helper.os_client()
        bm25_retriever = OSRetriver(os_client=os_client,
                                    index_name=config.index_name,
                                    body_func=partial(os_helper.bm25_query, size=size),
                                    content_field="text")
        vector_retriever = OSRetriver(os_client=os_client,
                                    index_name=config.index_name,
                                    body_func=partial(os_helper.extract_vector_query, size=size),
                                    content_field="text")
        return EnsembleRetriever(
            retrievers=[bm25_retriever, vector_retriever], weights=[0.5, 0.5], c=60)
    
    async def retrieve_documents(self, query):
        start = time.perf_counter()
        retriever = self.construct_retriever(size=config.retrieved_document_size)
        docs = await retriever.ainvoke(query)
        end = time.perf_counter()
        print(f"Retrieval completed in {end-start} seconds.")
        return docs

    async def query(self, query, memory, verbose=True):

        # Check for empty input
        if not query or not str(query).strip():
            result_ = {
                "context": [],
                "question": query,
                "answer": self.prompts.input_mismatch_response,
                "status_code": 400
            }
            logger.warning("Received empty or unexpected input for query.")
            return result_
        # Add current question to memory
        memory += "\nHuman: {}\n".format(query)
        retriver_response = await self.retrieve_documents(query)
        st = time.time()
        result_ = {"context": retriver_response, "question": query}
        answer = await Chains().question_answer(retriver_docs=retriver_response, question=query, memory=memory, verbose=verbose)
        result_["answer"] = answer
        if "answer" in result_:
            memory += "\nAssistant: {}\n".format(result_["answer"])
        
        # Extract KB metadata and apply citations if available
        kb_metadata = None
        try:
            if retriver_response:
                retriver_response_sorted = sort_by_relevance_score(retriver_response) if hasattr(retriver_response, '__iter__') else retriver_response
                high_faithfulness_docs = filter_by_faithfulness(retriver_response_sorted, min_faithfulness=6) if retriver_response_sorted else []
                kb_source_docs = high_faithfulness_docs if high_faithfulness_docs else retriver_response_sorted
                displayed_kb_docs = kb_source_docs[:3] if kb_source_docs else []
                
                # Log all KB files BEFORE wiki-only filtering
                if displayed_kb_docs:
                    logger.info(f"[KB] Total KB files before wiki filtering: {len(displayed_kb_docs)}")
                    for idx, doc in enumerate(displayed_kb_docs, start=1):
                        filename = doc.metadata.get('filename', 'Unknown') if hasattr(doc, 'metadata') else 'Unknown'
                        source = doc.metadata.get('source', 'N/A') if hasattr(doc, 'metadata') else 'N/A'
                        logger.info(f"[KB] File {idx}: filename={filename} | source={source}")
                
                kb_metadata = extract_kb_metadata(displayed_kb_docs, max_docs=3, wiki_only=True) if displayed_kb_docs else None
                
                # Apply citations only using wiki documents (so citation numbers match KB metadata)
                if kb_metadata:
                    try:
                        # Filter to only wiki docs for citation injection to ensure numbering matches KB metadata
                        wiki_only_docs = filter_to_wiki_documents(displayed_kb_docs)
                        if wiki_only_docs:
                            result_["answer"] = await inject_citations(query, result_["answer"], wiki_only_docs)
                    except Exception as cite_error:
                        logger.error(f"Error applying citations: {cite_error}")
                        # Continue with answer and KB metadata intact
        except Exception as e:
            logger.error(f"Error extracting KB metadata: {e}")
            kb_metadata = None
        
        # Exclude knowledge_base for NEEDS_CLARIFICATION responses (meta-response, not an answer)
        if isinstance(result_.get("answer"), str) and "NEEDS_CLARIFICATION" in result_["answer"]:
            logger.info("[RAG] Excluding knowledge_base for NEEDS_CLARIFICATION response")
            kb_metadata = None
        
        # Always include knowledge_base in response (either with metadata or None)
        result_["knowledge_base"] = kb_metadata
        
        et = time.time()
        logger.info("RAG chain completed in {} seconds.".format(et - st))
        result_["status_code"] = 200
        return result_

class RetrievalAugmentedRunner:
    def __init__(self):
        bedrock_client = AWSClass().get_bedrock_client()
        self.embedding_function = BedrockEmbeddings(client=bedrock_client,
                                               model_id="amazon.titan-embed-text-v2:0")

    async def __call__(self, query, memory, verbose=True):
        query_engine = QueryEngine(self.embedding_function)
        return await query_engine.query(query, memory, verbose)

class Chat:
    def __init__(self, user_id, conversation_id,chat_type):
        self.model = RetrievalAugmentedRunner()
        self.memory = ""
        self.user_id = user_id
        self.conversation_id = conversation_id
        self.chat_type = chat_type
        self.error_count = 0
        self.redis = RedisHelper()

    def load_memory(self):
        flag = False
        st = time.time()
        disable = self.redis.get_disabled_conversation(self.user_id, self.conversation_id, self.chat_type)
        if not disable:
            conv = self.redis.get_conversation_recent(self.user_id, self.conversation_id, self.chat_type)
            for idx, msg in enumerate(conv):
                if isinstance(msg, str):
                    msg = json.loads(msg)
                self.memory += f"Human: {msg['userMsg']}\nAssistant: {msg['botMsg']}\n"
            flag = True
            et = time.time() - st
            logger.info(f'Memory load completed in {et} seconds.')
        return flag
 
    def save_memory(self, question, answer, knowledge_base=None):
        st = time.time()
        self.redis.add_conversation(self.user_id, self.conversation_id, question, answer, self.chat_type, knowledge_base=knowledge_base)
        if not self.valid:
            self.redis.disable_conversation(self.user_id, self.conversation_id, self.chat_type)
        et = time.time() - st
        logger.info(f'Memory save completed in {et} seconds.')
        
    @track_function()
    async def converse(self, question, verbose=True):
        self.valid = self.load_memory()
        if not self.valid:
            return {'context': [], 'question': question, 'answer': "No More Service Allowed", 'status_code': 500}
        res = {}
        res = await self.model(query=question, memory=self.memory, verbose=verbose)
        res = self.process_response(question, res)
        # Save conversation with knowledge_base if available
        knowledge_base = res.get('knowledge_base')
        self.save_memory(question, res.get('answer'), knowledge_base=knowledge_base)
        # self.redis.add_conversation(self.user_id, self.conversation_id, question, res.get('answer'),self.chat_type) 
        return res
    
    def process_response(self, question, res):
        answer = res['answer']
        print(type(answer))
        # Robustly strip followup-like tags (handles <follow up>, <follow-up>, case-insensitive)
        try:
            answer = re.sub(r"<\s*follow[-_\s]?up\s*>(.*?)<\s*/\s*follow[-_\s]?up\s*>", r"\1", answer, flags=re.S | re.IGNORECASE)
        except Exception:
            pass
        # Remove any remaining XML/HTML tags
        try:
            answer = re.sub(r"<[^>]+>", "", answer)
        except Exception:
            pass
        # Remove introductory phrases like "Based on the documents,"
        answer = re.sub(r'^(Based on the (provided )?documents[:,]?)[\s\S]*?\n+', '', answer, flags=re.I)
        res['answer'] = "\n".join([ln.strip() for ln in answer.splitlines() if ln.strip()]).strip()
        return res
    
    async def get_response_by_type(self, qitem):
        res = {}
        memory = ""
        question = helper.input_sanitize(qitem.question)
        qtype = getattr(qitem, "question_type", None) or "text"
        # Check for empty input
        if not question or not str(question).strip():
            return {
                "question": question,
                "answer": prompts.input_mismatch_response,
                "question_type": qtype,
                "status_code": 400
            }        

        # Use QueryEngine to retrieve context documents
        query_engine = QueryEngine(self.model.embedding_function)
        if qtype == "multiple_choice" and hasattr(qitem, "choices") and qitem.choices:
            prompt = MULTIPLE_CHOICE_PROMPT.format(
                question=question,
                choices=", ".join(qitem.choices)
            )
            res = await query_engine.query(prompt, memory, verbose=False)
            answer = res.get('answer', '').strip()
            matched_choice = next((choice for choice in qitem.choices if choice.strip().lower() == answer.lower()), None)
            if not matched_choice:
                matched_choice = next((choice for choice in qitem.choices if choice.strip().lower() in answer.lower()), qitem.choices[0])
            
            return {
                'question': question,
                'choices': qitem.choices,
                'answer': matched_choice,
                'question_type': 'multiple_choice',
                'status_code': res.get('status_code')
            }
        else:
            prompt = TEXT_PROMPT.format(question=question)
            res = await query_engine.query(prompt, memory, verbose=False)
            res = self.process_response(question, res)
            return {
                'question': question,
                'answer': res.get('answer'),
                'question_type': 'text',
                'status_code': res.get('status_code')
            }

    async def process_docs(self, questions: list):
        tasks = [self.get_response_by_type(q) for q in questions]
        responses = await asyncio.gather(*tasks)
        return responses