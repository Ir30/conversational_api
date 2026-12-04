from llmops_observability import track_llm_call
from src.utils import prompts, extraction_prompt, Ext_prompt2, short_ext_prompt
from src.config import config
from langchain_aws import ChatBedrock
from src.auth.aws import AWSClass
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough,RunnableLambda
import asyncio
import anyio
import os
import json
import pandas as pd
import tempfile
import secrets
import re
import logging 
logger = logging.getLogger(__name__)

class Chains:
    def __init__(self):
        self.prompts = prompts
        self.extraction_prompt = extraction_prompt
        self.extraction_prompt_byte = Ext_prompt2
        self.extraction_prompt_short = short_ext_prompt
        self.config = config

        self.haiku_4_5_model_id = config.bedrock_haiku_4_5_model_id

        self.bedrock_client = AWSClass().get_bedrock_client()

        # Guardrail configuration for Q&A only
        self.guardrail_id = config.bedrock_guardrail_id
        self.guardrail_version = config.bedrock_guardrail_version

        self.kwargs = {
            "max_tokens": 3000,
            "temperature": 0.0,
            "top_k": 1,
        }

        self.extraction_kwargs = {
            "max_tokens": 6000,
            "temperature": 0.0,
            "top_k": 1,
        }
        
        self.SUPPORTED_FORMATS = {
            '.pdf': 'pdf',
            '.docx': 'docx',
            '.xls': 'xls',
            '.xlsx': 'xlsx',
            '.txt': 'txt'
        }
        
        self.haiku_4_5_model = ChatBedrock(client=self.bedrock_client,
                                        model_id=self.haiku_4_5_model_id,
                                        model_kwargs=self.kwargs,
                                        guardrails={
                                                "guardrailIdentifier": self.guardrail_id,
                                                "guardrailVersion": self.guardrail_version,
                                                "trace": False,
                                                },
                                        provider='anthropic'
                                        )
        
        self.haiku_4_5_extraction_model = ChatBedrock(client=self.bedrock_client,
                                        model_id=self.haiku_4_5_model_id,
                                        model_kwargs=self.extraction_kwargs,
                                        provider='anthropic'
                                        )

    def format_docs(self, docs):
        return "\n\n".join(doc.page_content for doc in docs)  

    def _is_rico_document(self, metadata):
        haystack = f"{metadata.get('source', '')} {metadata.get('filename', '')}".lower()
        return "rico" in haystack

    def format_docs_rico(self, docs):
        """Label each chunk with its source (rico/other) and last-modified date, when available."""
        blocks = []
        for doc in docs:
            metadata = doc.metadata if isinstance(getattr(doc, "metadata", None), dict) else {}
            source_tag = "rico" if self._is_rico_document(metadata) else "other"
            last_modified = metadata.get("s3_last_modified")
            label = f"Source: {source_tag}"
            if last_modified:
                label += f" | Last Modified: {last_modified}"
            blocks.append(f"[{label}]\n{doc.page_content}")
        return "\n\n".join(blocks)

    @track_llm_call()
    async def question_answer_rico(self, retriver_docs, question, memory):
        retriver = self.format_docs_rico(retriver_docs)
        salt = secrets.token_hex(8)
        prompt = self.prompts.QUESTION_ANSWER_PROMPT_RICO
        rag_chain_from_docs = (
                {'context' : RunnableLambda(lambda _: retriver), 'question' : RunnablePassthrough(), 'salt' : RunnableLambda(lambda _: salt), 'chat_history': RunnableLambda(lambda _: memory)}
                | prompt
                | self.haiku_4_5_model
                | StrOutputParser()
        )
        return await rag_chain_from_docs.ainvoke(question)

    @track_llm_call()
    async def question_answer(self,retriver_docs, question, memory, verbose=True):
        retriver = self.format_docs(retriver_docs)
        #print retereived docs
        # print(retriver)
        salt = secrets.token_hex(8)
        if verbose:
            prompt = self.prompts.QUESTION_ANSWER_PROMPT
            rag_chain_from_docs = (
                    {'context' : RunnableLambda(lambda _: retriver), 'question' : RunnablePassthrough(), 'salt' : RunnableLambda(lambda _: salt), 'chat_history': RunnableLambda(lambda _: memory)}
                    | prompt
                    | self.haiku_4_5_model
                    | StrOutputParser()
            )
            return await rag_chain_from_docs.ainvoke(question)
        else:
            prompt = self.prompts.QUESTION_ANSWER_PROMPT2   
            rag_chain_from_docs = (
                    {'context' : RunnableLambda(lambda _: retriver), 'question' : RunnablePassthrough(), 'salt' : RunnableLambda(lambda _: salt)}
                    | prompt
                    | self.haiku_4_5_model
                    | StrOutputParser()
            )
            return await rag_chain_from_docs.ainvoke(question)
    
    async def extract_questions(self, input_text):
        salt = secrets.token_hex(8)
        extraction_prompt = self.extraction_prompt.QUESTION_EXTRACTION_PROMPT
        extraction_chain = (
            {'input_text': RunnablePassthrough(), 'salt' : RunnableLambda(lambda _: salt)} 
            | extraction_prompt
            | self.haiku_4_5_extraction_model
            | StrOutputParser()
        )
        
        result = await extraction_chain.ainvoke(input_text)
        return result
        
    async def extract_questions_from_document(self, document_file_path):
        try:
            # Check if file exists
            if not os.path.exists(document_file_path):
                raise FileNotFoundError(f"Document file not found: {document_file_path}")

            # Auto-detect format from file extension
            file_extension = os.path.splitext(document_file_path)[1].lower()
            if file_extension in self.SUPPORTED_FORMATS:
                document_format = self.SUPPORTED_FORMATS[file_extension]
            else:
                raise ValueError(f"Unsupported file format: {file_extension}")
            
            # Special handling for Excel files - return early
            if file_extension in ['.xlsx', '.xls']:
                logger.info(f"Processing as Excel file: {document_file_path}")
                return await self._process_excel(document_file_path)

            # Process non-Excel files (PDF, DOCX, TXT)
            salt = secrets.token_hex(8)
            logger.info(f"Processing as {file_extension} file: {document_file_path}")
            # Read the document file into bytes
            async with await anyio.open_file(document_file_path, "rb") as doc_file:
                doc_bytes = await doc_file.read()
            formatted_prompt = self.extraction_prompt_byte.extraction_human_prompt.format(salt=salt)
            # formatted_prompt = self.extraction_prompt_short.extraction_human_prompt.format(salt=salt)

            # Construct the document message
            inferenceConfig = {
                "maxTokens": 30000,  # Increased from 6000 to handle larger documents
                "temperature": 0.0    
            }

            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "document": {
                                "name": "extracted_document",
                                "format": document_format,
                                "source": {
                                    "bytes": doc_bytes
                                }
                            }
                        },
                        {
                            "text": formatted_prompt
                        }
                    ]
                }
            ]

            response = await self._async_bedrock_converse(inferenceConfig, messages)
            
            # Extract and return the response
            if 'output' in response and 'message' in response['output']:
                content = response['output']['message']['content']
                if content and len(content) > 0:
                    result = content[0]['text']
                    # Clean up markdown code blocks (same as _process_excel)
                    result = result.strip()
                    if result.startswith('```'):
                        result = result.lstrip('`').lstrip('json').lstrip('`').strip()
                        if result.endswith('```'):
                            result = result[:-3].strip()
                    
                    # Parse and ensure consistent format with Excel
                    parsed_result = json.loads(result)
                    if isinstance(parsed_result, list):
                        # Wrap list in {"questions": [...]} for consistency with Excel
                        formatted_result = {"questions": parsed_result}
                    elif isinstance(parsed_result, dict) and 'questions' not in parsed_result:
                        # If dict but no "questions" key, wrap it
                        formatted_result = {"questions": [parsed_result]}
                    else:
                        # Already in correct format
                        formatted_result = parsed_result
                    
                    return json.dumps(formatted_result, indent=2)
                else:
                    raise ValueError("No content received in response")
            else:
                raise ValueError("Unexpected response format")

        except Exception as e:
            raise Exception(f"Error extracting questions from document: {str(e)}")

    async def _process_excel(self, excel_path):
        """Process Excel files by splitting into sheets and extracting questions from each"""
        
        # Load the Excel file
        excel_file = pd.ExcelFile(excel_path)
        
        # List to store all extracted questions from all sheets
        all_questions = []
        
        # Track temporary files for cleanup
        temp_files = []
        
        # Create a temporary directory to store individual sheet files
        with tempfile.TemporaryDirectory() as temp_dir:
            # Loop through each sheet and process separately
            for sheet_name in excel_file.sheet_names:
                try:
                    # Load the sheet into a DataFrame
                    df = pd.read_excel(excel_file, sheet_name=sheet_name)
                
                    # Sanitize sheet name for AWS Bedrock (alphanumeric, whitespace, hyphens, parentheses, square brackets only)
                    # Remove special characters and replace multiple spaces with single space
                    sanitized_sheet_name = re.sub(r'[^\w\s\-\(\)\[\]]', '', sheet_name)
                    sanitized_sheet_name = re.sub(r'\s+', ' ', sanitized_sheet_name).strip()
                    
                    # Define temporary file name for each sheet
                    temp_file_path = os.path.join(temp_dir, f"{sheet_name}.xlsx")
                    temp_files.append(temp_file_path)
                    
                    # Save the DataFrame to a temporary Excel file
                    df.to_excel(temp_file_path, index=False)

                    # Read the sheet file as bytes
                    async with await anyio.open_file(temp_file_path, "rb") as sheet_file:
                        sheet_bytes = await sheet_file.read()

                    # Extract questions from this sheet using the same logic as other documents
                    salt = secrets.token_hex(8)
                    # formatted_prompt = self.extraction_prompt_byte.extraction_human_prompt.format(salt=salt)
                    formatted_prompt = self.extraction_prompt_short.extraction_human_prompt.format(salt=salt)
                    
                    # Construct the document message
                    inferenceConfig = {
                        "maxTokens": 30000,  # Increased from 6000 to handle larger sheets
                        "temperature": 0.0
                    }
                    
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "document": {
                                        "name": f"sheet_{sanitized_sheet_name}",
                                        "format": "xlsx",
                                        "source": {
                                            "bytes": sheet_bytes
                                        }
                                    }
                                },
                                {
                                    "text": formatted_prompt
                                }
                            ]
                        }
                    ]
                    
                    response = await self._async_bedrock_converse(inferenceConfig, messages)
                    
                    # Extract and parse the response
                    if 'output' in response and 'message' in response['output']:
                        content = response['output']['message']['content']
                        if content and len(content) > 0:
                            sheet_result = content[0]['text']
                            # print(f"Raw response for sheet '{sheet_name}': {sheet_result}")
                            sheet_result = sheet_result.strip()
                            if sheet_result.startswith('```'):
                                # Remove opening ``` or ```json
                                sheet_result = sheet_result.lstrip('`').lstrip('json').lstrip('`').strip()
                                # Remove closing ```
                                if sheet_result.endswith('```'):
                                    sheet_result = sheet_result[:-3].strip()
                        
                            
                            # Parse the JSON response
                            try:
                                parsed_result = json.loads(sheet_result)
                                
                                # Handle different response formats
                                if isinstance(parsed_result, dict) and 'questions' in parsed_result:
                                    questions = parsed_result['questions']
                                    # Add individual questions to all_questions list
                                    for q in questions:
                                        if isinstance(q, dict):
                                            # q['source_sheet'] = sheet_name
                                            all_questions.append(q)
                                elif isinstance(parsed_result, list):
                                    # If it's directly a list of questions
                                    for q in parsed_result:
                                        if isinstance(q, dict):
                                            # q['source_sheet'] = sheet_name
                                            all_questions.append(q)
                                        
                            except json.JSONDecodeError as e:
                                print(f"Warning: Failed to parse JSON from sheet '{sheet_name}': {e}")
                                continue
                    
                except Exception as e:
                    print(f"Warning: Error processing sheet '{sheet_name}': {str(e)}")
                    continue
            
            # Clean up temporary files
            for temp_file in temp_files:
                try:
                    if os.path.exists(temp_file):
                        os.remove(temp_file)
                except Exception as e:
                    print(f"Warning: Failed to delete temporary file {temp_file}: {e}")
        
        # Return combined results in the same format as other document types
        return json.dumps({"questions": all_questions}, indent=2)
    
    

    async def _async_bedrock_converse(self, inferenceConfig, messages):
        loop = asyncio.get_event_loop()
        # Run the synchronous bedrock call in a thread pool
        response = await loop.run_in_executor(
            None, 
            lambda: self.bedrock_client.converse(
                modelId=self.haiku_4_5_model_id,
                messages=messages,
                inferenceConfig=inferenceConfig
            )
        )
        return response