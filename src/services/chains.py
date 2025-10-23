from src.utils import prompts, extraction_prompt, Ext_prompt2
from src.config import config
from langchain_aws import ChatBedrock
from src.auth.aws import AWSClass
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough,RunnableLambda
import asyncio
import secrets
import os

class Chains:
    def __init__(self):
        self.prompts = prompts
        self.extraction_prompt = extraction_prompt
        self.extraction_prompt_byte = Ext_prompt2
        self.config = config

        self.haiku_model_id = config.bedrock_haiku_model_id
        self.sonnet_model_id = config.bedrock_sonnet_model_id
        self.sonnet_3_7_model_id = config.bedrock_sonnet_3_7_model_id

        self.bedrock_client = AWSClass().get_bedrock_client()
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
            '.xlsx': 'xlsx'
        }
        self.haiku_model = ChatBedrock(client=self.bedrock_client,
                                       model_id=self.haiku_model_id,
                                       model_kwargs=self.extraction_kwargs,
                                       provider='anthropic'
                                       )
        self.sonnet_model = ChatBedrock(client=self.bedrock_client,
                                        model_id=self.sonnet_model_id,
                                        model_kwargs=self.kwargs,
                                        provider='anthropic'
                                        )
        
        self.sonnet_extraction_model = ChatBedrock(client=self.bedrock_client,
                                        model_id=self.sonnet_3_7_model_id,
                                        model_kwargs=self.extraction_kwargs,
                                        provider='anthropic'
                                        )

    def format_docs(self, docs):
        return "\n\n".join(doc.page_content for doc in docs)    
    
    def question_answer(self,retriver_docs, question, memory, verbose=True):
        retriver = self.format_docs(retriver_docs)
        salt = secrets.token_hex(8)
        if verbose:
            prompt = self.prompts.QUESTION_ANSWER_PROMPT
            rag_chain_from_docs = (
                    {'context' : RunnableLambda(lambda _: retriver), 'question' : RunnablePassthrough(), 'salt' : RunnableLambda(lambda _: salt), 'chat_history': RunnableLambda(lambda _: memory)}
                    | prompt
                    | self.sonnet_model
                    | StrOutputParser()
            )
            return rag_chain_from_docs.ainvoke(question)
        else:
            prompt = self.prompts.QUESTION_ANSWER_PROMPT2   
            rag_chain_from_docs = (
                    {'context' : RunnableLambda(lambda _: retriver), 'question' : RunnablePassthrough(), 'salt' : RunnableLambda(lambda _: salt)}
                    | prompt
                    | self.sonnet_model
                    | StrOutputParser()
            )
            return rag_chain_from_docs.ainvoke(question)
    
    async def extract_questions(self, input_text):
        salt = secrets.token_hex(8)
        extraction_prompt = self.extraction_prompt.QUESTION_EXTRACTION_PROMPT
        extraction_chain = (
            {'input_text': RunnablePassthrough(), 'salt' : RunnableLambda(lambda _: salt)} 
            | extraction_prompt
            | self.sonnet_extraction_model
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

            salt = secrets.token_hex(8)
            # Read the document file into bytes
            with open(document_file_path, "rb") as doc_file:
                doc_bytes = doc_file.read()
            formatted_prompt = self.extraction_prompt_byte.extraction_human_prompt.format(salt=salt)

            # Construct the document message
            inferenceConfig = {
                "maxTokens": 6000,
                "temperature": 0.0,
                "topP": 1.0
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
                    return content[0]['text']
                else:
                    raise ValueError("No content received in response")
            else:
                raise ValueError("Unexpected response format")

        except Exception as e:
            raise Exception(f"Error extracting questions from document: {str(e)}")

    async def _async_bedrock_converse(self, inferenceConfig, messages):
        loop = asyncio.get_event_loop()
        # Run the synchronous bedrock call in a thread pool
        response = await loop.run_in_executor(
            None, 
            lambda: self.bedrock_client.converse(
                modelId=self.sonnet_3_7_model_id,
                messages=messages,
                inferenceConfig=inferenceConfig
            )
        )
        return response

