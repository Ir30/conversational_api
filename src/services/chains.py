from src.utils import prompts, extraction_prompt
from src.config import config
from langchain_aws import ChatBedrock
from src.auth.aws import AWSClass
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough,RunnableLambda
import secrets

class Chains:
    def __init__(self):
        self.prompts = prompts
        self.extraction_prompt = extraction_prompt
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

