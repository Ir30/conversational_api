from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import src.utils.prompts as prompts
import src.config.config as config
from langchain_aws import ChatBedrock
from src.auth.aws import AWSClass


class Chains:
    def __init__(self):

        self.prompts = prompts
        self.config = config
        self.StrOutputParser = StrOutputParser
        self.RunnablePassthrough = RunnablePassthrough

        self.haiku_model_id = config.bedrock_haiku_model_id
        self.sonnet_model_id = config.bedrock_sonnet_model_id
        self.kwargs = {
            "max_tokens": 3000,
            "temperature": 0.0,
            "top_k": 1,
            "anthropic_version": "bedrock-2024-10-22"
        }
        self.bedrock_client = AWSClass().get_bedrock_client()
        self.guarded_haiku_model = ChatBedrock(client=self.bedrock_client,
                                               model_id=self.haiku_model_id,
                                               model_kwargs=self.kwargs,
                                               provider='anthropic',
                                            #    guardrails={
                                            #        "guardrailIdentifier": self.config.guardrail_id,
                                            #        "guardrailVersion": self.config.guardrail_version,
                                            #        "trace": False,
                                            #    }
                                               )
        self.haiku_model = ChatBedrock(client=self.bedrock_client,
                                       model_id=self.haiku_model_id,
                                       model_kwargs=self.kwargs,
                                       provider='anthropic'
                                       )
        self.sonnet_model = ChatBedrock(client=self.bedrock_client,
                                        model_id=self.sonnet_model_id,
                                        model_kwargs=self.kwargs,
                                        provider='anthropic'
                                        )
        
    def should_continue(self):
        should_continue = self.prompts.CONTINUE_PROMPT | self.haiku_model | self.StrOutputParser()
        return should_continue

        
    def generic_response(self):
        generic_chain = (
                self.prompts.GENERIC_PROMPT
                | self.guarded_haiku_model
                | self.StrOutputParser()
        )
        return generic_chain

    def question_answer(self):
        rag_chain_from_docs = (
                self.RunnablePassthrough.assign(context=(lambda x: self.format_docs(x["context"])))
                | self.prompts.QUESTION_ANSWER_PROMPT
                | self.sonnet_model
                | self.StrOutputParser()
        )
        return rag_chain_from_docs
    
    def classify(self):
        classify_chain = (
                self.prompts.CLASSIFICATION_PROMPT
                | self.guarded_haiku_model
                | self.StrOutputParser()
        )
        return classify_chain
    
    def question_summarize(self):
        question_generator_chain = (
                self.prompts.QUESTION_GENERATOR_PROMPT
                | self.guarded_haiku_model
                | self.StrOutputParser()
        )
        return question_generator_chain


