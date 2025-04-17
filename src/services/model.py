from src.utils.cacheHelper import CustomSemanticCache
from src.auth.aws import AWSClass
from langchain_aws import BedrockEmbeddings
from src.config import config
from src.db.osHelper import OpenSearchHelper, OSRetriver
from functools import partial
from langchain.retrievers import EnsembleRetriever
import re, time, asyncio, secrets, json
from src.services.chains import Chains
import src.utils.prompts as prompts
from concurrent.futures import ThreadPoolExecutor
from src.utils.helper import context_chain, context_chain_with_additional_docs
from src.db.redis_helper import RedisHelper
from src.utils.helper import sort_metadata


class QueryEngine():
    def __init__(self, embedding_function, semantic_cache):
        self.embedding_function = embedding_function
        self.custom_cache = semantic_cache
        self.opensearch_url = config.opensearch_host

    def construct_retriever(self, size):
        os_helper = OpenSearchHelper(self.embedding_function)
        os_client = os_helper.os_client()
        bm25_retriever = OSRetriver(os_client=os_client,
                                    index_name=config.index_name,
                                    body_func=partial(os_helper.bm25_query, size=size),
                                    content_field="text")
        vector_retriever = OSRetriver(os_client=os_client,
                                    index_name=config.index_name,
                                    body_func=partial(os_helper.exact_vector_query, size=size),
                                    content_field="text")
        return EnsembleRetriever(
            retrievers=[bm25_retriever, vector_retriever], weights=[0.5, 0.5], c=60
        )
    
    async def question_summarize(self, question, memory):
        st = time.time()
        salt = secrets.token_hex(8)
        summary = await Chains().question_summarize().ainvoke({"question": question, "chat_history": memory, "salt": salt})
        et = time.time() - st
        print(f'Question generator completed in {et} seconds.')
        print(summary)
        keyword_reg = re.compile('.*?<keyword>(.*?)</keyword>', flags=re.S)
        keywords = ' '.join(re.findall(keyword_reg, summary))
 
        res_reg = re.compile('.*?<response>(.*?)</response>', flags=re.S)
        match = res_reg.match(summary)
        res = ""
        if match:
            res = match.groups()[0].strip()
        summary = re.sub(re.compile('<[^>]+>'), '', res)
        if not keywords:
            keywords = summary
        return summary, keywords
    
    async def classification(self, summary):
        st = time.time()
        salt = secrets.token_hex(8)
        category = await Chains().classify().ainvoke({"prompt": summary, "salt": salt})
 
        if "prompt attack" in category.lower() or category.lower() in prompts.apology_templates['template3'].lower():
            return "Unrelated"
 
        res_reg = re.compile('.*?<response>(.*?)</response>', flags=re.S)
        match = res_reg.match(category)
        res = ""
        if match:
            res = match.groups()[0].strip()
        category = re.sub(re.compile('<[^>]+>'), '', res)
        et = time.time() - st
        print(f'Classification completed in {et} seconds.')
        return category
    
    async def should_continue(self, obj):
        """
        Check if the question can be answered with the current context
        Returns: 'yes' or 'no'
        """
        start = time.time()
        cont = await Chains().should_continue().ainvoke({"context": obj['context'], "question": obj['question']})
        print(cont)
        res_reg = re.compile('.*?<response>(.*?)</response>', flags=re.S)
        match = res_reg.match(cont)
        cont = match.groups()[0].strip()
        end = time.time()
        print(f'Should continue completed in {end - start} seconds.')
        return cont
    
    async def generic_reply(self, summary):
        st = time.time()
        reply = await Chains().generic_response().ainvoke({"prompt": summary})
 
        res_reg = re.compile('.*?<response>(.*?)</response>', flags=re.S)
        match = res_reg.match(reply)
        res = ""
        if match:
            res = match.groups()[0].strip()
        reply = re.sub(re.compile('<[^>]+>'), '', res)
        et = time.time()
        print(f'General Response completed in {et - st} seconds.')
        return reply
    
    async def _retrieve_documents(self, keywords,summary, version):
        start = time.perf_counter()
        if version == 'v1':
            # Check if the question is cached in OpenSearch
            cached_response = self.custom_cache.lookup(summary)
            print(f"Cached_response: {cached_response}")
            if cached_response:
                return True, cached_response
        retriever = self.construct_retriever(size=15)
        docs = await retriever.ainvoke(keywords)
        end = time.perf_counter()
        print(f"Retrieval completed in {end-start} seconds.")
        return False, docs
    
    async def query(self, question, memory, version,stream):
        try:
            summary, keywords = await self.question_summarize(question, memory)
            if summary.lower() in prompts.apology_templates['template3'].lower():
                return {
                    "answer": prompts.apology_templates['template3'],
                    "context": [],
                    "question": question,
                    "status_code": 400
                }
 
            start = time.perf_counter()
            loop = asyncio.get_running_loop()
            with ThreadPoolExecutor() as pool:
                classification_task = loop.run_in_executor(pool, asyncio.run, self.classification(summary))
                retrieval_task = loop.run_in_executor(pool, asyncio.run, self._retrieve_documents(keywords,summary, version))
                
                try:
                    category = await classification_task
                    if category.lower() in ('general', 'unrelated'):
                        retrieval_task.cancel()
 
                        if category.lower() == 'general':
                            reply = await self.generic_reply(summary)
                            return {
                                "answer": reply,
                                "context": [],
                                "category": "General",
                                "question": summary,
                                "status_code": 200
                            }
                        elif category.lower() == 'unrelated':
                            return {
                                "answer": prompts.apology_templates['template3'],
                                "context": [],
                                "category": "Unrelated",
                                "question": summary,
                                "status_code": 400
                            }
                    else:
                        print ('awaiting retrieval task', flush=True)  
                        
                        is_cached, res = await retrieval_task
                        if is_cached:
                            return res
                        docs = res
                except asyncio.CancelledError:
                    print(f'Retrieval task was cancelled because category = {category}')
                finally:
                    end = time.perf_counter()
                    print(f"total time for classification and retrieval is {end-start} seconds.")
            st = time.time()
            result_ = {"context": docs, "question": summary}
            full_context = result_.copy()
            can_be_answered = 'yes'
 
            result_ = context_chain(full_context)
            can_be_answered = await self.should_continue(result_)
            if 'no' in can_be_answered:
                result_ = context_chain_with_additional_docs(full_context, result_['context'])
            et = time.time()
            print(f'Rag chain completed in {et - st} seconds.')
            if not stream:
                answer = await Chains().question_answer().ainvoke({'context':res,'question':question})
                result_["answer"] = answer
            result_['status_code'] = 200
            return result_
        except Exception as e:
            print(f"An error occurred: {str(e)}")
            return {
                "answer": prompts.apology_templates['template1'],
                "context": [],
                "question": question,
                "status_code": 400
            }
    
        

class RetrievalAugmentedRunner:
    def __init__(self, semantic_cache):
        bedrock_client = AWSClass().get_bedrock_client()
        self.embedding_function = BedrockEmbeddings(client=bedrock_client,
                                               model_id="amazon.titan-embed-text-v2:0")
        self.semantic_cache = semantic_cache

    async def __call__(self, query, memory, version, stream):
        query_engine = QueryEngine(self.embedding_function, self.semantic_cache)
        return await query_engine.query(query, memory, version, stream)

class Chat:
    def __init__(self, user_id, conversation_id):
        self.redis = RedisHelper()
        self.semantic_cache = CustomSemanticCache()
        self.model = RetrievalAugmentedRunner(self.semantic_cache)      
        self.memory = ""
        self.user_id = user_id
        self.conversation_id = conversation_id
        self.error_count = 0

    def save_memory(self, question, summary, answer, metadata):
        st = time.time()
        self.redis.add_conversation(self.user_id, self.conversation_id, question, summary, answer, metadata)
        if not self.valid:
            self.redis.disable_conversation(self.user_id, self.conversation_id)
        et = time.time() - st
        print(f'Memory save completed in {et} seconds.')

    def load_memory(self):
        flag = False
        st = time.time()
        disable = self.redis.get_disabled_conversation(self.user_id, self.conversation_id)
        if not disable:
            conv = self.redis.get_conversation_recent(self.user_id, self.conversation_id)
            for idx, msg in enumerate(conv):
                msg = json.loads(msg)
                self.memory += f"Human: {msg['userMsg']}\nAssistant: {msg['botMsg']}\n"
                if idx >= (len(conv) - 2) and \
                (prompts.apology_templates['template1'].lower() in msg['botMsg'].lower() or prompts.apology_templates['template2'].lower() in msg['botMsg'].lower() or prompts.apology_templates['template3'].lower() in msg['botMsg'].lower()):
                    self.error_count += 1
            flag = True
            et = time.time() - st
            print(f'Memory load completed in {et} seconds.')
        return flag

    async def converse(self, question, version='v1'):
        self.valid = self.load_memory()
        if not self.valid:
            return {'answer': "No More Service Allowed", 'question': question, 'metadata': '[]', 'source_docs': '[]', 'status': self.valid,
                    'status_code': 500}
        res = await self.model(question, self.memory, version, stream=False)
        res = self.process_response(question,res, version)
        return res

    def process_response(self, question, res, version):
        metadata_list = []
        answer = res['answer']
        status_code = res['status_code']

        if prompts.apology_templates['template1'].lower() in answer.lower() or prompts.apology_templates['template2'].lower() in answer.lower():
            if self.error_count < 2:
                answer = prompts.apology_templates['template1']
            else:
                answer = prompts.apology_templates['template2']
                self.valid = False
        elif prompts.apology_templates['template3'].lower() in answer.lower():
            if self.error_count >= 2:
                answer = prompts.apology_templates['template2']
                self.valid = False
        elif res.get('category', '').lower() == 'general':
            pass
        else:
            answer_reg = re.compile('.*?<answer>(.*?)</answer>', flags=re.S)
            match = answer_reg.match(answer)
            if match:
                answer = match.groups()[0].strip()
            if 'is_cached' in res:
                metadata_list = res['context']
            elif version == 'v1':
                if self.error_count > 2:
                    answer = prompts.apology_templates['template2']
                    status_code = 500
                    metadata_list = []
                    self.valid = False
                else:
                    status_code = 200
                    self.valid = True
                    metadata_list = sort_metadata(res['context'])
                # Cache the question, context and response
                self.semantic_cache.update(res['question'], answer, sort_metadata(res['context']))
            else:
                metadata_list = sort_metadata(res['context'])
        self.save_memory(question,res['question'], answer, metadata_list)
        return {'question': res['question'], 'answer': answer, 'metadata': metadata_list,
                 'status_code': status_code,'status': self.valid}


   
