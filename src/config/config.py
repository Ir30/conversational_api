import os
import re

#for dev env
<<<<<<< HEAD
from dotenv import load_dotenv
load_dotenv('./src/config/dev.env')
env_variable_list = ['API_VERSION', 'REGION', 'OPENAPI_VERSION',
                     'OPENSEARCH:PORT', 'INDEX_NAME', 'OPENSEARCH:HOST','BEDROCK_URL_ENDPOINT',
                     'SERVICE','RETRIEVED_DOCUMENT_SIZE']
=======
# from dotenv import load_dotenv
# load_dotenv('./src/config/dev.env')

env_variable_list = ['API_VERSION', 'REGION', 'OPENAPI_VERSION'
                     ,'OPENSEARCH:PORT', 'INDEX_NAME', 'OPENSEARCH:HOST','BEDROCK_URL_ENDPOINT',
                     'SERVICE','BEDROCK_SONNET_MODEL_ID','BEDROCK_HAIKU_MODEL_ID',
                     'RETRIEVED_DOCUMENT_SIZE','ENV']
>>>>>>> 9c1065731601db2ee217d09589674a45e8029bb0

def load_properties_configuration_file():
    # Check if env variable set - for local testing
    variable_env = {}
    if all(env_name in os.environ for env_name in env_variable_list):
        variable_env.update(os.environ)
    else:
        folder = os.path.dirname(os.path.realpath(__file__))
        prop_file = f'{folder}/env.properties'
        with open(prop_file) as config_file:
            for row in config_file:
                clean_row = row.rstrip()
                if clean_row.startswith('#') or len(clean_row) == 0:
                    continue
                key, value = clean_row.split('=')
                value = re.sub(r'^\S*\s', '', value)
                variable_env[key.upper().strip()] = value.strip()
    print(variable_env)
    return variable_env

env_variable = load_properties_configuration_file()

openapi_version = env_variable['OPENAPI_VERSION']
region = env_variable['REGION']
api_version = env_variable['API_VERSION']
<<<<<<< HEAD
=======
#redis_host = env_variable['REDIS:HOST']
#redis_port = env_variable['REDIS:PORT']
#redis_vault_path = env_variable['REDIS_VAULT_PATH']
#app_id = env_variable['APP_ID']
#vault_url = env_variable['VAULT_URL']
env = env_variable['ENV']
>>>>>>> 9c1065731601db2ee217d09589674a45e8029bb0
opensearch_port = env_variable['OPENSEARCH:PORT']
opensearch_host = env_variable['OPENSEARCH:HOST']
index_name = env_variable['INDEX_NAME']
bedrock_url_endpoint = env_variable['BEDROCK_URL_ENDPOINT']
<<<<<<< HEAD
retrieved_document_size = env_variable['RETRIEVED_DOCUMENT_SIZE']
service = env_variable['SERVICE']
=======
bedrock_sonnet_model_id = env_variable['BEDROCK_SONNET_MODEL_ID']
bedrock_haiku_model_id = env_variable['BEDROCK_HAIKU_MODEL_ID']
retrieved_document_size = env_variable['RETRIEVED_DOCUMENT_SIZE']


>>>>>>> 9c1065731601db2ee217d09589674a45e8029bb0
