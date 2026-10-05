import os
import re

#for dev env
# from dotenv import load_dotenv
# load_dotenv('./src/config/dev.env')

env_variable_list = ['OPENAPI_VERSION', 'REGION', 'API_VERSION', 'OPENSEARCH:PORT', 'OPENSEARCH:HOST',
                    'INDEX_NAME', 'ENV', 'SERVICE', 'BEDROCK_URL_ENDPOINT','BEDROCK_GUARDRAIL_ID','BEDROCK_GUARDRAIL_VERSION','RETRIEVED_DOCUMENT_SIZE',
                    'BEDROCK_HAIKU_4_5_MODEL_ID','APP_ID','VAULT_URL','REDIS:HOST','REDIS:PORT','REDIS_VAULT_PATH',
                    'SF_USER','SF_PASSWORD','SF_ROLE','SF_WH','SF_AUTHENTICATOR','SF_ACCOUNT','SF_DATABASE','SF_VAULT_PATH',
                    'RICO_SF_OAUTH_VAULT_PATH','RICO_SF_WH','RICO_SF_ROLE','RICO_SF_OKTA_TOKEN_URL',
                    'RICO_SF_OKTA_JWKS_URL','RICO_SF_OKTA_AUDIENCE','RICO_SF_OKTA_ISSUER',
                    'SMTP_HOST','SMTP_PORT','FRONT_END_URL','RICO_FRONT_END_URL','FROM_ADDR','RICO_FROM_ADDR',
                    'EVAL_APP_ID','EVAL_VAULT_PATH','EVAL_TOKEN_URL','TOKEN_EXPIRY','EVAL_API_URL','LLMOPS_SNS_URL','LLMOPS_S3_BUCKET','LLMOPS_S3_PREFIX']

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
opensearch_port = env_variable['OPENSEARCH:PORT']
opensearch_host = env_variable['OPENSEARCH:HOST']
index_name = env_variable['INDEX_NAME']
env = env_variable['ENV']
bedrock_url_endpoint = env_variable['BEDROCK_URL_ENDPOINT']
bedrock_guardrail_id = env_variable['BEDROCK_GUARDRAIL_ID']
bedrock_guardrail_version = env_variable['BEDROCK_GUARDRAIL_VERSION']
retrieved_document_size = env_variable['RETRIEVED_DOCUMENT_SIZE']
service = env_variable['SERVICE']
bedrock_haiku_4_5_model_id = env_variable['BEDROCK_HAIKU_4_5_MODEL_ID']
app_id = env_variable['APP_ID']
vault_url = env_variable['VAULT_URL']
redis_host = env_variable['REDIS:HOST']
redis_port = env_variable['REDIS:PORT']
redis_vault_path = env_variable['REDIS_VAULT_PATH']
sf_user = env_variable['SF_USER']
sf_password = env_variable['SF_PASSWORD']
sf_role = env_variable['SF_ROLE']
sf_wh = env_variable['SF_WH']
sf_authenticator = env_variable['SF_AUTHENTICATOR']
sf_account = env_variable['SF_ACCOUNT']
sf_database = env_variable['SF_DATABASE']
sf_vault_path = env_variable['SF_VAULT_PATH']
rico_sf_oauth_vault_path = env_variable['RICO_SF_OAUTH_VAULT_PATH']
rico_sf_wh = env_variable['RICO_SF_WH']
rico_sf_role = env_variable['RICO_SF_ROLE']
rico_sf_okta_token_url = env_variable['RICO_SF_OKTA_TOKEN_URL']
rico_sf_okta_jwks_url = env_variable['RICO_SF_OKTA_JWKS_URL']
rico_sf_okta_audience = env_variable['RICO_SF_OKTA_AUDIENCE']
rico_sf_okta_issuer = env_variable['RICO_SF_OKTA_ISSUER']
rico_front_end_url = env_variable['RICO_FRONT_END_URL']
smtp_host = env_variable['SMTP_HOST']
smtp_port = env_variable['SMTP_PORT']
front_end_url = env_variable['FRONT_END_URL']
from_addr = env_variable['FROM_ADDR']
rico_from_addr = env_variable['RICO_FROM_ADDR']
eval_app_id = env_variable['EVAL_APP_ID']
eval_vault_path = env_variable['EVAL_VAULT_PATH']
eval_token_url = env_variable['EVAL_TOKEN_URL']
token_expiry = int(env_variable['TOKEN_EXPIRY'])
eval_api_url = env_variable['EVAL_API_URL']
llmops_sns_url = env_variable['LLMOPS_SNS_URL']
llmops_s3_bucket = env_variable['LLMOPS_S3_BUCKET']
llmops_s3_prefix = env_variable['LLMOPS_S3_PREFIX']

if llmops_sns_url and llmops_s3_bucket:
    os.environ['PROJECT_ID'] = app_id
    os.environ['ENV'] = env
    os.environ['AWS_REGION'] = region
    os.environ['LLMOPS_SNS_EAST'] = llmops_sns_url #LLMOps traces SNS topic
    os.environ['S3_BUCKET_EAST'] = llmops_s3_bucket
    os.environ['LLMOPS_S3_PREFIX'] = llmops_s3_prefix
    print(f"LLMOps SDK configured: PROJECT_ID={app_id}, ENV={env}, LLMOPS_SNS_EAST={llmops_sns_url[:50]}, S3_BUCKET_EAST={llmops_s3_bucket}")
