import os
import re

#for dev env
from dotenv import load_dotenv
load_dotenv('./src/config/dev.env')

env_variable_list = ['API_VERSION', 'OPENAPI_VERSION', 'REGION', 
                    'OPENSEARCH:PORT', 'INDEX_NAME', 'OPENSEARCH:HOST']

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
api_version = env_variable['API_VERSION']
region = env_variable['REGION']
opensearch_port = env_variable['OPENSEARCH:PORT']
opensearch_host = env_variable['OPENSEARCH:HOST']
index_name = env_variable['INDEX_NAME']
service = env_variable['SERVICE']
env = env_variable['ENV']


