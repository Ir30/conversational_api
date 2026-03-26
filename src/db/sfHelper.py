import snowflake.connector
import json
import os
from src.config import config
from src.auth.aws import AWSClass
from src.auth.vaultapi import VaultApi
import logging

logger = logging.getLogger(__name__)

class Snowflake:
    def __init__(self, aws_class=AWSClass()):   
        # Determine environment - check if we're in local development
        is_local = os.getenv('ENVIRONMENT', '').lower() == 'local'
        
        # Initialize connection variables
        sf_user = None
        sf_password = None
        
        if not is_local:
            try:
                response = VaultApi(aws_class).get_kv(config.env_variable.get('SF_VAULT_PATH'))
                
                # Parse Vault response with error handling
                data = response.json()
                credentials = (
                    data.get('data', {})
                    .get('data', {})
                    .get('credentials', {})
                )
                
                vault_user = credentials.get('username')
                vault_password = credentials.get('password')
                
                if vault_user and vault_password:
                    sf_user = vault_user
                    sf_password = vault_password
                    print(f"Using Vault credentials for user: {vault_user}")
                else:
                    print("Vault credentials not available, falling back to local config")
                    
            except Exception as e:
                logger.info(f"Failed to fetch Vault credentials: {e}")
        
        # Use local credentials if in local environment or Vault failed
        if is_local or (sf_user is None or sf_password is None):
            sf_user = config.sf_user
            sf_password = config.sf_password
            print(f"Using local config credentials")

        self.conn = snowflake.connector.connect(
            account=config.sf_account,
            user=sf_user,
            password=sf_password,
            role=config.sf_role,
            warehouse=config.sf_wh,
            database=config.sf_database,
            schema='TECH_OPS'
        )

def sf_ext_start(submission_id): #status id-205
    try:
        conn = Snowflake().conn
        cursor = conn.cursor()
        cursor.execute(f"""
            UPDATE {config.sf_database}.TECH_OPS.QUESTIONNAIRE_SUBMISSIONS
            SET STATUS_ID = (
                SELECT STATUS_ID  
                FROM {config.sf_database}.TECH_OPS.QUESTIONNAIRE_STATUS
                WHERE STATUS_NAME = 'AI_Ext_Start'
                LIMIT 1
            )
            WHERE submission_id = {submission_id};
        """)
        conn.commit()
        result = cursor.fetchall()
        print(result)
        print('updated Ext START status')
        return result
    except snowflake.connector.Error as sf_error:
        print(f"Snowflake connection/query error in sf_status_start for submission_id {submission_id}: {sf_error}")
        return None
    except Exception as e:
        print(f"Unexpected error in sf_status_start for submission_id {submission_id}: {e}")
        return None
    finally:
        try:
            cursor.close()
            conn.close()
        except:
            pass

def sf_gen_start(submission_id): ##status id-208
    try:
        conn = Snowflake().conn
        cursor = conn.cursor()
        cursor.execute(f"""
            UPDATE {config.sf_database}.TECH_OPS.QUESTIONNAIRE_SUBMISSIONS
            SET STATUS_ID = (
                SELECT STATUS_ID  
                FROM {config.sf_database}.TECH_OPS.QUESTIONNAIRE_STATUS
                WHERE STATUS_NAME = 'AI_Gen_Start'
                LIMIT 1
            )
            WHERE submission_id = {submission_id};
        """)
        conn.commit()
        result = cursor.fetchall()
        print(result)
        print('updated Gen START status')
        return result
    except snowflake.connector.Error as sf_error:
        print(f"Snowflake connection/query error in sf_status_start for submission_id {submission_id}: {sf_error}")
        return None
    except Exception as e:
        print(f"Unexpected error in sf_status_start for submission_id {submission_id}: {e}")
        return None
    finally:
        try:
            cursor.close()
            conn.close()
        except:
            pass

def sf_ext_complete(submission_id): #status id-206
    try:
        conn = Snowflake().conn
        cursor = conn.cursor()
        cursor.execute(f"""
            UPDATE {config.sf_database}.TECH_OPS.QUESTIONNAIRE_SUBMISSIONS
            SET STATUS_ID = (
                SELECT STATUS_ID
                FROM {config.sf_database}.TECH_OPS.QUESTIONNAIRE_STATUS
                WHERE STATUS_NAME = 'AI_Ext_Complete'
                LIMIT 1
            )
            WHERE submission_id = {submission_id};
        """)
        conn.commit()
        result = cursor.fetchall()
        print(result)
        print('updated Ext COMPLETE status')
        return result
    except snowflake.connector.Error as sf_error:
        print(f"Snowflake connection/query error in sf_status_complete for submission_id {submission_id}: {sf_error}")
        return None
    except Exception as e:
        print(f"Unexpected error in sf_status_complete for submission_id {submission_id}: {e}")
        return None
    finally:
        try:
            cursor.close()
            conn.close()
        except:
            pass

def sf_gen_complete(submission_id): #status id-209
    try:
        conn = Snowflake().conn
        cursor = conn.cursor()
        cursor.execute(f"""
            UPDATE {config.sf_database}.TECH_OPS.QUESTIONNAIRE_SUBMISSIONS
            SET STATUS_ID = (
                SELECT STATUS_ID
                FROM {config.sf_database}.TECH_OPS.QUESTIONNAIRE_STATUS
                WHERE STATUS_NAME = 'AI_Gen_Complete'
                LIMIT 1
            )
            WHERE submission_id = {submission_id};
        """)
        conn.commit()
        result = cursor.fetchall()
        print(result)
        print('updated Gen COMPLETE status')
        return result
    except snowflake.connector.Error as sf_error:
        print(f"Snowflake connection/query error in sf_status_complete for submission_id {submission_id}: {sf_error}")
        return None
    except Exception as e:
        print(f"Unexpected error in sf_status_complete for submission_id {submission_id}: {e}")
        return None
    finally:
        try:
            cursor.close()
            conn.close()
        except:
            pass

def sf_ext_failed(submission_id): #status id-207
    try:
        conn = Snowflake().conn
        cursor = conn.cursor()
        cursor.execute(f"""
            UPDATE {config.sf_database}.TECH_OPS.QUESTIONNAIRE_SUBMISSIONS
            SET STATUS_ID = (
                SELECT STATUS_ID
                FROM {config.sf_database}.TECH_OPS.QUESTIONNAIRE_STATUS
                WHERE STATUS_NAME = 'AI_Ext_Failed'
                LIMIT 1
            )
            WHERE submission_id = {submission_id};
        """)
        conn.commit()
        result = cursor.fetchall()
        print(result)
        print('updated Ext FAILED status')
        return result
    except snowflake.connector.Error as sf_error:
        print(f"Snowflake connection/query error in sf_status_complete for submission_id {submission_id}: {sf_error}")
        return None
    except Exception as e:
        print(f"Unexpected error in sf_status_complete for submission_id {submission_id}: {e}")
        return None
    finally:
        try:
            cursor.close()
            conn.close()
        except:
            pass

def sf_gen_failed(submission_id): #status id-210
    try:
        conn = Snowflake().conn
        cursor = conn.cursor()
        cursor.execute(f"""
            UPDATE {config.sf_database}.TECH_OPS.QUESTIONNAIRE_SUBMISSIONS
            SET STATUS_ID = (
                SELECT STATUS_ID
                FROM {config.sf_database}.TECH_OPS.QUESTIONNAIRE_STATUS
                WHERE STATUS_NAME = 'AI_Gen_Failed'
                LIMIT 1
            )
            WHERE submission_id = {submission_id};
        """)
        conn.commit()
        result = cursor.fetchall()
        print(result)
        print('updated Gen FAILED status')
        return result
    except snowflake.connector.Error as sf_error:
        print(f"Snowflake connection/query error in sf_status_complete for submission_id {submission_id}: {sf_error}")
        return None
    except Exception as e:
        print(f"Unexpected error in sf_status_complete for submission_id {submission_id}: {e}")
        return None
    finally:
        try:
            cursor.close()
            conn.close()
        except:
            pass

def sf_update_history(submission_id):
    try:
        conn = Snowflake().conn
        cursor = conn.cursor()
        cursor.execute(f"""
            INSERT INTO {config.sf_database}.TECH_OPS.QUESTIONNAIRE_SUBMISSION_STATUS_HISTORY (SUBMISSION_ID, STATUS_ID, UPDATED_BY, UPDATED_DT)
            SELECT SUBMISSION_ID, STATUS_ID, SUBMITTED_BY, CURRENT_TIMESTAMP()
            FROM {config.sf_database}.TECH_OPS.QUESTIONNAIRE_SUBMISSIONS
            WHERE SUBMISSION_ID = {submission_id};
        """)
        result = cursor.fetchall()
        print(result)
        return result
    except snowflake.connector.Error as sf_error:
        print(f"Snowflake connection/query error for submission_id {submission_id}: {sf_error}")
        return None
    except Exception as e:
        print(f"Unexpected error in sf_update_history for submission_id {submission_id}: {e}")
        return None
    finally:
        try:
            cursor.close()
            conn.close()
        except:
            pass 

def sf_fetch_email(submission_id):
    try:
        conn = Snowflake().conn
        cursor = conn.cursor()
        cursor.execute(f"""
            SELECT FILE_NAME, SUBMITTED_BY
            FROM {config.sf_database}.TECH_OPS.QUESTIONNAIRE_SUBMISSIONS
            WHERE SUBMISSION_ID = {submission_id};
        """)
        result = cursor.fetchone()
        if result:
            file_name, submitted_by = result
            email = f"{submitted_by}@verisk.com"
            return file_name, email
        else:
            return None, None
    except snowflake.connector.Error as sf_error:
        logger.error(f"Snowflake connection/query error in sf_fetch_email for submission_id {submission_id}: {sf_error}")
        return None, None
    except Exception as e:
        logger.error(f"Unexpected error in sf_fetch_email for submission_id {submission_id}: {e}")
        return None, None
    finally:
        try:
            cursor.close()
            conn.close()
        except:
            pass