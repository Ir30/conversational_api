import logging
import os

import jwt
import requests
import snowflake.connector
from jwt.exceptions import ExpiredSignatureError, InvalidAudienceError, InvalidSignatureError

from src.config import config
from src.auth.aws import AWSClass
from src.auth.vaultapi import VaultApi

logger = logging.getLogger(__name__)


class RicoSnowflake:
    def __init__(self, aws_class=None):
        # Determine environment - check if we're in local development
        is_local = os.getenv('ENVIRONMENT', '').lower() == 'local'
        
        # If local, use direct credentials from config (already loaded from dev.env at app startup)
        if is_local:
            sf_user = config.sf_user
            sf_password = config.sf_password
            
            if not sf_user or not sf_password:
                raise ValueError("RICO Snowflake local credentials (SF_USER, SF_PASSWORD) not found in dev.env")
            
            self.conn = snowflake.connector.connect(
                account=config.sf_account,
                user=sf_user,
                password=sf_password,
                role=config.sf_role,
                warehouse=config.sf_wh,
                database=config.sf_database,
                schema="RICO",
            )
            logger.info("RICO Snowflake connection established using local credentials")
            return
        
        # OAuth flow for non-local environments
        response = VaultApi(aws_class or AWSClass()).get_kv(
            config.rico_sf_oauth_vault_path
        )
        if not response.ok:
            raise ValueError(
                f"RICO Snowflake OAuth Vault lookup failed with status "
                f"{response.status_code}: {response.text[:500]}"
            )
        credentials = response.json().get("data", {}).get("data", {}).get("credentials", {})
        client_id = credentials.get("client_id")
        client_secret = credentials.get("client_secret")
        if not client_id or not client_secret:
            raise ValueError("RICO Snowflake OAuth credentials not found in Vault response")

        token_response = requests.post(
            config.rico_sf_okta_token_url,
            headers={"Content-type": "application/x-www-form-urlencoded;charset=UTF-8"},
            data={
                "grant_type": "client_credentials",
                "client_id": client_id,
                "client_secret": client_secret,
                "scope": "session:role-any",
            },
        )
        token_response.raise_for_status()
        token = token_response.json()

        try:
            jwks_client = jwt.PyJWKClient(config.rico_sf_okta_jwks_url)
            signing_key = jwks_client.get_signing_key_from_jwt(token["access_token"])
            claims = jwt.decode(
                token["access_token"],
                signing_key.key,
                algorithms=["RS256"],
                audience=config.rico_sf_okta_audience,
                issuer=config.rico_sf_okta_issuer,
            )
        except (ExpiredSignatureError, InvalidAudienceError, InvalidSignatureError) as error:
            logger.error("RICO Snowflake OAuth JWT verification failed: %s", error)
            raise

        self.conn = snowflake.connector.connect(
            account=config.sf_account,
            user=claims["snowflake_username"],
            authenticator="oauth",
            token=token["access_token"],
            database=config.sf_database,
            role=config.rico_sf_role,
            warehouse=config.rico_sf_wh,
            schema="RICO",
        )


def _resolve_connection(connection):
    owns_connection = connection is None
    return connection or RicoSnowflake().conn, owns_connection


def rico_sf_get_status_ids(submission_id, status_code, connection=None):
    """Return the current and target status IDs for a RICO submission."""
    connection, owns_connection = _resolve_connection(connection)
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"""
            SELECT STATUS_ID
            FROM {config.sf_database}.RICO.RICO_QUESTIONNAIRE_SUBMISSIONS
            WHERE SUBMISSION_ID = %s
            """,
            (submission_id,),
        )
        current_status = cursor.fetchone()
        if current_status is None:
            raise ValueError(f"RICO submission not found: {submission_id}")

        cursor.execute(
            f"""
            SELECT STATUS_ID
            FROM {config.sf_database}.RICO.RICO_QUESTIONNAIRE_SUBMISSION_STATUS
            WHERE STATUS_CODE = %s
            """,
            (status_code,),
        )
        target_status = cursor.fetchone()
        if target_status is None:
            raise ValueError(f"RICO status code not found: {status_code}")

        return current_status[0], target_status[0]
    finally:
        if cursor is not None:
            cursor.close()
        if owns_connection and connection is not None:
            connection.close()


def rico_sf_ext_start(submission_id, connection=None):
    """Set a RICO submission to the AI extraction-start status."""
    connection, owns_connection = _resolve_connection(connection)
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"""
            UPDATE {config.sf_database}.RICO.RICO_QUESTIONNAIRE_SUBMISSIONS
            SET STATUS_ID = (
                SELECT STATUS_ID
                FROM {config.sf_database}.RICO.RICO_QUESTIONNAIRE_SUBMISSION_STATUS
                WHERE STATUS_CODE = %s
            )
            WHERE SUBMISSION_ID = %s
            """,
            ("AI_EXT_START", submission_id),
        )
        connection.commit()
        return cursor.rowcount
    except snowflake.connector.Error as sf_error:
        logger.error(
            "Snowflake error setting RICO extraction start status for submission_id "
            "%s: %s",
            submission_id,
            sf_error,
        )
        return None
    except Exception as error:
        logger.error(
            "Unexpected error setting RICO extraction start status for submission_id "
            "%s: %s",
            submission_id,
            error,
        )
        return None
    finally:
        if cursor is not None:
            cursor.close()
        if owns_connection and connection is not None:
            connection.close()


def rico_sf_gen_start(submission_id, connection=None):
    """Set a RICO submission to the AI generation-start status."""
    connection, owns_connection = _resolve_connection(connection)
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"""
            UPDATE {config.sf_database}.RICO.RICO_QUESTIONNAIRE_SUBMISSIONS
            SET STATUS_ID = (
                SELECT STATUS_ID
                FROM {config.sf_database}.RICO.RICO_QUESTIONNAIRE_SUBMISSION_STATUS
                WHERE STATUS_CODE = %s
            )
            WHERE SUBMISSION_ID = %s
            """,
            ("AI_GEN_START", submission_id),
        )
        connection.commit()
        return cursor.rowcount
    except snowflake.connector.Error as sf_error:
        logger.error(
            "Snowflake error setting RICO generation start status for submission_id "
            "%s: %s",
            submission_id,
            sf_error,
        )
        return None
    except Exception as error:
        logger.error(
            "Unexpected error setting RICO generation start status for submission_id "
            "%s: %s",
            submission_id,
            error,
        )
        return None
    finally:
        if cursor is not None:
            cursor.close()
        if owns_connection and connection is not None:
            connection.close()


def rico_sf_ext_complete(submission_id, connection=None):
    """Set a RICO submission to the AI extraction-complete status."""
    connection, owns_connection = _resolve_connection(connection)
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"""
            UPDATE {config.sf_database}.RICO.RICO_QUESTIONNAIRE_SUBMISSIONS
            SET STATUS_ID = (
                SELECT STATUS_ID
                FROM {config.sf_database}.RICO.RICO_QUESTIONNAIRE_SUBMISSION_STATUS
                WHERE STATUS_CODE = %s
            )
            WHERE SUBMISSION_ID = %s
            """,
            ("AI_EXT_COMPLETE", submission_id),
        )
        connection.commit()
        return cursor.rowcount
    except snowflake.connector.Error as sf_error:
        logger.error(
            "Snowflake error setting RICO extraction complete status for "
            "submission_id %s: %s",
            submission_id,
            sf_error,
        )
        return None
    except Exception as error:
        logger.error(
            "Unexpected error setting RICO extraction complete status for "
            "submission_id %s: %s",
            submission_id,
            error,
        )
        return None
    finally:
        if cursor is not None:
            cursor.close()
        if owns_connection and connection is not None:
            connection.close()


def rico_sf_ext_failed(submission_id, connection=None):
    """Set a RICO submission to the AI extraction-failed status."""
    connection, owns_connection = _resolve_connection(connection)
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"""
            UPDATE {config.sf_database}.RICO.RICO_QUESTIONNAIRE_SUBMISSIONS
            SET STATUS_ID = (
                SELECT STATUS_ID
                FROM {config.sf_database}.RICO.RICO_QUESTIONNAIRE_SUBMISSION_STATUS
                WHERE STATUS_CODE = %s
            )
            WHERE SUBMISSION_ID = %s
            """,
            ("AI_EXT_FAILED", submission_id),
        )
        connection.commit()
        return cursor.rowcount
    except snowflake.connector.Error as sf_error:
        logger.error(
            "Snowflake error setting RICO extraction failed status for "
            "submission_id %s: %s",
            submission_id,
            sf_error,
        )
        return None
    except Exception as error:
        logger.error(
            "Unexpected error setting RICO extraction failed status for "
            "submission_id %s: %s",
            submission_id,
            error,
        )
        return None
    finally:
        if cursor is not None:
            cursor.close()
        if owns_connection and connection is not None:
            connection.close()


def rico_sf_gen_complete(submission_id, connection=None):
    """Set a RICO submission to the AI generation-complete status."""
    connection, owns_connection = _resolve_connection(connection)
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"""
            UPDATE {config.sf_database}.RICO.RICO_QUESTIONNAIRE_SUBMISSIONS
            SET STATUS_ID = (
                SELECT STATUS_ID
                FROM {config.sf_database}.RICO.RICO_QUESTIONNAIRE_SUBMISSION_STATUS
                WHERE STATUS_CODE = %s
            )
            WHERE SUBMISSION_ID = %s
            """,
            ("AI_GEN_COMPLETE", submission_id),
        )
        connection.commit()
        return cursor.rowcount
    except snowflake.connector.Error as sf_error:
        logger.error(
            "Snowflake error setting RICO generation complete status for "
            "submission_id %s: %s",
            submission_id,
            sf_error,
        )
        return None
    except Exception as error:
        logger.error(
            "Unexpected error setting RICO generation complete status for "
            "submission_id %s: %s",
            submission_id,
            error,
        )
        return None
    finally:
        if cursor is not None:
            cursor.close()
        if owns_connection and connection is not None:
            connection.close()


def rico_sf_gen_failed(submission_id, connection=None):
    """Set a RICO submission to the AI generation-failed status."""
    connection, owns_connection = _resolve_connection(connection)
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"""
            UPDATE {config.sf_database}.RICO.RICO_QUESTIONNAIRE_SUBMISSIONS
            SET STATUS_ID = (
                SELECT STATUS_ID
                FROM {config.sf_database}.RICO.RICO_QUESTIONNAIRE_SUBMISSION_STATUS
                WHERE STATUS_CODE = %s
            )
            WHERE SUBMISSION_ID = %s
            """,
            ("AI_GEN_FAILED", submission_id),
        )
        connection.commit()
        return cursor.rowcount
    except snowflake.connector.Error as sf_error:
        logger.error(
            "Snowflake error setting RICO generation failed status for "
            "submission_id %s: %s",
            submission_id,
            sf_error,
        )
        return None
    except Exception as error:
        logger.error(
            "Unexpected error setting RICO generation failed status for "
            "submission_id %s: %s",
            submission_id,
            error,
        )
        return None
    finally:
        if cursor is not None:
            cursor.close()
        if owns_connection and connection is not None:
            connection.close()


def rico_sf_update_history(submission_id, from_status_id, to_status_id, connection=None):
    """Insert a RICO submission status transition into the history table."""
    connection, owns_connection = _resolve_connection(connection)
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"""
            INSERT INTO {config.sf_database}.RICO.RICO_SUBMISSION_STATUS_HISTORY
                (SUBMISSION_ID, FROM_STATUS_ID, TO_STATUS_ID,
                 STATUS_CHANGE_COMMENT, CHANGED_BY, CHANGED_DT)
            SELECT
                %s,
                %s,
                %s,
                NULL,
                SUBMITTED_BY,
                CONVERT_TIMEZONE('UTC', CURRENT_TIMESTAMP())::TIMESTAMP_NTZ
            FROM {config.sf_database}.RICO.RICO_QUESTIONNAIRE_SUBMISSIONS
            WHERE SUBMISSION_ID = %s
            """,
            (submission_id, from_status_id, to_status_id, submission_id),
        )
        connection.commit()
        return cursor.rowcount
    except snowflake.connector.Error as sf_error:
        logger.error(
            "Snowflake error inserting RICO status history for submission_id "
            "%s: %s",
            submission_id,
            sf_error,
        )
        return None
    except Exception as error:
        logger.error(
            "Unexpected error inserting RICO status history for submission_id "
            "%s: %s",
            submission_id,
            error,
        )
        return None
    finally:
        if cursor is not None:
            cursor.close()
        if owns_connection and connection is not None:
            connection.close()


def rico_sf_fetch_email(submission_id, connection=None):
    """Return the submitter's Verisk email for a RICO submission."""
    connection, owns_connection = _resolve_connection(connection)
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"""
            SELECT SUBMITTED_BY
            FROM {config.sf_database}.RICO.RICO_QUESTIONNAIRE_SUBMISSIONS
            WHERE SUBMISSION_ID = %s
            """,
            (submission_id,),
        )
        result = cursor.fetchone()
        if not result or not result[0]:
            return None

        submitted_by = str(result[0]).strip()
        if "@verisk.com" in submitted_by.lower():
            return submitted_by
        return f"{submitted_by}@verisk.com"
    except snowflake.connector.Error as sf_error:
        logger.error(
            "Snowflake error fetching RICO email for submission_id %s: %s",
            submission_id,
            sf_error,
        )
        return None
    except Exception as error:
        logger.error(
            "Unexpected error fetching RICO email for submission_id %s: %s",
            submission_id,
            error,
        )
        return None
    finally:
        if cursor is not None:
            cursor.close()
        if owns_connection and connection is not None:
            connection.close()


def rico_sf_insert_output_artifact(submission_id, file_name, s3_file_path, connection=None):
    """Insert the completed output JSON artifact for a RICO submission."""
    connection, owns_connection = _resolve_connection(connection)
    cursor = None
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"""
            INSERT INTO {config.sf_database}.RICO.RICO_SUBMISSION_ARTIFACT
                (SUBMISSION_ID, ARTIFACT_TYPE, ARTIFACT_STATUS, FILE_NAME,
                 S3_FILE_PATH, CREATED_BY, CREATED_DT, UPDATED_BY, UPDATED_DT)
            SELECT
                %s,
                'OUTPUT',
                'ACTIVE',
                %s,
                %s,
                SUBMITTED_BY,
                CONVERT_TIMEZONE('UTC', CURRENT_TIMESTAMP())::TIMESTAMP_NTZ,
                SUBMITTED_BY,
                CONVERT_TIMEZONE('UTC', CURRENT_TIMESTAMP())::TIMESTAMP_NTZ
            FROM {config.sf_database}.RICO.RICO_QUESTIONNAIRE_SUBMISSIONS
            WHERE SUBMISSION_ID = %s
            """,
            (submission_id, file_name, s3_file_path, submission_id),
        )
        connection.commit()
        return cursor.rowcount
    except snowflake.connector.Error as sf_error:
        logger.error(
            "Snowflake error inserting RICO output artifact for submission_id "
            "%s: %s",
            submission_id,
            sf_error,
        )
        return None
    except Exception as error:
        logger.error(
            "Unexpected error inserting RICO output artifact for submission_id "
            "%s: %s",
            submission_id,
            error,
        )
        return None
    finally:
        if cursor is not None:
            cursor.close()
        if owns_connection and connection is not None:
            connection.close()
