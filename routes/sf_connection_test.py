import logging
import traceback
from datetime import date, datetime
from decimal import Decimal

import jwt
import requests
import snowflake.connector
from fastapi import APIRouter, Query
from jwt.exceptions import ExpiredSignatureError, InvalidAudienceError, InvalidSignatureError

from src.auth.aws import AWSClass
from src.auth.vaultapi import VaultApi
from src.utils.response_handler import ResponseHandler
from src.config import config

router = APIRouter()
logger = logging.getLogger(__name__)

# Hardcoded on purpose: isolated OAuth smoke-test path for this endpoint only,
# separate from sfHelper.Snowflake (Vault/password) used everywhere else in the app.
SF_OAUTH_VAULT_PATH = 'application/RiskAndComplianceAPI/Snowflake/Test'
SF_RICO_WH = 'RICO_TEST_WH'
SF_OAUTH_ROLE = 'RICO_TEST_ROLE'
OKTA_TOKEN_URL = 'https://verisk.okta.com/oauth2/aus19cu1y0ahSbfWN0x8/v1/token'
OKTA_JWKS_URL = 'https://verisk.okta.com/oauth2/aus19cu1y0ahSbfWN0x8/v1/keys'
OKTA_AUDIENCE = 'https://verisk.us-east-1.privatelink.snowflakecomputing.com'
OKTA_ISSUER = 'https://verisk.okta.com/oauth2/aus19cu1y0ahSbfWN0x8'


def _to_json_safe(value):
    if isinstance(value, (datetime, date, Decimal)):
        return str(value)
    return value


def _get_oauth_snowflake_connection():
    """Build a Snowflake connection via Okta client-credentials OAuth (test-only path)."""
    response = VaultApi(AWSClass()).get_kv(SF_OAUTH_VAULT_PATH)
    if not response.ok:
        raise ValueError(
            f"Vault lookup for '{SF_OAUTH_VAULT_PATH}' failed with status "
            f"{response.status_code}: {response.text[:500]}"
        )
    try:
        body = response.json()
    except ValueError as e:
        raise ValueError(
            f"Vault response for '{SF_OAUTH_VAULT_PATH}' was not valid JSON "
            f"(status {response.status_code}): {response.text[:500]}"
        ) from e
    credentials = body.get('data', {}).get('data', {}).get('credentials', {})
    client_id = credentials.get('client_id')
    client_secret = credentials.get('client_secret')
    if not client_id or not client_secret:
        raise ValueError("OAuth client_id/client_secret not found in Vault response")

    token_resp = requests.post(
        OKTA_TOKEN_URL,
        headers={'Content-type': 'application/x-www-form-urlencoded;charset=UTF-8'},
        data={
            'grant_type': 'client_credentials',
            'client_id': client_id,
            'client_secret': client_secret,
            'scope': 'session:role-any',
        },
    )
    token_resp.raise_for_status()
    token = token_resp.json()

    try:
        jwks_client = jwt.PyJWKClient(OKTA_JWKS_URL)
        signing_key = jwks_client.get_signing_key_from_jwt(token['access_token'])
        claims = jwt.decode(
            token['access_token'],
            signing_key.key,
            algorithms=["RS256"],
            audience=OKTA_AUDIENCE,
            issuer=OKTA_ISSUER,
        )
    except (ExpiredSignatureError, InvalidAudienceError, InvalidSignatureError) as e:
        logger.error(f"JWT verification failed: {e}")
        raise

    return snowflake.connector.connect(
        user=claims['snowflake_username'],
        account=config.sf_account,
        authenticator="oauth",
        token=token['access_token'],
        database=config.sf_database,
        warehouse=SF_RICO_WH,
        role=SF_OAUTH_ROLE,
    )


@router.get('/sf_rico_connection_test')
async def sf_rico_connection_test(table_name: str = Query(default="RICO_QUESTIONNAIRE_SUBMISSION_STATUS")):
    """Quick smoke test for the Snowflake RICO schema connection (isolated OAuth path)."""
    connection = None
    cursor = None
    try:
        connection = _get_oauth_snowflake_connection()
        cursor = connection.cursor()

        cursor.execute(f"SELECT COUNT(*) FROM {config.sf_database}.RICO.{table_name}")
        row_count = cursor.fetchone()[0]

        cursor.execute(f"SELECT * FROM {config.sf_database}.RICO.{table_name} LIMIT 5")
        column_names = [column[0] for column in cursor.description]
        rows = [
            {col: _to_json_safe(val) for col, val in zip(column_names, row)}
            for row in cursor.fetchall()
        ]

        return ResponseHandler.create_valid_response_with_body({
            "table": table_name,
            "row_count": row_count,
            "sample_rows": rows
        })
    except Exception as e:
        logger.error(f"Error testing Snowflake RICO connection: {e}")
        traceback.print_exc()
        return ResponseHandler.create_internal_server_error_response(str(e))
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None:
            connection.close()
