import logging
import traceback
from datetime import date, datetime
from decimal import Decimal

from fastapi import APIRouter, Query

from src.db.sfHelper import Snowflake
from src.utils.response_handler import ResponseHandler
from src.config import config

router = APIRouter()
logger = logging.getLogger(__name__)


def _to_json_safe(value):
    if isinstance(value, (datetime, date, Decimal)):
        return str(value)
    return value

# Endpoint for testing Snowflake RICO schema connection
@router.get('/sf_rico_connection_test')
async def sf_rico_connection_test(table_name: str = Query(default="RICO_QUESTIONNAIRE_SUBMISSION_STATUS")):
    """Quick smoke test for the Snowflake RICO schema connection."""
    connection = None
    cursor = None
    try:
        connection = Snowflake().conn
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
