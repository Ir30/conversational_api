from unittest.mock import MagicMock, patch

import pytest
import snowflake.connector

from src.db import rico_sf_helper


STATUS_UPDATES = [
    (rico_sf_helper.rico_sf_ext_start, "AI_EXT_START"),
    (rico_sf_helper.rico_sf_gen_start, "AI_GEN_START"),
    (rico_sf_helper.rico_sf_ext_complete, "AI_EXT_COMPLETE"),
    (rico_sf_helper.rico_sf_ext_failed, "AI_EXT_FAILED"),
    (rico_sf_helper.rico_sf_gen_complete, "AI_GEN_COMPLETE"),
    (rico_sf_helper.rico_sf_gen_failed, "AI_GEN_FAILED"),
]


def make_connection(rowcount=1):
    connection = MagicMock()
    connection.cursor.return_value.rowcount = rowcount
    return connection, connection.cursor.return_value


@pytest.mark.parametrize("update, status_code", STATUS_UPDATES)
def test_status_updates_commit_and_close_owned_connection(update, status_code):
    connection, cursor = make_connection()

    with patch.object(rico_sf_helper, "RicoSnowflake") as snowflake:
        snowflake.return_value.conn = connection

        assert update("submission-1") == 1

    assert cursor.execute.call_args.args[1] == (status_code, "submission-1")
    connection.commit.assert_called_once()
    cursor.close.assert_called_once()
    connection.close.assert_called_once()


@pytest.mark.parametrize("update, _status_code", STATUS_UPDATES)
@pytest.mark.parametrize(
    "error_type",
    [RuntimeError, snowflake.connector.Error],
    ids=["unexpected", "snowflake"],
)
def test_status_updates_handle_database_errors(update, _status_code, error_type):
    connection, cursor = make_connection()
    cursor.execute.side_effect = error_type("database failure")

    assert update("submission-1", connection=connection) is None

    connection.commit.assert_not_called()
    cursor.close.assert_called_once()
    connection.close.assert_not_called()


def test_get_status_ids_returns_current_and_target_statuses():
    connection, cursor = make_connection()
    cursor.fetchone.side_effect = [(10,), (20,)]

    assert rico_sf_helper.rico_sf_get_status_ids(
        "submission-1", "AI_EXT_START", connection=connection
    ) == (10, 20)

    assert cursor.execute.call_count == 2
    cursor.close.assert_called_once()
    connection.close.assert_not_called()


@pytest.mark.parametrize(
    "rows, error",
    [
        ([(10,), None], "status code not found"),
        ([None], "submission not found"),
    ],
)
def test_get_status_ids_raises_when_records_are_missing(rows, error):
    connection, cursor = make_connection()
    cursor.fetchone.side_effect = rows

    with pytest.raises(ValueError, match=error):
        rico_sf_helper.rico_sf_get_status_ids(
            "submission-1", "AI_EXT_START", connection=connection
        )

    cursor.close.assert_called_once()


@pytest.mark.parametrize(
    "submitted_by, expected",
    [
        (None, None),
        ("", None),
        ("person@verisk.com", "person@verisk.com"),
        ("person", "person@verisk.com"),
    ],
)
def test_fetch_email_normalizes_submitter_email(submitted_by, expected):
    connection, cursor = make_connection()
    cursor.fetchone.return_value = (submitted_by,) if submitted_by is not None else None

    assert rico_sf_helper.rico_sf_fetch_email(
        "submission-1", connection=connection
    ) == expected

    cursor.close.assert_called_once()


@pytest.mark.parametrize("error_type", [RuntimeError, snowflake.connector.Error])
def test_fetch_email_handles_database_errors(error_type):
    connection, cursor = make_connection()
    cursor.execute.side_effect = error_type("database failure")

    assert rico_sf_helper.rico_sf_fetch_email(
        "submission-1", connection=connection
    ) is None

    cursor.close.assert_called_once()


@pytest.mark.parametrize(
    "operation, args",
    [
        (
            rico_sf_helper.rico_sf_update_history,
            ("submission-1", 10, 20),
        ),
        (
            rico_sf_helper.rico_sf_insert_output_artifact,
            ("submission-1", "output.json", "s3://bucket/output.json"),
        ),
    ],
)
def test_history_and_artifact_operations_commit(operation, args):
    connection, cursor = make_connection()

    assert operation(*args, connection=connection) == 1

    cursor.execute.assert_called_once()
    connection.commit.assert_called_once()
    cursor.close.assert_called_once()


@pytest.mark.parametrize(
    "operation, args",
    [
        (
            rico_sf_helper.rico_sf_update_history,
            ("submission-1", 10, 20),
        ),
        (
            rico_sf_helper.rico_sf_insert_output_artifact,
            ("submission-1", "output.json", "s3://bucket/output.json"),
        ),
    ],
)
@pytest.mark.parametrize("error_type", [RuntimeError, snowflake.connector.Error])
def test_history_and_artifact_operations_handle_database_errors(
    operation, args, error_type
):
    connection, cursor = make_connection()
    cursor.execute.side_effect = error_type("database failure")

    assert operation(*args, connection=connection) is None

    connection.commit.assert_not_called()
    cursor.close.assert_called_once()


def test_local_snowflake_connection_uses_configured_credentials():
    connection = MagicMock()
    with patch.dict("os.environ", {"ENVIRONMENT": "local"}), \
         patch.object(rico_sf_helper.config, "sf_user", "local-user"), \
         patch.object(rico_sf_helper.config, "sf_password", "local-password"), \
         patch.object(rico_sf_helper.config, "sf_account", "account"), \
         patch.object(rico_sf_helper.config, "sf_role", "role"), \
         patch.object(rico_sf_helper.config, "sf_wh", "warehouse"), \
         patch.object(rico_sf_helper.config, "sf_database", "database"), \
         patch("src.db.rico_sf_helper.snowflake.connector.connect", return_value=connection) as connect:
        result = rico_sf_helper.RicoSnowflake()

    assert result.conn is connection
    connect.assert_called_once_with(
        account="account",
        user="local-user",
        password="local-password",
        role="role",
        warehouse="warehouse",
        database="database",
        schema="RICO",
    )


def test_local_snowflake_connection_requires_credentials():
    with patch.dict("os.environ", {"ENVIRONMENT": "local"}), \
         patch.object(rico_sf_helper.config, "sf_user", None), \
         patch.object(rico_sf_helper.config, "sf_password", None), \
         patch("src.db.rico_sf_helper.snowflake.connector.connect") as connect:
        with pytest.raises(ValueError, match="local credentials"):
            rico_sf_helper.RicoSnowflake()

    connect.assert_not_called()