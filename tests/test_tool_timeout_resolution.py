import asyncio
from unittest import mock

import pymysql
import pytest
from pydantic import ValidationError

from ragtime.core.tool_timeouts import http_tool_call, resolve_effective_command_timeout, resolve_effective_tool_timeout
from ragtime.tools._db_shared import create_query_input_schema
from ragtime.tools.influxdb import create_influxdb_query_input
from ragtime.tools.influxdb import resolve_effective_timeout as resolve_influxdb_timeout
from ragtime.tools.mssql import resolve_effective_timeout as resolve_mssql_timeout
from ragtime.tools.mysql import create_mysql_tool
from ragtime.tools.mysql import resolve_effective_timeout as resolve_mysql_timeout

TOOL_TIMEOUT_RESOLVERS = [
    resolve_effective_tool_timeout,
    resolve_mysql_timeout,
    resolve_mssql_timeout,
    resolve_influxdb_timeout,
]


@pytest.mark.parametrize("resolve_timeout", TOOL_TIMEOUT_RESOLVERS, ids=lambda resolver: resolver.__module__)
@pytest.mark.parametrize(
    ("requested_timeout", "configured_timeout", "expected_timeout"),
    [
        (None, 60, 60),
        (0, 60, 0),
        (5, 60, 5),
        (120, 60, 60),
        (None, 0, 0),
        (0, 0, 0),
        (120, 0, 120),
    ],
)
def test_tool_timeout_resolution_matrices(resolve_timeout, requested_timeout, configured_timeout, expected_timeout) -> None:
    assert resolve_timeout(requested_timeout, configured_timeout) == expected_timeout


@pytest.mark.parametrize(
    ("requested_timeout", "configured_timeout", "expected_timeout"),
    [
        (None, 0, 0),
        (None, 60, 60),
        (0, 0, 0),
        (0, 60, 0),
        (120, 0, 120),
        (120, 60, 60),
    ],
)
def test_command_timeout_resolution_matrices(requested_timeout, configured_timeout, expected_timeout) -> None:
    assert resolve_effective_command_timeout(requested_timeout, configured_timeout) == expected_timeout


def test_unlimited_database_schemas_accept_long_explicit_deadlines() -> None:
    token = http_tool_call.set(True)
    try:
        for schema in (create_query_input_schema("MySQL", "`id`", "LIMIT", 0, 0), create_influxdb_query_input(0, 0)):
            validated = schema.model_validate({"query": "select 1", "timeout": 600})
            assert validated.model_dump()["timeout"] == 600
    finally:
        http_tool_call.reset(token)


def test_stdio_retains_database_explicit_timeout_validation() -> None:
    for schema in (create_query_input_schema("MySQL", "`id`", "LIMIT", 0, 0), create_influxdb_query_input(0, 0)):
        with pytest.raises(ValidationError):
            schema.model_validate({"query": "select 1", "timeout": 600})


def test_unlimited_http_mysql_uses_valid_driver_timeouts() -> None:
    tool = create_mysql_tool("example", "localhost", 3306, "user", "password", "example", timeout=0, timeout_max_seconds=0)
    connect = pymysql.connect
    deadlines = []

    def connect_without_network(**kwargs):
        conn = connect(**kwargs, defer_connect=True)
        deadlines.append((conn.connect_timeout, kwargs["read_timeout"], kwargs["write_timeout"]))
        raise RuntimeError("test stops before connection")

    token = http_tool_call.set(True)
    try:
        with mock.patch.object(pymysql, "connect", connect_without_network):
            asyncio.run(tool.ainvoke({"query": "SELECT 1 LIMIT 1", "timeout": 0}))
    finally:
        http_tool_call.reset(token)
    assert deadlines == [(30, None, None)]
