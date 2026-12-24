"""Questions about tables: the SQL that an AI wrote runs here, so it must be harmless."""

import sqlite3
import time

import pytest
from conftest import SAMPLES

from rag.table_qa import TableDB, UnsafeQuery, result_to_sources, run_sql, tidy_number


@pytest.fixture(scope="module")
def db():
    return TableDB("data", only=SAMPLES)


def test_every_csv_file_and_excel_sheet_is_a_table(db):
    assert set(db.columns) == {"planets", "probe_catalog", "space_data_moons", "space_data_agencies"}


def test_numbers_are_numbers(db):
    assert run_sql(db, "SELECT max(moons) FROM planets")[1][0][0] > 9          # as text, "9" is more than "95"
    assert run_sql(db, "SELECT avg(mass_kg) FROM probe_catalog WHERE target = 'Io'")[1][0][0] == pytest.approx(1320.833, abs=0.001)


@pytest.mark.parametrize("sql", [
    "DROP TABLE planets",
    "DELETE FROM planets",
    "UPDATE planets SET moons = 0",
    "INSERT INTO planets VALUES (1, 2, 3, 4, 5)",
    "CREATE TABLE x (a)",
    "ATTACH DATABASE 'stolen.db' AS s",
    "PRAGMA table_info(planets)",
    "VACUUM INTO 'copy.db'",
    "SELECT 1; DROP TABLE planets",
    "WITH x AS (SELECT 1) DELETE FROM planets",
    "SELECT load_extension('evil.dll')",
    "SELECT writefile('x.txt', 'hello')",
    "SELECT readfile('.env')",
    "",
])
def test_attack_is_refused(db, sql):
    before = run_sql(db, "SELECT count(*), sum(moons) FROM planets")
    with pytest.raises((UnsafeQuery, sqlite3.Error)):
        run_sql(db, sql)
    assert run_sql(db, "SELECT count(*), sum(moons) FROM planets") == before


def test_a_query_that_never_ends_is_stopped(db, monkeypatch):
    monkeypatch.setattr("rag.table_qa.TIME_LIMIT", 0.2)
    start = time.monotonic()
    with pytest.raises(UnsafeQuery, match="longer than"):
        run_sql(db, "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT count(*) FROM n")
    assert time.monotonic() - start < 2


def test_a_semicolon_inside_a_text_is_allowed(db):
    assert run_sql(db, "SELECT 'a;b' FROM planets LIMIT 1;")[1] == [("a;b",)]


@pytest.mark.parametrize("value, shown", [
    (1320.8333333333333, 1320.83), (0.0033333333333333335, 0.00333333), (4.2307966, 4.2307966),
    (0.090706293, 0.090706293), (95, 95), ("text", "text"), (None, None), (2 / 3, 0.666667)])
def test_only_calculated_numbers_are_rounded(value, shown):
    assert tidy_number(value) == shown


def test_the_result_names_its_file(db):
    sql = "SELECT avg(mass_kg) FROM probe_catalog"
    source = result_to_sources(db, sql, *run_sql(db, sql))[0]
    assert "probe_catalog.csv" in source.metadata["source"]
