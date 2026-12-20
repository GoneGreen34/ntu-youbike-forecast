"""ntu_youbike.db 完整性（唯讀開啟）。"""

import sqlite3

import pytest


def test_connection_is_read_only(ro_db):
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        ro_db.execute("CREATE TABLE _should_fail (x INTEGER)")


def test_trip_tables_exist(ro_db):
    names = {row[0] for row in ro_db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"station_status", "trip_flow", "weather_hourly"} <= names


def test_trip_flow_not_empty(ro_db):
    assert ro_db.execute("SELECT EXISTS (SELECT 1 FROM trip_flow)").fetchone()[0] == 1


def test_every_trip_flow_date_has_weather(ro_db):
    missing_dates = ro_db.execute(
        """
        SELECT obs_date FROM (SELECT DISTINCT obs_date FROM trip_flow)
        WHERE obs_date NOT IN (SELECT obs_date FROM weather_hourly)
        """
    ).fetchall()
    assert missing_dates == []


def test_every_trip_flow_hour_has_weather(ro_db):
    missing = ro_db.execute(
        """
        SELECT COUNT(*) FROM (SELECT DISTINCT obs_date, hour FROM trip_flow) AS t
        WHERE NOT EXISTS (SELECT 1 FROM weather_hourly AS w WHERE w.obs_date = t.obs_date AND w.hour = t.hour)
        """
    ).fetchone()[0]
    assert missing == 0


def test_trip_flow_has_no_negative_counts(ro_db):
    negative = ro_db.execute(
        "SELECT COUNT(*) FROM trip_flow WHERE rent_count < 0 OR return_count < 0"
    ).fetchone()[0]
    assert negative == 0


def test_trip_flow_hours_in_range(ro_db):
    assert ro_db.execute("SELECT COUNT(*) FROM trip_flow WHERE hour NOT BETWEEN 0 AND 23").fetchone()[0] == 0


def test_weather_is_rainy_matches_threshold(ro_db):
    mismatched = ro_db.execute(
        """
        SELECT COUNT(*) FROM weather_hourly
        WHERE precipitation_mm IS NOT NULL AND is_rainy != (precipitation_mm > 0.1)
        """
    ).fetchone()[0]
    assert mismatched == 0
