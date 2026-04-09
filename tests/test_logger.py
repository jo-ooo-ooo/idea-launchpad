import json
import pytest
from pathlib import Path
from src.logger import RunLogger


@pytest.fixture
def tmp_log_dir(tmp_path):
    return tmp_path / "logs"


def test_log_agent_run(tmp_log_dir):
    logger = RunLogger(log_dir=str(tmp_log_dir), session_id="test-session")
    logger.log_agent_run(
        agent_name="competitor",
        model="claude-sonnet-4-20250514",
        input_tokens=500,
        output_tokens=1200,
        wall_clock_seconds=12.5,
        search_count=3,
    )
    log_path = tmp_log_dir / "test-session.jsonl"
    assert log_path.exists()
    entries = [json.loads(line) for line in log_path.read_text().strip().split("\n")]
    assert len(entries) == 1
    assert entries[0]["agent_name"] == "competitor"
    assert entries[0]["input_tokens"] == 500
    assert entries[0]["search_count"] == 3


def test_log_multiple_entries(tmp_log_dir):
    logger = RunLogger(log_dir=str(tmp_log_dir), session_id="test-session")
    logger.log_agent_run("competitor", "claude-sonnet-4-20250514", 500, 1200, 12.5, 3)
    logger.log_agent_run("market", "claude-sonnet-4-20250514", 800, 2000, 18.0, 5)

    log_path = tmp_log_dir / "test-session.jsonl"
    entries = [json.loads(line) for line in log_path.read_text().strip().split("\n")]
    assert len(entries) == 2


def test_get_session_totals(tmp_log_dir):
    logger = RunLogger(log_dir=str(tmp_log_dir), session_id="test-session")
    logger.log_agent_run("competitor", "claude-sonnet-4-20250514", 500, 1200, 12.5, 3)
    logger.log_agent_run("market", "claude-sonnet-4-20250514", 800, 2000, 18.0, 5)

    totals = logger.get_session_totals()
    assert totals["total_input_tokens"] == 1300
    assert totals["total_output_tokens"] == 3200
    assert totals["total_search_count"] == 8


def test_log_error_writes_to_jsonl(tmp_log_dir):
    logger = RunLogger(log_dir=str(tmp_log_dir), session_id="test-session")
    logger.log_error(
        agent_name="research_plan",
        error_message="JSONDecodeError: Expecting value",
        raw_response="```json\n{incomplete...",
    )
    log_path = tmp_log_dir / "test-session.jsonl"
    assert log_path.exists()
    entries = [json.loads(line) for line in log_path.read_text().strip().split("\n")]
    assert len(entries) == 1
    assert entries[0]["type"] == "error"
    assert entries[0]["agent_name"] == "research_plan"
    assert entries[0]["error_message"] == "JSONDecodeError: Expecting value"
    assert "```json" in entries[0]["raw_response"]


def test_log_agent_run_has_success_type(tmp_log_dir):
    logger = RunLogger(log_dir=str(tmp_log_dir), session_id="test-session")
    logger.log_agent_run("competitor", "claude-sonnet-4-20250514", 500, 1200, 12.5, 3)
    log_path = tmp_log_dir / "test-session.jsonl"
    entries = [json.loads(line) for line in log_path.read_text().strip().split("\n")]
    assert entries[0]["type"] == "success"


def test_get_session_totals_ignores_error_entries(tmp_log_dir):
    logger = RunLogger(log_dir=str(tmp_log_dir), session_id="test-session")
    logger.log_agent_run("competitor", "claude-sonnet-4-20250514", 500, 1200, 12.5, 3)
    logger.log_error("market", "parse failed", "raw text here")
    totals = logger.get_session_totals()
    # Only the success entry should count toward token totals
    assert totals["total_input_tokens"] == 500
    assert totals["total_output_tokens"] == 1200


def test_get_session_totals_entries_contains_all_types(tmp_log_dir):
    logger = RunLogger(log_dir=str(tmp_log_dir), session_id="test-session")
    logger.log_agent_run("competitor", "claude-sonnet-4-20250514", 500, 1200, 12.5, 3)
    logger.log_error("market", "parse failed", "raw text")
    totals = logger.get_session_totals()
    assert len(totals["entries"]) == 2
    types = {e["type"] for e in totals["entries"]}
    assert types == {"success", "error"}
