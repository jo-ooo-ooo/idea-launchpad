import json
import pytest
from pathlib import Path
from src.checkpoint import CheckpointManager, SessionState


@pytest.fixture
def tmp_session_dir(tmp_path):
    return tmp_path / "sessions"


def test_create_session(tmp_session_dir):
    mgr = CheckpointManager(session_dir=str(tmp_session_dir))
    session_id = mgr.create_session("Test idea about K-comics")
    assert session_id is not None
    assert (tmp_session_dir / session_id / "state.json").exists()


def test_save_and_load_checkpoint(tmp_session_dir):
    mgr = CheckpointManager(session_dir=str(tmp_session_dir))
    session_id = mgr.create_session("Test idea")

    mgr.save_checkpoint(session_id, "clarification", {
        "original_idea": "Test idea",
        "clarified_idea": "A tool for testing ideas",
    })

    state = mgr.load_session(session_id)
    assert state.current_step == "clarification"
    assert state.data["clarification"]["clarified_idea"] == "A tool for testing ideas"


def test_save_multiple_checkpoints(tmp_session_dir):
    mgr = CheckpointManager(session_dir=str(tmp_session_dir))
    session_id = mgr.create_session("Test idea")

    mgr.save_checkpoint(session_id, "clarification", {"clarified_idea": "Refined"})
    mgr.save_checkpoint(session_id, "research_plan", {"competitors": ["A", "B"]})

    state = mgr.load_session(session_id)
    assert state.current_step == "research_plan"
    assert "clarification" in state.data
    assert "research_plan" in state.data


def test_load_nonexistent_session(tmp_session_dir):
    mgr = CheckpointManager(session_dir=str(tmp_session_dir))
    state = mgr.load_session("nonexistent-id")
    assert state is None


def test_list_sessions(tmp_session_dir):
    mgr = CheckpointManager(session_dir=str(tmp_session_dir))
    mgr.create_session("Idea 1")
    mgr.create_session("Idea 2")
    sessions = mgr.list_sessions()
    assert len(sessions) == 2
