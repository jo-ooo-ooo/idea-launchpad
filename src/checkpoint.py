import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class SessionState:
    session_id: str
    original_idea: str
    current_step: str
    data: dict = field(default_factory=dict)
    created_at: str = ""


class CheckpointManager:
    STEPS_ORDER = [
        "created",
        "clarification",
        "competitor_research",
        "gap_evidence",
        "gap_synthesis",
        "build_complexity",
    ]

    def __init__(self, session_dir: str = "sessions"):
        self.session_dir = Path(session_dir)

    def create_session(self, original_idea: str) -> str:
        session_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
        session_path = self.session_dir / session_id
        session_path.mkdir(parents=True, exist_ok=True)

        state = SessionState(
            session_id=session_id,
            original_idea=original_idea,
            current_step="created",
            data={},
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self._save_state(session_id, state)
        return session_id

    def save_checkpoint(self, session_id: str, step: str, data: dict) -> None:
        state = self.load_session(session_id)
        if state is None:
            raise ValueError(f"Session {session_id} not found")
        state.current_step = step
        state.data[step] = data
        self._save_state(session_id, state)

    def load_session(self, session_id: str) -> SessionState | None:
        state_path = self.session_dir / session_id / "state.json"
        if not state_path.exists():
            return None
        raw = json.loads(state_path.read_text())
        return SessionState(**raw)

    def list_sessions(self) -> list[dict]:
        if not self.session_dir.exists():
            return []
        sessions = []
        for d in sorted(self.session_dir.iterdir()):
            state = self.load_session(d.name)
            if state:
                sessions.append({
                    "session_id": state.session_id,
                    "original_idea": state.original_idea,
                    "current_step": state.current_step,
                    "created_at": state.created_at,
                })
        return sessions

    def _save_state(self, session_id: str, state: SessionState) -> None:
        state_path = self.session_dir / session_id / "state.json"
        state_path.write_text(json.dumps({
            "session_id": state.session_id,
            "original_idea": state.original_idea,
            "current_step": state.current_step,
            "data": state.data,
            "created_at": state.created_at,
        }, indent=2))
