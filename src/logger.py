import json
from datetime import datetime, timezone
from pathlib import Path


class RunLogger:
    def __init__(self, log_dir: str = "logs", session_id: str = "default"):
        self.log_dir = Path(log_dir)
        self.session_id = session_id
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def log_agent_run(
        self,
        agent_name: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        wall_clock_seconds: float,
        search_count: int,
    ) -> None:
        entry = {
            "type": "success",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agent_name": agent_name,
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "wall_clock_seconds": wall_clock_seconds,
            "search_count": search_count,
        }
        log_path = self.log_dir / f"{self.session_id}.jsonl"
        with open(log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def log_error(
        self,
        agent_name: str,
        error_message: str,
        raw_response: str,
    ) -> None:
        entry = {
            "type": "error",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agent_name": agent_name,
            "error_message": error_message,
            "raw_response": raw_response,
        }
        log_path = self.log_dir / f"{self.session_id}.jsonl"
        with open(log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def get_session_totals(self) -> dict:
        log_path = self.log_dir / f"{self.session_id}.jsonl"
        if not log_path.exists():
            return {"total_input_tokens": 0, "total_output_tokens": 0, "total_search_count": 0}
        content = log_path.read_text().strip()
        if not content:
            return {"total_input_tokens": 0, "total_output_tokens": 0, "total_search_count": 0}
        all_entries = [json.loads(line) for line in content.split("\n")]
        entries = [e for e in all_entries if e.get("type", "success") == "success"]
        return {
            "total_input_tokens": sum(e["input_tokens"] for e in entries),
            "total_output_tokens": sum(e["output_tokens"] for e in entries),
            "total_search_count": sum(e["search_count"] for e in entries),
            "total_wall_clock_seconds": sum(e["wall_clock_seconds"] for e in entries),
            "entries": all_entries,  # mixed: success entries have token fields, error entries have error_message/raw_response
        }
