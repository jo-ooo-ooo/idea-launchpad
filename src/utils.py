import json
import re
from typing import Any


def parse_json(text: str) -> Any:
    """Strip markdown code fences then parse JSON."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text.strip())
