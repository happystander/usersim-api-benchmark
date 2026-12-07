import json
import re
from typing import Any

CHOICES = ("A", "B", "C", "D")

def require(ok: Any, message: str) -> None:
    if not ok:
        raise ValueError(message)

def no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate JSON key")
        result[key] = value
    return result

def parse_json(text: str) -> Any:
    return json.loads(text, object_pairs_hook=no_duplicate_keys)

def parse_selection(completion: Any) -> str | None:
    """Parse a final structured answer, never an isolated reasoning letter."""
    if isinstance(completion, list):
        if not completion or not isinstance(completion[-1], dict):
            return None
        completion = completion[-1].get("content")
    if not isinstance(completion, str):
        return None
    text = completion.strip()
    # Qwen chat templates can prefill <think>, so a completion may only contain
    # its closing tag.  Only the text after the final closing tag is an answer.
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1].strip()
    elif "<think>" in text:
        return None
    if re.search(r"</?answer\b", text, flags=re.I):
        matches = list(re.finditer(r"<answer>\s*(.*?)\s*</answer>", text, re.S | re.I))
        if not matches or text[matches[-1].end():].strip():
            return None
        final = matches[-1].group(1).strip()
    else:
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S | re.I)
        final = fenced.group(1).strip() if fenced else text
        # Allow a terminal JSON object following prose, but not arbitrary
        # letter extraction or a JSON example followed by more reasoning.
        candidates = [final[i:] for i, c in enumerate(final) if c == "{"]
        final = next((c for c in reversed(candidates) if _json_choice(c)), "")
    return _json_choice(final)

def _json_choice(text: str) -> str | None:
    try:
        value = parse_json(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(value, dict) or not isinstance(value.get("selection"), str):
        return None
    choice = value["selection"].strip()
    return choice if choice in CHOICES else None
