"""Deliberately narrow parser: never infer a rating from arbitrary reasoning text."""
import json
import re


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def extract_output(response, provider):
    """Return final answer text and completion status, never reasoning_content."""
    if provider == "chat_completions":
        choices = response.get("choices", [])
        if len(choices) != 1:
            return "", "missing_or_multiple_choices"
        choice = choices[0]
        reason = choice.get("finish_reason")
        if reason != "stop":
            return "", f"finish_reason:{reason}"
        message = choice.get("message", {})
        if message.get("refusal"):
            return "", "refusal"
        value = message.get("content", "")
        if isinstance(value, list):
            value = "".join(x.get("text", "") for x in value if x.get("type") in ("text", "output_text"))
        return value if isinstance(value, str) else "", "completed"
    if provider == "responses":
        status = response.get("status")
        if status != "completed":
            return "", f"status:{status}"
        texts = []
        for item in response.get("output", []):
            if item.get("type") == "message" and item.get("role", "assistant") == "assistant":
                for part in item.get("content", []):
                    if part.get("type") == "refusal":
                        return "", "refusal"
                    if part.get("type") == "output_text":
                        texts.append(part.get("text", ""))
        return "\n".join(texts), "completed"
    raise ValueError(f"Unsupported provider: {provider}")


def parse_answer(text, n_options):
    if not isinstance(text, str):
        return None, "non_text_answer"
    # Fully delimited thinking is accepted; unfinished thinking is invalid.
    text = text.strip()
    if text.startswith("<think>"):
        closing = text.find("</think>")
        if closing < 0:
            return None, "unfinished_thinking"
        text = text[closing + len("</think>"):].strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        result = json.loads(text, object_pairs_hook=unique_keys)
    except (ValueError, TypeError):
        return None, "expected_json_option"
    if not isinstance(result, dict) or set(result) != {"option"}:
        return None, "expected_single_option_key"
    letter = result["option"]
    if not isinstance(letter, str) or not re.fullmatch(r"[A-Z]", letter):
        return None, "expected_uppercase_option_letter"
    index = ord(letter) - 65
    if not 0 <= index < n_options:
        return None, "option_out_of_range"
    return index, None
