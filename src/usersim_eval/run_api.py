"""Resumable label-blind HTTP client. No third-party SDK, no automatic truncation."""
from __future__ import annotations

import concurrent.futures as futures
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
import uuid

from .io import append_jsonl, canonical_json, file_sha256, iter_jsonl, object_sha256, write_json
from .parsing import extract_output, parse_answer
from .prompting import PROMPT_VERSION, context_sha256, messages_for, prompt_sha256, validate_input

ALLOWED_GENERATION = {
    "chat_completions": {"temperature", "top_p", "max_completion_tokens", "max_tokens",
                         "reasoning_effort", "seed", "response_format", "verbosity"},
    "responses": {"temperature", "top_p", "max_output_tokens", "reasoning", "text"},
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    allowed = {"provider", "base_url", "model", "api_key_env", "generation", "timeout_seconds",
               "concurrency", "requests_per_second", "retries"}
    if not isinstance(config, dict) or set(config) - allowed:
        raise ValueError("Unknown config keys; credentials must only be in an environment variable")
    provider = config.get("provider")
    if provider not in ALLOWED_GENERATION:
        raise ValueError("provider must be chat_completions or responses")
    if not isinstance(config.get("model"), str) or not config["model"] or "REPLACE" in config["model"]:
        raise ValueError("Set model to your provider's actual available model ID")
    url = urlsplit(config.get("base_url", ""))
    if not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("base_url must have a hostname and no credentials/query/fragment")
    if url.scheme != "https" and not (url.scheme == "http" and url.hostname in {"127.0.0.1", "localhost", "::1"}):
        raise ValueError("HTTPS is required except for a loopback mock server")
    env_name = config.get("api_key_env", "API_KEY")
    if not isinstance(env_name, str) or not env_name.isidentifier():
        raise ValueError("api_key_env must be an environment variable NAME, not a credential")
    generation = config.get("generation", {})
    if not isinstance(generation, dict) or set(generation) - ALLOWED_GENERATION[provider]:
        raise ValueError("Unsupported generation field; tools, browsing and conversation state are disabled")
    if "max_tokens" in generation and "max_completion_tokens" in generation:
        raise ValueError("Choose one Chat Completions output budget field")
    budgets = [generation.get(name) for name in ("max_tokens", "max_completion_tokens", "max_output_tokens") if name in generation]
    if len(budgets) != 1 or type(budgets[0]) is not int or budgets[0] < 1:
        raise ValueError("Set exactly one explicit positive output token budget")
    for name, default in (("concurrency", 4), ("retries", 3)):
        value = config.get(name, default)
        if type(value) is not int or value < (1 if name == "concurrency" else 0):
            raise ValueError(f"Invalid {name}")
    if not 0 <= config.get("requests_per_second", 2) <= 10000 or not 0 < config.get("timeout_seconds", 180) <= 3600:
        raise ValueError("Invalid request rate/timeout")
    return config


def request_body(row, config):
    messages = messages_for(row)
    body = {"model": config["model"], **config.get("generation", {})}
    if config["provider"] == "chat_completions":
        body.update(messages=messages, n=1, stream=False)
    else:
        body.update(instructions=messages[0]["content"], input=[messages[1]],
                    stream=False, store=False, truncation="disabled")
    return body


def envelope_error(value, provider):
    """A broken service envelope is not a malformed answer produced by a model."""
    if provider == "chat_completions":
        choices = value.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            return "malformed_choices_envelope"
        choice = choices[0]
        if not isinstance(choice.get("message"), dict) or not isinstance(choice.get("finish_reason"), str):
            return "missing_message_or_completion_status"
    else:
        if value.get("status") not in {"completed", "incomplete"} or not isinstance(value.get("output"), list):
            return "missing_or_unfinished_response_envelope"
        if not all(isinstance(item, dict) for item in value["output"]):
            return "malformed_output_envelope"
    return None


def validate_inputs(path):
    seen, domains, tasks, n = set(), {}, {}, 0
    for row in iter_jsonl(path):
        validate_input(row)
        key = row["row_uid"]
        if key in seen:
            raise ValueError(f"Duplicate input UID: {key}")
        seen.add(key)
        if row.get("context_sha256") is not None and row["context_sha256"] != context_sha256(row):
            raise ValueError(f"Visible context changed: {key}")
        domains[row["domain"]] = domains.get(row["domain"], 0) + 1
        task = row["domain"] + "/" + row["task"]
        tasks[task] = tasks.get(task, 0) + 1
        n += 1
    if not n:
        raise ValueError("Empty benchmark input file")
    return {"n": n, "domains": domains, "tasks": tasks, "inputs_sha256": file_sha256(path)}, seen


class RateLimiter:
    def __init__(self, rate):
        self.interval = 1 / rate if rate else 0
        self.next_time = 0.0
        self.lock = threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            delay = max(0.0, self.next_time - now)
            self.next_time = max(now, self.next_time) + self.interval
        if delay:
            time.sleep(delay)


class NoRedirect(HTTPRedirectHandler):
    """Never forward an authenticated API request to a redirect destination."""
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        return None


@contextmanager
def run_lock(output_dir):
    # flock releases on termination; no stale PID lease has to be deleted after Ctrl-C.
    import fcntl
    with (output_dir / ".run.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another runner is writing to this output directory") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _invoke(row, config, key, limiter, run_fingerprint):
    body = request_body(row, config)
    data = canonical_json(body).encode("utf-8")
    started = time.monotonic()
    record = {"row_uid": row["row_uid"], "domain": row["domain"], "task": row["task"],
              "model": config["model"], "n_options": len(row["options"]),
              "prompt_sha256": prompt_sha256(row), "input_sha256": row.get("input_sha256", object_sha256(row)),
              "input_record_sha256": object_sha256(row),
              "request_sha256": hashlib.sha256(data).hexdigest(), "run_fingerprint": run_fingerprint,
              "at_utc": utc_now()}
    endpoint = config["base_url"].rstrip("/") + ("/chat/completions" if config["provider"] == "chat_completions" else "/responses")
    request_id = uuid.uuid4().hex
    record.update(client_request_id=request_id, attempt_history=[])
    handlers = [NoRedirect()]
    if urlsplit(endpoint).hostname in {"127.0.0.1", "localhost", "::1"}:
        handlers.append(ProxyHandler({}))
    opener = build_opener(*handlers)
    max_attempts = config.get("retries", 3) + 1
    for attempt in range(1, max_attempts + 1):
        limiter.wait()
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key,
                   "X-Client-Request-Id": request_id, "User-Agent": "usersim-api-benchmark/1.0"}
        request = Request(endpoint, data=data, headers=headers, method="POST")
        try:
            with opener.open(request, timeout=config.get("timeout_seconds", 180)) as response:
                raw = response.read()
                status = response.status
            try:
                value = json.loads(raw)
                if not isinstance(value, dict):
                    raise ValueError("API response is not an object")
            except (ValueError, UnicodeError):
                record.update(outcome="transport_error", response=None, response_sha256=hashlib.sha256(raw).hexdigest(),
                              error_type="non_json_service_envelope", http_status=status, fatal=False)
                record["attempt_history"].append({"attempt": attempt, "http_status": status, "outcome": "malformed_service_envelope"})
                if attempt == max_attempts:
                    break
                time.sleep(min(30, 2 ** (attempt - 1)))
                continue
            else:
                if value.get("error") is not None or value.get("status") == "failed":
                    error = value.get("error")
                    code = error.get("code", error.get("type")) if isinstance(error, dict) else None
                    fatal_codes = {"invalid_api_key", "invalid_request_error", "model_not_found",
                                   "insufficient_quota", "context_length_exceeded"}
                    is_fatal = isinstance(code, str) and code in fatal_codes
                    record.update(outcome="transport_error", error_type="provider_error_envelope",
                                  fatal=is_fatal, http_status=status,
                                  service_response_sha256=hashlib.sha256(raw).hexdigest())
                    record["attempt_history"].append({"attempt": attempt, "http_status": status,
                                                      "outcome": "provider_error"})
                    if is_fatal or attempt == max_attempts:
                        break
                    time.sleep(min(30, 2 ** (attempt - 1)))
                    continue
                malformed = envelope_error(value, config["provider"])
                if malformed:
                    record.update(outcome="transport_error", error_type=malformed, fatal=False,
                                  http_status=status, service_response_sha256=hashlib.sha256(raw).hexdigest())
                    record["attempt_history"].append({"attempt": attempt, "http_status": status, "outcome": "malformed_service_envelope"})
                    if attempt == max_attempts:
                        break
                    time.sleep(min(30, 2 ** (attempt - 1)))
                    continue
                record.update(outcome="response", response=value, http_status=status)
            record["attempt_history"].append({"attempt": attempt, "http_status": status, "outcome": "response"})
            break
        except HTTPError as exc:
            status = exc.code
            retryable = status == 429 or 500 <= status <= 599
            record.update(outcome="transport_error", error_type=f"http_{status}", http_status=status,
                          fatal=not retryable)
            record["attempt_history"].append({"attempt": attempt, "http_status": status, "outcome": "transport_error"})
            if not retryable or attempt == max_attempts:
                break
            time.sleep(min(30, 2 ** (attempt - 1)))
        except (URLError, TimeoutError, OSError, HTTPException) as exc:
            record.update(outcome="transport_error", error_type=type(exc).__name__, fatal=False)
            record["attempt_history"].append({"attempt": attempt, "error_type": type(exc).__name__, "outcome": "transport_error"})
            if attempt == max_attempts:
                break
            time.sleep(min(30, 2 ** (attempt - 1)))
    record.update(attempts=attempt, latency_seconds=round(time.monotonic() - started, 6))
    return record


def prediction_from_record(record, provider):
    value = record.get("response")
    if value is None:
        text, reason = "", record.get("provider_format_error", "missing_response")
    else:
        try:
            text, reason = extract_output(value, provider)
        except (AttributeError, TypeError, KeyError):
            text, reason = "", "malformed_response_structure"
    if reason == "completed":
        index, reason = parse_answer(text, record["n_options"])
    else:
        index = None
    return {key: record[key] for key in ("row_uid", "domain", "task", "model", "prompt_sha256", "input_sha256", "run_fingerprint")} | {
        "prediction_index": index, "invalid": index is None, "invalid_reason": reason,
        "probabilities": None, "probability_source": None,
        "response_sha256": object_sha256(value), "provider_model": value.get("model") if value else None,
        "usage": value.get("usage") if value else None,
    }


def run_api(inputs_path, config_path, output_dir, *, dry_run=False, limit=None, domains=None):
    config = load_config(config_path)
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer")
    summary, uids = validate_inputs(inputs_path)
    if domains and set(domains) - set(summary["domains"]):
        raise ValueError("Unknown requested domain")
    domains = sorted(set(domains)) if domains else None
    code_hashes = {name: file_sha256(Path(__file__).with_name(name))
                   for name in ("run_api.py", "prompting.py", "parsing.py")}
    identity = {"schema": "usersim_api_run_v1", "inputs_sha256": summary["inputs_sha256"],
                "config": config, "prompt_version": PROMPT_VERSION, "code_sha256": code_hashes,
                "limit": limit, "domains": domains}
    fingerprint = object_sha256(identity)
    planned_n = sum(summary["domains"][d] for d in domains) if domains else summary["n"]
    if limit:
        planned_n = min(planned_n, limit)
    if dry_run:
        return {**identity, "run_fingerprint": fingerprint, "dry_run": True, "api_requests": 0,
                "planned_n": planned_n, "full_cohort_n": summary["n"], "dataset": summary}
    key = os.environ.get(config.get("api_key_env", "API_KEY"))
    if not key:
        raise ValueError("Missing API key environment variable; no request sent")
    if not key.isascii() or any(ord(char) < 33 or ord(char) > 126 for char in key):
        raise ValueError("Malformed API key environment value; no request sent")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(output_dir):
        meta_path = output_dir / "run.json"
        if meta_path.exists():
            previous = json.loads(meta_path.read_text(encoding="utf-8"))
            if previous.get("run_fingerprint") != fingerprint:
                raise ValueError("Resume rejected: inputs/config/prompt/selection changed; use a new output directory")
        else:
            write_json(meta_path, {**identity, "run_fingerprint": fingerprint, "created_at_utc": utc_now(),
                                  "planned_n": planned_n, "full_cohort_n": summary["n"], "dataset": summary})
        prediction_path, raw_path = output_dir / "predictions.jsonl", output_dir / "raw_responses.jsonl"
        completed = set()
        existing_predictions = {}
        if prediction_path.exists():
            for record in iter_jsonl(prediction_path):
                if record.get("run_fingerprint") != fingerprint or record["row_uid"] in completed or record["row_uid"] not in uids:
                    raise ValueError("Prediction resume audit failed")
                completed.add(record["row_uid"])
                existing_predictions[record["row_uid"]] = record
        # Crash recovery: a committed raw response is never sampled again.
        successful_raw = set()
        recovered = {}
        if raw_path.exists():
            for record in iter_jsonl(raw_path):
                if record.get("run_fingerprint") != fingerprint or record["row_uid"] not in uids:
                    raise ValueError("Raw response resume audit failed")
                if record["outcome"] == "response":
                    uid = record["row_uid"]
                    if uid in successful_raw:
                        raise ValueError("Multiple accepted raw responses for one UID; refusing selective resume")
                    successful_raw.add(uid)
                    expected = prediction_from_record(record, config["provider"])
                    if uid in existing_predictions and existing_predictions[uid] != expected:
                        raise ValueError("Stored prediction disagrees with committed raw response")
                    if uid not in completed:
                        recovered[uid] = expected
            if not completed.issubset(successful_raw):
                raise ValueError("Stored predictions have no committed raw response evidence")
            for uid, prediction in recovered.items():
                append_jsonl(prediction_path, prediction)
                completed.add(uid)
        elif completed:
            raise ValueError("Missing raw response evidence for existing predictions")
        limiter = RateLimiter(config.get("requests_per_second", 2))
        stats = {"run_fingerprint": fingerprint, "planned_n": planned_n, "full_cohort_n": summary["n"],
                 "completed": len(completed), "transport_failures_this_invocation": 0,
                 "invalid": sum(r.get("invalid", False) for r in iter_jsonl(prediction_path)) if prediction_path.exists() else 0}
        selected_count = 0

        def pending_rows():
            nonlocal selected_count
            for row in iter_jsonl(inputs_path):
                if domains and row["domain"] not in domains:
                    continue
                if limit is not None and selected_count >= limit:
                    break
                selected_count += 1
                if row["row_uid"] not in completed:
                    yield row

        pending = iter(pending_rows())
        fatal = False
        with futures.ThreadPoolExecutor(max_workers=config.get("concurrency", 4)) as pool:
            active = set()

            def fill():
                while not fatal and len(active) < config.get("concurrency", 4):
                    row = next(pending, None)
                    if row is None:
                        break
                    active.add(pool.submit(_invoke, row, config, key, limiter, fingerprint))

            fill()
            while active:
                done, active = futures.wait(active, return_when=futures.FIRST_COMPLETED)
                for item in done:
                    record = item.result()
                    append_jsonl(raw_path, record)
                    if record["outcome"] == "response":
                        prediction = prediction_from_record(record, config["provider"])
                        append_jsonl(prediction_path, prediction)
                        completed.add(record["row_uid"])
                        stats["invalid"] += prediction["invalid"]
                    else:
                        stats["transport_failures_this_invocation"] += 1
                        fatal = fatal or record.get("fatal", False)
                    stats.update(completed=len(completed), pending=planned_n - len(completed),
                                 fatal_transport_error=fatal, updated_at_utc=utc_now())
                    write_json(output_dir / "progress.json", stats)
                fill()
        stats.update(complete=len(completed) == planned_n, subset=planned_n != summary["n"],
                     pending=planned_n - len(completed), updated_at_utc=utc_now())
        write_json(output_dir / "progress.json", stats)
        return stats
