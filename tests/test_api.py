"""Offline integration tests. The only HTTP endpoint is a loopback fixture."""
from contextlib import contextmanager
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from usersim_eval.__main__ import import_responses
from usersim_eval.io import canonical_json, iter_jsonl, object_sha256
from usersim_eval.parsing import extract_output, parse_answer
from usersim_eval.prompting import messages_for, prompt_sha256
from usersim_eval.run_api import load_config, run_api
from usersim_eval.score import score_files


def toy(index):
    return {"row_uid": f"synthetic:{index}", "domain": "mind", "task": "click", "ordered": True,
            "context_prefix": f"synthetic row {index}; candidate: fictional article", "history_lines": ["Earlier fictional article: No"],
            "question": "Will this synthetic user click?", "options": ["No", "Yes"], "option_values": [0, 1]}


@contextmanager
def mock_server(reply):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body)
            status, value = reply(body, len(calls))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(value).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port, calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def chat(text, finish="stop"):
    return {"model": "synthetic-fixture-revision", "choices": [{"finish_reason": finish,
            "message": {"content": text, "reasoning_content": "not an answer: option B"}}]}


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.inputs = self.root / "inputs.jsonl"
        self.labels = self.root / "labels.jsonl"
        self.inputs.write_text("".join(canonical_json(toy(i)) + "\n" for i in range(2)))
        self.labels.write_text("".join(canonical_json({"row_uid": f"synthetic:{i}", "label_index": i, "n_options": 2}) + "\n" for i in range(2)))
        self.config = self.root / "config.json"
        self.out = self.root / "out"

    def tearDown(self):
        self.temp.cleanup()

    def setup_config(self, port, provider="chat_completions", **updates):
        config = {"provider": provider, "base_url": f"http://127.0.0.1:{port}/v1", "model": "synthetic-test-model",
                  "api_key_env": "SYNTHETIC_TEST_KEY", "concurrency": 1, "requests_per_second": 0, "retries": 0,
                  "generation": {"max_completion_tokens": 128} if provider == "chat_completions" else {"max_output_tokens": 128}}
        config.update(updates)
        self.config.write_text(json.dumps(config))

    def test_complete_invalid_resume_and_score(self):
        def reply(body, n):
            return 200, chat('{"option":"A"}' if n == 1 else '{"option":1}')
        with mock_server(reply) as (port, calls), patch.dict(os.environ, {"SYNTHETIC_TEST_KEY": "synthetic-not-a-real-key"}):
            self.setup_config(port)
            result = run_api(self.inputs, self.config, self.out)
            self.assertTrue(result["complete"])
            self.assertEqual(result["invalid"], 1)
            self.assertEqual(len(calls), 2)
            self.assertTrue(run_api(self.inputs, self.config, self.out)["complete"])
            self.assertEqual(len(calls), 2)
            for body in calls:
                self.assertNotIn("label_index", json.dumps(body))
                self.assertNotIn("synthetic:0", json.dumps(body))
            for path in self.out.glob("*.json*"):
                self.assertNotIn("synthetic-not-a-real-key", path.read_text())
            scored = score_files(self.inputs, self.labels, [self.out / "predictions.jsonl"])
            # Domain key/schema may evolve; task scoring itself must complete.
            self.assertIn("domains", scored)

    def test_raw_committed_answer_recovers_without_new_request(self):
        with mock_server(lambda body, n: (200, chat('{"option":"A"}'))) as (port, calls), patch.dict(os.environ, {"SYNTHETIC_TEST_KEY": "synthetic"}):
            self.setup_config(port)
            run_api(self.inputs, self.config, self.out)
            (self.out / "predictions.jsonl").unlink()
            result = run_api(self.inputs, self.config, self.out)
            self.assertTrue(result["complete"])
            self.assertEqual(len(calls), 2)
            self.assertEqual(len(list(iter_jsonl(self.out / "predictions.jsonl"))), 2)

    def test_transport_failure_stays_pending(self):
        with mock_server(lambda body, n: (503, {"error": "fixture"})) as (port, calls), patch.dict(os.environ, {"SYNTHETIC_TEST_KEY": "synthetic"}):
            self.setup_config(port)
            result = run_api(self.inputs, self.config, self.out)
            self.assertFalse(result["complete"])
            self.assertEqual(result["pending"], 2)
            self.assertFalse((self.out / "predictions.jsonl").exists())

    def test_auth_failure_stops_queue(self):
        with mock_server(lambda body, n: (401, {"error": "fixture"})) as (port, calls), patch.dict(os.environ, {"SYNTHETIC_TEST_KEY": "synthetic"}):
            self.setup_config(port)
            result = run_api(self.inputs, self.config, self.out)
            self.assertEqual(len(calls), 1)
            self.assertTrue(result["fatal_transport_error"])
            self.assertFalse(result["complete"])

    def test_http200_service_error_remains_pending(self):
        with mock_server(lambda body, n: (200, {"error": {"code": "server_error"}})) as (port, calls), patch.dict(os.environ, {"SYNTHETIC_TEST_KEY": "synthetic"}):
            self.setup_config(port)
            result = run_api(self.inputs, self.config, self.out)
            self.assertFalse(result["complete"])
            self.assertEqual(result["pending"], 2)
            self.assertFalse((self.out / "predictions.jsonl").exists())

    def test_responses_and_no_tool_state(self):
        response = {"status": "completed", "output": [{"type": "reasoning", "summary": [{"text": "B"}]},
                    {"type": "message", "content": [{"type": "output_text", "text": '{"option":"B"}'}]}]}
        with mock_server(lambda body, n: (200, response)) as (port, calls), patch.dict(os.environ, {"SYNTHETIC_TEST_KEY": "synthetic"}):
            self.setup_config(port, provider="responses")
            result = run_api(self.inputs, self.config, self.out)
            self.assertEqual(result["invalid"], 0)
            self.assertTrue(all(not body["store"] and body["truncation"] == "disabled" and "tools" not in body for body in calls))

    def test_dry_run_needs_no_key_and_sends_nothing(self):
        self.setup_config(1)
        with patch.dict(os.environ, {}, clear=True):
            result = run_api(self.inputs, self.config, self.out, dry_run=True)
        self.assertEqual(result["api_requests"], 0)
        self.assertEqual(result["planned_n"], 2)
        self.assertFalse(self.out.exists())

    def test_malformed_key_has_no_value_in_error(self):
        self.setup_config(1)
        with patch.dict(os.environ, {"SYNTHETIC_TEST_KEY": "synthetic-secret\r\ninvalid"}):
            with self.assertRaisesRegex(ValueError, "Malformed API key") as caught:
                run_api(self.inputs, self.config, self.out)
        self.assertNotIn("synthetic-secret", str(caught.exception))

    def test_gt_and_remote_plaintext_rejected(self):
        row = toy(0)
        row["label_index"] = 1
        with self.assertRaisesRegex(ValueError, "GT"):
            messages_for(row)
        self.setup_config(1)
        config = json.loads(self.config.read_text())
        config["base_url"] = "http://remote.example/v1"
        self.config.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            load_config(self.config)

    def test_external_import_exact_coverage_and_invalid(self):
        path = self.root / "external.jsonl"
        path.write_text(canonical_json({"row_uid": "synthetic:0", "response_text": '{"option":"A"}',
            "prompt_sha256": prompt_sha256(toy(0)), "input_sha256": object_sha256(toy(0))}) + "\n")
        with self.assertRaisesRegex(ValueError, "exact full"):
            import_responses(self.inputs, path, self.root / "pred.jsonl", "external-test", "text")
        with path.open("a") as stream:
            stream.write(canonical_json({"row_uid": "synthetic:1", "response_text": "rating: 1",
                "prompt_sha256": prompt_sha256(toy(1)), "input_sha256": object_sha256(toy(1))}) + "\n")
        import_responses(self.inputs, path, self.root / "pred.jsonl", "external-test", "text")
        self.assertEqual(sum(row["invalid"] for row in iter_jsonl(self.root / "pred.jsonl")), 1)

    def test_external_hash_mismatch_rejected(self):
        path = self.root / "external.jsonl"
        path.write_text("".join(canonical_json({"row_uid": f"synthetic:{i}", "response_text": '{"option":"A"}',
             "prompt_sha256": "wrong", "input_sha256": object_sha256(toy(i))}) + "\n" for i in range(2)))
        with self.assertRaisesRegex(ValueError, "matching prompt_sha256"):
            import_responses(self.inputs, path, self.root / "pred.jsonl", "external-test", "text")
        self.assertFalse((self.root / "pred.jsonl").exists())

    def test_resume_config_change_rejected(self):
        with mock_server(lambda body, n: (200, chat('{"option":"A"}'))) as (port, calls), patch.dict(os.environ, {"SYNTHETIC_TEST_KEY": "synthetic"}):
            self.setup_config(port)
            run_api(self.inputs, self.config, self.out)
            config = json.loads(self.config.read_text())
            config["model"] = "another-model"
            self.config.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "Resume rejected"):
                run_api(self.inputs, self.config, self.out)


class ParserTests(unittest.TestCase):
    def test_letters_json_fences_and_complete_thinking(self):
        for value in ('{"option":"B"}', '```json\n{"option":"B"}\n```', '<think>A? no.</think> {"option":"B"}'):
            self.assertEqual(parse_answer(value, 2), (1, None))

    def test_no_ambiguous_numbers_no_rationale_scan(self):
        for value in ('1', 'A', '{"option":0}', '{"option":"1"}', '{"option":"a"}', 'I considered B. {"option":"A"}',
                      '{"option":"A","confidence":0.9}', '{"option":"C"}', '<think>{"option":"A"}',
                      '{"option":"A","option":"B"}'):
            self.assertIsNone(parse_answer(value, 2)[0])

    def test_reasoning_and_truncation_are_not_answer(self):
        self.assertEqual(extract_output(chat('{"option":"B"}', "length"), "chat_completions")[1], "finish_reason:length")
        self.assertEqual(extract_output({"status": "incomplete", "output": []}, "responses")[1], "status:incomplete")
        self.assertEqual(extract_output(chat('{"option":"A"}', None), "chat_completions")[1], "finish_reason:None")


if __name__ == "__main__":
    unittest.main()
