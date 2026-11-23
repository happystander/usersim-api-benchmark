"""Regression cases found in independent API/provenance review."""
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from test_api import chat, mock_server, toy
from usersim_eval.__main__ import import_responses
from usersim_eval.io import canonical_json
from usersim_eval.parsing import extract_output
from usersim_eval.run_api import _invoke, RateLimiter, run_api


class ApiReviewChecks(unittest.TestCase):
    def test_explicit_api_error_in_http_200_is_pending_not_model_invalid(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, config = root / "inputs.jsonl", root / "config.json"
            inputs.write_text("".join(canonical_json(toy(i)) + "\n" for i in range(2)))
            with mock_server(lambda body, n: (200, {"error": {"type": "insufficient_quota", "message": "fixture"}})) as (port, calls):
                config.write_text(json.dumps({"provider": "chat_completions", "base_url": f"http://127.0.0.1:{port}/v1",
                    "model": "synthetic-test-model", "api_key_env": "SYNTHETIC_TEST_KEY", "retries": 0,
                    "concurrency": 1, "requests_per_second": 0, "generation": {"max_completion_tokens": 128}}))
                with patch.dict(os.environ, {"SYNTHETIC_TEST_KEY": "synthetic"}):
                    result = run_api(inputs, config, root / "out")
            self.assertFalse(result["complete"])
            self.assertEqual(result["pending"], 2)
            self.assertFalse((root / "out" / "predictions.jsonl").exists())

    def test_unknown_chat_finish_reason_is_not_completed(self):
        self.assertNotEqual(extract_output(chat('{"option":"A"}', None), "chat_completions")[1], "completed")

    def test_import_cannot_replace_claimed_wrong_prompt_hash_with_local_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, external = root / "inputs.jsonl", root / "external.jsonl"
            inputs.write_text("".join(canonical_json(toy(i)) + "\n" for i in range(2)))
            external.write_text("".join(canonical_json({"row_uid": f"synthetic:{i}",
                "response_text": '{"option":"A"}', "prompt_sha256": "0" * 64}) + "\n" for i in range(2)))
            with self.assertRaises(ValueError):
                import_responses(inputs, external, root / "predictions.jsonl", "external-model", "text")

    def test_partial_http_read_is_recorded_as_transport_failure(self):
        config = {"provider": "chat_completions", "base_url": "http://127.0.0.1:1/v1", "model": "synthetic-test-model",
                  "retries": 0, "generation": {"max_completion_tokens": 128}}
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.side_effect = IncompleteRead(b"partial fixture", 100)
        with patch("usersim_eval.run_api.build_opener") as factory:
            factory.return_value.open.return_value = response
            record = _invoke(toy(0), config, "synthetic", RateLimiter(0), "synthetic-run")
        self.assertEqual(record["outcome"], "transport_error")
        self.assertNotIn("response", record)


if __name__ == "__main__":
    unittest.main()
