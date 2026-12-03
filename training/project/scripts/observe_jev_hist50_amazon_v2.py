#!/usr/bin/env python3
"""Run the frozen evaluator, recording rejected decoded responses for diagnosis.

Does not change requests, validation, retries, or saved predictions. Errors before
JSON decoding (including transport errors) are outside this observer's scope.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import threading
import uuid

import evaluate_jev_hist50_amazon_v2 as evaluator


def diagnostic_value(value):
    if isinstance(value, float) and not math.isfinite(value):
        return {'diagnostic_nonfinite_float': repr(value)}
    if isinstance(value, dict):
        return {key: diagnostic_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [diagnostic_value(item) for item in value]
    return value


def install_observer(diagnostics):
    diagnostics = Path(diagnostics)
    local = threading.local()
    original_request = evaluator.Client.request
    original_validate = evaluator.validate_response

    def request(client, row, model):
        local.context = {
            'index': row['index'], 'id': row['id'],
            'api_payload_sha256': hashlib.sha256(evaluator.canonical(evaluator.payload_for(row, model))).hexdigest(),
        }
        local.credential = client.credential
        try:
            return original_request(client, row, model)
        finally:
            del local.context
            del local.credential

    def validate(value):
        try:
            return original_validate(value)
        except Exception as error:
            context = getattr(local, 'context', None)
            if context is not None:
                try:
                    record = dict(context, time=evaluator.now(), error_type=type(error).__name__,
                                  validation_error=str(error), response=value)
                    serialized = json.dumps(diagnostic_value(record), ensure_ascii=False, indent=2, allow_nan=False)
                    # The original client checks raw bytes; also protect decoded strings.
                    credential = local.credential
                    if credential and credential in serialized:
                        serialized = json.dumps(dict(context, time=evaluator.now(),
                            error_type=type(error).__name__, response_omitted='credential echo detected'))
                    diagnostics.mkdir(parents=True, exist_ok=True)
                    path = diagnostics / f'rejected_{context["index"]}_{uuid.uuid4().hex}.json'
                    with path.open('x', encoding='utf-8') as handle:
                        handle.write(serialized + '\n')
                except Exception:
                    pass  # Diagnostics must never replace the original validation error.
            raise

    evaluator.Client.request = request
    evaluator.validate_response = validate


if __name__ == '__main__':
    out = evaluator.ROOT / 'runs/jev_hist50_amazon_20260929_v2'
    if '--out' in sys.argv:
        out = Path(sys.argv[sys.argv.index('--out') + 1]).resolve()
    install_observer(out / 'diagnostics')
    evaluator.main()
