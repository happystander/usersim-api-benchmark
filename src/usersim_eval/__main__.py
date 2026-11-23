"""CLI: run, score, validate, preview, export-requests, import-responses, compare."""
import argparse
import csv
import json
from pathlib import Path
import sys

from .io import canonical_json, iter_jsonl, object_sha256, write_json
from .parsing import parse_answer
from .prompting import messages_for, prompt_sha256
from .run_api import envelope_error, load_config, prediction_from_record, request_body, run_api, validate_inputs


def export_requests(inputs, config_path, out):
    config = load_config(config_path)
    summary, _ = validate_inputs(inputs)
    out = Path(out)
    if out.exists():
        raise ValueError("Refusing to overwrite request export")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as stream:
        for row in iter_jsonl(inputs):
            stream.write(canonical_json({"row_uid": row["row_uid"], "domain": row["domain"],
                    "task": row["task"], "prompt_sha256": prompt_sha256(row), "input_sha256": row.get("input_sha256", object_sha256(row)),
                "request": request_body(row, config)}) + "\n")
    write_json(out.with_suffix(".manifest.json"), {"dataset": summary, "config": config,
               "note": "Label-blind request export; contains licensed history text. Do not redistribute."})
    return {"exported_n": summary["n"], "path": str(out)}


def import_responses(inputs, responses, out, model, response_format):
    """Adapt a complete externally run API result set without retrying bad answers."""
    _, expected = validate_inputs(inputs)
    external = {}
    for row in iter_jsonl(responses):
        uid = row.get("row_uid")
        if uid in external or uid not in expected:
            raise ValueError("Duplicate or unknown response UID")
        external[uid] = row
    if set(external) != expected:
        raise ValueError("Responses must cover the exact full input cohort; finish transport failures first")
    out = Path(out)
    if out.exists():
        raise ValueError("Refusing to overwrite prediction file")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Validate the external schema before creating any output file.
    for row in external.values():
        if response_format == "text" and not isinstance(row.get("response_text"), str):
            raise ValueError("Text import requires response_text for every UID")
        if response_format != "text" and not isinstance(row.get("response"), dict):
            raise ValueError("API import requires raw response object for every UID")
        if response_format != "text":
            value = row["response"]
            if value.get("error") is not None or envelope_error(value, response_format):
                raise ValueError("External API service failures are pending requests, not model answers; finish them before import")
    for row in iter_jsonl(inputs):
        raw = external[row["row_uid"]]
        if raw.get("prompt_sha256") != prompt_sha256(row) or raw.get("input_sha256") != row.get("input_sha256", object_sha256(row)):
            raise ValueError("External results must carry matching prompt_sha256 and input_sha256 from export-requests")
    with out.open("w", encoding="utf-8") as stream:
        for row in iter_jsonl(inputs):
            raw = external[row["row_uid"]]
            if response_format == "text":
                index, reason = parse_answer(raw["response_text"], len(row["options"]))
                prediction = {"row_uid": row["row_uid"], "domain": row["domain"], "task": row["task"],
                    "model": model, "prediction_index": index, "invalid": index is None,
                    "invalid_reason": reason, "probabilities": None, "probability_source": None,
                    "prompt_sha256": prompt_sha256(row), "input_sha256": row.get("input_sha256", object_sha256(row))}
            else:
                record = {"row_uid": row["row_uid"], "domain": row["domain"], "task": row["task"],
                    "model": model, "n_options": len(row["options"]), "prompt_sha256": prompt_sha256(row),
                    "input_sha256": row.get("input_sha256", object_sha256(row)), "response": raw["response"],
                    "run_fingerprint": "external-import"}
                prediction = prediction_from_record(record, response_format)
            prediction["external_response_sha256"] = object_sha256(raw)
            prediction["provenance"] = "external_declared_hash_match; API caller must retain actual request evidence"
            stream.write(canonical_json(prediction) + "\n")
    return {"imported_n": len(external), "path": str(out)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Six-domain, fixed-cohort generative API user simulation evaluation")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Label-blind, resumable API inference")
    run.add_argument("--inputs", default="data/inputs.jsonl")
    run.add_argument("--config", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--limit", type=int, help="Smoke-only subset; cannot score against full-cohort references")
    run.add_argument("--domain", action="append", dest="domains")
    score = sub.add_parser("score", help="Strict full-cohort scoring; labels read only here")
    score.add_argument("arguments", nargs=argparse.REMAINDER)
    validate = sub.add_parser("validate", help="Verify all API input schemas/context hashes")
    validate.add_argument("--inputs", default="data/inputs.jsonl")
    preview = sub.add_parser("preview", help="Display one exact model prompt, without GT")
    preview.add_argument("--inputs", default="examples/synthetic_inputs.jsonl")
    preview.add_argument("--row-uid")
    export = sub.add_parser("export-requests", help="Export exact request bodies for your own API adapter")
    export.add_argument("--inputs", default="data/inputs.jsonl")
    export.add_argument("--config", required=True)
    export.add_argument("--out", required=True)
    imp = sub.add_parser("import-responses", help="Import a full externally collected response cohort")
    imp.add_argument("--inputs", default="data/inputs.jsonl")
    imp.add_argument("--responses", required=True)
    imp.add_argument("--out", required=True)
    imp.add_argument("--model", required=True)
    imp.add_argument("--format", choices=("text", "chat_completions", "responses"), default="text")
    # Delegate score argument parsing directly so --inputs isn't swallowed by a subparser.
    actual = list(sys.argv[1:] if argv is None else argv)
    if actual and actual[0] == "score":
        from .score import main as score_main
        return score_main(actual[1:])
    args = parser.parse_args(actual)
    try:
        if args.command == "run":
            result = run_api(args.inputs, args.config, args.out, dry_run=args.dry_run,
                             limit=args.limit, domains=args.domains)
        elif args.command == "validate":
            result = validate_inputs(args.inputs)[0]
        elif args.command == "preview":
            row = next((row for row in iter_jsonl(args.inputs) if not args.row_uid or row["row_uid"] == args.row_uid), None)
            if row is None:
                raise ValueError("UID not found")
            result = {"row_uid": row["row_uid"], "messages": messages_for(row), "prompt_sha256": prompt_sha256(row)}
        elif args.command == "export-requests":
            result = export_requests(args.inputs, args.config, args.out)
        elif args.command == "import-responses":
            result = import_responses(args.inputs, args.responses, args.out, args.model, args.format)
        else:
            parser.error("Unknown command")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.command == "run" and not args.dry_run and not result.get("complete"):
            return 2
        return 0
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
