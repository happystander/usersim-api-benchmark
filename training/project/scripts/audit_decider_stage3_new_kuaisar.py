#!/usr/bin/env python3
"""Independently verify the sealed additional KuaiSAR cache and compact rows."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "vendor/decider")]
from decider_usersim.data import NoShuffle, sha256_file
from decider_usersim.stage3_data import inspect_source, KUAI_ACTIONS
from kev_usersim.data import KuaiSARSource, ITEM_FIELDS, FEEDBACK_FIELDS, item_text
from decider.prompt import build
from decider.systemone import render_question


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def expand(values, columns):
    """Independent decoder; reject stray mask bits and discarded non-null values."""
    require(isinstance(values, list) and len(values) == len(columns) + 1, "Wrong compact width")
    mask = values[0]
    require(type(mask) is int and 0 <= mask < 1 << len(columns), "Invalid compact presence mask")
    for i, name in enumerate(columns):
        require(mask & (1 << i) or values[i + 1] is None, "Absent compact field has a discarded value")
    return {name: values[i + 1] for i, name in enumerate(columns) if mask & (1 << i)}


def audit():
    from transformers import AutoTokenizer
    directory = ROOT / "data/processed/decider_stage3_new50k_hist51_20261006/kuaisar"
    result_path = ROOT / "results/stage3_new50k_kuaisar_independent_audit.json"
    require(not result_path.exists(), "Refusing to overwrite an existing independent audit")
    manifest = json.loads((directory / "manifest.json").read_text())
    spec = inspect_source(directory, "train", full_hashes=True)
    require(spec["n_questions"] == 22500 and manifest["history_format"] == "compact_lossless", "Unexpected cache cohort/format")
    require(sha256_file(directory / "data_audit.json") == manifest["data_audit_sha256"], "Builder audit SHA mismatch")
    builder_audit = json.loads((directory / "data_audit.json").read_text())
    require(builder_audit["status"] == "PASS", "Builder audit did not pass")
    require(sha256_file(directory / "raw_audit.json") == manifest["raw_audit_sha256"], "Raw CSV proof SHA mismatch")
    raw_audit = json.loads((directory / "raw_audit.json").read_text())
    require(raw_audit["status"] == "PASS" and raw_audit["all_selected_targets_and_visible_history_raw_verified"], "Raw source proof did not pass")
    for name, digest in manifest["source_sha256"].items():
        require(sha256_file(ROOT / name) == digest, "Builder dependency drift: " + name)
    require(sha256_file(directory / manifest["rows"]["file"]) == manifest["rows"]["sha256"], "Selected rows SHA changed")
    source = KuaiSARSource(ROOT / "data/processed/kuaisar_temporal_v1")
    require(sha256_file(source.directory / "manifest.json") == manifest["source_manifest_sha256"], "Original source changed")
    columns, responses = (*ITEM_FIELDS, "past_response"), tuple(sorted(FEEDBACK_FIELDS))
    require(manifest["compact_lossless_schema"]["history_columns"] == list(columns)
            and manifest["compact_lossless_schema"]["response_columns"] == list(responses), "Compact schema changed")
    excluded = set()
    for version in ("v1", "v2_uniform"):
        old = ROOT / f"data/processed/decider_kuaisar_balanced100k_mmlu10k_8k_{version}"
        old_manifest = json.loads((old / "manifest.json").read_text())
        require(json.loads((old / "COMPLETE").read_text())["manifest_sha256"] == sha256_file(old / "manifest.json"), "Old training source seal mismatch")
        old_spec = old_manifest["splits"]["train"]["files"]["metadata"]
        path = old / old_spec["file"]
        require(sha256_file(path) == old_spec["sha256"], "Old training metadata changed")
        for line in path.open():
            record = json.loads(line)
            if record["metadata"]["domain"] == "kuaisar":
                excluded.add(int(record["metadata"]["event_id"]))
    for line in (ROOT / "data/processed/decider_stage3_mixed20k_balanced_v1/train_selection.jsonl").open():
        record = json.loads(line)
        if record["domain"] == "kuaisar":
            excluded.add(int(record["event_id"]))
    arrays = {name: np.load(directory / spec["files"][name]["file"], mmap_mode="r")
              for name in ("lengths", "golds", "nopts", "slots", "token_offsets", "metadata_offsets")}
    lengths, offsets = arrays["lengths"], arrays["token_offsets"]
    require(all(len(arrays[name]) == 22500 for name in ("lengths", "golds", "nopts", "slots", "metadata_offsets")), "Native array row count differs")
    require(len(offsets) == 22501 and offsets[0] == 0 and np.array_equal(np.diff(offsets), lengths), "Native token offsets invalid")
    require(np.all((lengths > 0) & (lengths <= 10000)) and np.array_equal(arrays["slots"], lengths - 1), "Native length/slot contract failed")
    tokens = np.memmap(directory / spec["files"]["tokens"]["file"], dtype="<u4", mode="r")
    require(int(offsets[-1]) == len(tokens), "Native token total differs")
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "data/models/decider_2b_v8", local_files_only=True)
    seen, counts, histories = set(), Counter(), Counter()
    independent_reencodings, history_values_verified = 0, 0
    proof_sha = hashlib.sha256()
    metadata_file = (directory / spec["files"]["metadata"]["file"]).open("rb")
    with (directory / manifest["rows"]["file"]).open() as rows:
        for i, line in enumerate(rows):
            row = json.loads(line)
            require(metadata_file.tell() == int(arrays["metadata_offsets"][i]), "Metadata offset differs")
            native = json.loads(metadata_file.readline()); meta = native["metadata"]
            event = int(row["source_event_id"]); key = row["action"]; gold = row["correct_index"]
            require(event not in seen and event not in excluded, "Repeated or old target")
            seen.add(event)
            require(key in KUAI_ACTIONS, "Excluded/unknown action admitted")
            target = source.targets["train"][row["source_index"]]
            require(int(target[0]) == event, "Target source index changed")
            qid = source.keys.index(key); nopts = 6 if key in ("watch_time", "watch_ratio") else 2
            require(int(source.arrays["labels"][event, qid]) == gold == int(arrays["golds"][i]) == meta["label"], "Target GT differs")
            require(int(arrays["nopts"][i]) == nopts and meta["option_names"] == list(range(nopts)), "Option mapping differs")
            require(native["ex_id"] == row["sample_id"] == f"KuaiSAR/train/{event}/question/{key}" and native["task"] == key, "Native identity differs")
            require(meta["event_id"] == event and meta["history_format"] == "compact_lossless", "Native event/format differs")
            begin, end, count = row["history_start_event"], row["history_end_event_exclusive"], row["visible_history_count"]
            require(51 <= count <= 64 and end - begin == count == meta["history_kept_count"], "Strict visible-history count failed")
            require(int(target[2]) == end and int(target[1]) <= begin, "Visible history is outside original history range")
            require(np.all(source.arrays["user_id"][begin:end] == row["user_id"])
                    and np.all(source.arrays["time_ms"][begin:end] < row["target_time_ms"]), "Future/same-time/cross-user history")
            require([int(source.arrays[name][event]) for name in ("user_id", "video_id", "time_ms")] == row["target_raw_key"], "Raw target key differs")
            require(20230524 <= int(source.arrays["date"][event]) < 20230607, "Target violates original temporal training partition")
            payload = tokens[int(offsets[i]):int(offsets[i + 1])]
            digest = hashlib.sha256(payload.tobytes()).hexdigest()
            require(digest == row["student_input_sha256"] == meta["student_input_sha256"], "Per-question token SHA changed")
            proof_sha.update(bytes.fromhex(digest))
            state_lines = row["state"].splitlines()
            require(len(state_lines) == 5 + count, "Partial or extra visible history rows")
            # Every compact history row is decoded independently and compared with
            # canonical values, whose raw CSV correspondence is separately sealed.
            for encoded, event_index in zip(state_lines[5:], range(end - 1, begin - 1, -1)):
                restored = expand(json.loads(encoded), columns)
                restored["past_response"] = expand(restored["past_response"], responses)
                expected = item_text(source.item_at(event_index))
                feedback = {}
                for field_index, action in enumerate(source.keys):
                    value = float(source.arrays["feedback"][event_index, field_index])
                    if np.isfinite(value) and value >= 0:
                        name = action if action in source.schema["binary"] else action + "_raw"
                        if name in FEEDBACK_FIELDS:
                            feedback[name] = int(value) if action in source.schema["binary"] else value
                expected["past_response"] = feedback
                require(restored == expected, "Compact representation lost/changed canonical history values")
                history_values_verified += 1
            require(json.loads(state_lines[1].removeprefix("Candidate video: ")) == item_text(source.item_at(event)), "Candidate fields differ")
            if i % 128 == 0:
                public = {name: value for name, value in source.questions[key].items() if name in ("type", "instructions", "criteria")}
                rendered = render_question(public)
                require(row["question"] == rendered["question"] and row["options"] == rendered["options"], "Prompt/options differ from source")
                def encode(answer):
                    return build(SimpleNamespace(context=row["state"], qs=[SimpleNamespace(text=rendered["question"],
                        options=rendered["options"], gold=answer)]), tokenizer, rng=NoShuffle(), max_options=10,
                        max_ctx_tokens=2**31 - 1, layout="state_first", chat=None)
                original = encode(gold); changed = encode((gold + 1) % nopts)
                require(original["ids"] == payload.tolist() == changed["ids"] and original["golds"] == [gold]
                        and changed["golds"] != original["golds"], "Independent native reconstruction or GT isolation failed")
                require(row["state"] in tokenizer.decode(original["ids"], skip_special_tokens=False,
                        clean_up_tokenization_spaces=False), "Token decoding changed visible state")
                independent_reencodings += 1
            counts[(key, gold)] += 1; histories[count] += 1
            if (i + 1) % 5000 == 0:
                print(json.dumps({"event": "independent_kuai_audit", "questions": i + 1,
                                  "complete_history_rows": history_values_verified}), flush=True)
    require(i + 1 == 22500 and not metadata_file.readline(), "Extra/missing questions")
    metadata_file.close()
    expected_counts = {(key, label): (375 if key.startswith("watch_") else 1125)
                       for key in KUAI_ACTIONS for label in range(6 if key.startswith("watch_") else 2)}
    require(dict(counts) == expected_counts, "Task/option balancing failed")
    for split in ("validation", "calibration", "test"):
        require(not seen.intersection(map(int, source.targets[split][:, 0])), "Held-out target admitted")
    report = {"status": "PASS", "created_at": datetime.now(timezone.utc).isoformat(), "component": str(directory),
              "manifest_sha256": sha256_file(directory / "manifest.json"), "auditor_sha256": sha256_file(__file__),
              "n_questions": 22500, "unique_target_events": len(seen), "old_train_target_overlap": 0,
              "heldout_target_overlap": 0, "task_option_counts": {f"{key}/{label}": n for (key, label), n in sorted(counts.items())},
              "visible_history_distribution": dict(sorted(histories.items())), "visible_history_min": min(histories),
              "visible_history_max": max(histories), "all_native_file_and_per_input_sha_verified": True,
              "per_question_input_sha256_aggregate": proof_sha.hexdigest(), "all_gt_verified_against_original_arrays": True,
              "all_histories_same_user_strictly_before_target": True, "all_compact_history_rows_independently_expanded_and_exact": history_values_verified,
              "independent_native_reencoding_gt_mutation_and_state_decode_checks": independent_reencodings,
              "raw_csv_proof_sha256": sha256_file(directory / "raw_audit.json"),
              "raw_csv_proof_scope": "Builder independently reread all selected targets and history CSV rows; this audit separately verifies canonical arrays, native inputs and compact values",
              "representation_note": "Lossless relative to the original Stage1 renderer, which already whitelists item fields and limits caption identifiers to32",
              "builder_sources_sha256": manifest["source_sha256"]}
    result_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": "PASS", "path": str(result_path), "sha256": sha256_file(result_path),
                      "questions": 22500, "history_rows": history_values_verified}), flush=True)
    return report


if __name__ == "__main__":
    audit()
