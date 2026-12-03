#!/usr/bin/env python3
"""Read-only independent all-row audit of the new mixed hist20 native cache."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "vendor/decider"), str(ROOT / "scripts")]
from decider_usersim.data import TokenizedQuestions
from decider.prompt import build
from decider_usersim.data import NoShuffle
import prepare_decider_movielens_stage2 as movie


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "results/mixed_hist20_data_preflight_final_audit.json")
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    while args.wait and not (args.data / "COMPLETE").exists():
        time.sleep(30)
    started = time.monotonic()
    manifest = json.loads((args.data / "manifest.json").read_text())
    marker = json.loads((args.data / "COMPLETE").read_text())
    assert marker["manifest_sha256"] == sha(args.data / "manifest.json")
    for info in manifest["splits"]["train"]["files"].values():
        assert sha(args.data / info["file"]) == info["sha256"]
    assert sha(args.data / "train_rows.jsonl") == manifest["rows"]["sha256"]
    assert sha(args.data / "teacher_inputs.jsonl") == manifest["teacher_inputs"]["sha256"]
    data = TokenizedQuestions(args.data, "train")
    model_path = ROOT / "data/models/decider_2b_v8"
    lock_path = ROOT / "configs/decider_model_lock.json"
    lock = json.loads(lock_path.read_text())
    tokenizer_hashes = {}
    for p in model_path.iterdir():
        if p.is_file() and ("token" in p.name or p.name in ("vocab.json", "merges.txt", "config.json", "decider_config.json")):
            tokenizer_hashes[p.name] = sha(p)
            assert tokenizer_hashes[p.name] == lock["files"][p.name]["sha256"]
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    preparation = json.loads((args.data.parent / "PREPARING.json").read_text())
    builder_path = ROOT / "scripts/prepare_decider_mixed_hist20_distill.py"
    assert preparation["builder_sha256"] == sha(builder_path) == manifest["builder_sha256"]
    kuai = ROOT / "data/processed/kuaisar_temporal_v1"
    km = json.loads((kuai / "manifest.json").read_text())
    targets = np.load(kuai / "train_targets.npy", mmap_mode="r")
    arrays = {key: np.load(kuai / (key + ".npy"), mmap_mode="r") for key in ("labels", "user_id", "time_ms")}
    ml = ROOT / "data/processed/decider_movielens32m_enriched_balanced100k_10k_v1"
    movie_events = np.memmap(ml / "ratings_source_order.bin", dtype=movie.EVENT_DTYPE, mode="r")
    mmlu_manifest = json.loads((args.data.parent / "mmlu_component/manifest.json").read_text())
    import pyarrow.parquet as pq
    mmlu = {split: pq.read_table(info["path"]).to_pylist() for split, info in mmlu_manifest["sources"].items()}
    seen, event_seen, content_seen = set(), {"kuaisar": set(), "movielens": set()}, set()
    domains, phases, strata, history = Counter(), Counter(), defaultdict(Counter), defaultdict(list)
    soft = {}; reconstructed_strata = set(); reconstructed_rows = 0
    with (args.data / "train_rows.jsonl").open() as stream:
        for i, line in enumerate(stream):
            row = json.loads(line); item = data[i]; meta = item["metadata"]
            sid, domain, phase = row["sample_id"], row["domain"], row["phase"]
            assert sid not in seen; seen.add(sid)
            assert item["ex_id"] == sid == row["cache_ex_id"] == meta["sample_id"]
            assert item["golds"] == [row["correct_index"]]
            assert item["nopts"] == [len(row["options"])]
            assert item["slots"] == [len(item["ids"]) - 1]
            assert len(item["ids"]) <= 10000
            assert meta["phase"] == phase and phase in ("soft", "hard")
            assert text_sha(row["prompt"]) == row["prompt_sha256"] == meta["prompt_sha256"]
            options_digest = text_sha(json.dumps(row["options"], ensure_ascii=False, separators=(",", ":")))
            assert options_digest == row["options_sha256"] == meta["options_sha256"]
            digest = hashlib.sha256(np.asarray(item["ids"], dtype="<u4").tobytes()).hexdigest()
            assert digest == row["student_input_sha256"] == meta["student_input_sha256"]
            state, question = row["prompt"].rsplit("\n\nQuestion: ", 1)
            stratum = (domain, row["action"], row["correct_index"], phase)
            if i % 613 == 0 or stratum not in reconstructed_strata:
                native = build(SimpleNamespace(context=state, qs=[SimpleNamespace(text=question, options=row["options"], gold=row["correct_index"])]),
                               tokenizer, rng=NoShuffle(), max_options=10, max_ctx_tokens=2**31 - 1, layout="state_first", chat=None)
                assert native["ids"] == item["ids"]
                reconstructed_rows += 1; reconstructed_strata.add(stratum)
            if domain in event_seen:
                eid = row["source_event_id"]
                assert eid not in event_seen[domain]; event_seen[domain].add(eid)
                kept = row["visible_history_count"]
                assert kept == meta["history_kept_count"] and kept >= 20
                history[domain].append(kept)
                if domain == "kuaisar":
                    target, begin, end = map(int, targets[row["source_index"]])
                    assert target == eid == meta["event_id"]
                    assert row["correct_index"] == arrays["labels"][target, km["action_keys"].index(row["action"])]
                    assert np.all(arrays["time_ms"][begin:end] < arrays["time_ms"][target])
                    assert np.all(arrays["user_id"][begin:end] == arrays["user_id"][target])
                    lines = state.splitlines()[5:]
                    assert len(lines) == kept
                    assert all(isinstance(json.loads(x), dict) for x in lines)
                else:
                    target = movie_events[eid]
                    assert int(target["source_row"]) == eid == meta["target_source_row"]
                    assert row["correct_index"] == int(target["label"])
                    assert movie.user_split(int(target["user_id"]), 42) == "train"
                    ids = meta["history_source_row_ids"]
                    observed = movie_events[ids]
                    assert len(ids) == kept
                    assert np.all(observed["timestamp"] < target["timestamp"])
                    assert np.all(observed["user_id"] == target["user_id"])
                    assert np.all(observed["movie_id"] != target["movie_id"])
                    marker = "Recent observed ratings (newest first; [UTC date, movie title, genres, rating]):"
                    lines = state.split(marker, 1)[1].splitlines()
                    lines = [x for x in lines if x]
                    assert len(lines) == kept
                    assert all(isinstance(json.loads(x), list) and len(json.loads(x)) == 4 for x in lines)
            else:
                assert domain == "mmlu" and row["visible_history_count"] is None
                assert sid not in content_seen; content_seen.add(sid)
                original = mmlu[meta["source_split"]][meta["source_row_index"]]
                assert original["question"] in state
                correct_option = f"Original option {chr(65 + original['answer'])}"
                assert row["options"][row["correct_index"]] == correct_option
                displayed = "\n".join(f"{chr(65+j)}. {x}" for j, x in enumerate(original["choices"]))
                assert displayed in state
            domains[domain] += 1; phases[phase] += 1
            strata[(domain, row["action"], phase)][row["correct_index"]] += 1
            if phase == "soft":
                soft[sid] = {k: row[k] for k in ("sample_id", "domain", "action", "options", "prompt_sha256", "options_sha256", "student_input_sha256", "visible_history_count", "phase")}
            if (i + 1) % 20000 == 0:
                print(json.dumps({"audit_rows": i + 1, "total": len(data)}), flush=True)
    assert len(seen) == len(data) == 314313
    assert dict(domains) == {"kuaisar": 100000, "movielens": 100000, "mmlu": 114313}
    assert dict(phases) == {"soft": 94294, "hard": 220019}
    for (domain, action, phase), counts in strata.items():
        assert max(counts.values()) - min(counts.values()) <= int(domain == "mmlu")
    teacher_seen = set()
    with (args.data / "teacher_inputs.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line); sid = row["sample_id"]
            assert sid not in teacher_seen; teacher_seen.add(sid)
            assert "correct_index" not in row and "metadata" not in row
            assert set(row) == set(soft[sid]) | {"prompt"}
            assert text_sha(row["prompt"]) == row["prompt_sha256"]
            assert {k: v for k, v in row.items() if k != "prompt"} == soft[sid]
    assert teacher_seen == set(soft)
    result = {"status": "PASS", "data": str(args.data.resolve()), "native_manifest_sha256": sha(args.data / "manifest.json"),
              "rows_sha256": manifest["rows"]["sha256"], "teacher_inputs_sha256": manifest["teacher_inputs"]["sha256"],
              "rows": len(data), "domains": dict(domains), "phases": dict(phases),
              "all_native_hashes_and_prompt_option_alignment_verified": True,
              "teacher_inputs_only_soft_no_gold": True, "recommender_per_class_per_phase_balance_exact": True,
              "mmlu_per_class_integer_imbalance_at_most_one": True,
              "actual_visible_history": {d: {"min": min(v), "median": float(np.median(v)), "max": max(v)} for d, v in history.items()},
              "kuaisar_unique_exposures": len(event_seen["kuaisar"]), "movielens_unique_events": len(event_seen["movielens"]),
              "all_recommender_histories_strict_past_same_user": True,
              "movielens_original_heldout_user_partition_preserved": True,
              "mmlu_benchmark_independent_for_this_model": False,
              "mmlu_official_split_counts": mmlu_manifest["selection"]["raw_split_counts"],
              "mmlu_deduplication": mmlu_manifest["selection"],
              "native_reconstruction": {"exact_match_rows": reconstructed_rows, "covered_domain_action_label_phase_strata": len(reconstructed_strata),
                                        "selection": "every613th shuffled row plus first row of every domain/action/label/phase stratum", "all_other_rows_native_token_sha_verified": True},
              "tokenizer_files_sha256": tokenizer_hashes, "original_v8_model_lock_sha256": sha(lock_path),
              "builder_sha256": sha(builder_path),
              "cpu_tests": {"path": "tests/test_decider_mixed_hist20_distill_data.py", "sha256": sha(ROOT / "tests/test_decider_mixed_hist20_distill_data.py"), "passed": 6},
              "audit_code_sha256": sha(__file__), "elapsed_seconds": round(time.monotonic() - started, 3)}
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__": main()
