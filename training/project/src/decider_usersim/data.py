"""Native single-question Decider prompts and disk-backed token caches.

Data preparation imports no model or torch. Labels remain outside prompt text;
only the tail of the original state may be truncated. Question/options are
rendered by upstream Decider and always remain complete and in canonical order.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from decider.prompt import MAX_OPTIONS, build
from decider.systemone import render_question, render_state


class NoShuffle:
    """Keep canonical labels; silently dropping options is never allowed."""

    def shuffle(self, values):
        pass

    def sample(self, values, count):
        raise ValueError("Option subsampling is forbidden for this dataset")


def sha256_file(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def iter_requests(path):
    with Path(path).open("rb") as handle:
        for line in handle:
            if not line.strip():
                raise ValueError("Blank records are not permitted")
            yield json.loads(line)


def _domain(metadata, key):
    if metadata.get("source_family") == "mmlu" or metadata.get("source") == "MMLU":
        if key != "mmlu_answer":
            raise ValueError("Unexpected MMLU question key")
        return "mmlu"
    if str(metadata.get("source", "")).startswith("KuaiSAR/"):
        return "kuaisar"
    raise ValueError("Question must retain its KuaiSAR or MMLU source identity")


class _ContextTokens:
    """Reuse already encoded full state tokens inside upstream prompt.build."""

    def __init__(self, tokenizer, context_text, context_ids):
        self.tokenizer = tokenizer
        self.context_text = context_text
        self.context_ids = context_ids

    def encode(self, text, **kwargs):
        if text == self.context_text:
            return self.context_ids
        return self.tokenizer.encode(text, **kwargs)


def encode_question(tokenizer, request, key, max_length=8192, *,
                    source_record_index=0, context_ids=None):
    """One original typed question -> one native letter-answer slot.

    ``context_ids`` can reuse ``tokenizer.encode('Context:\\n' + rendered_state,
    add_special_tokens=False)`` across questions/batched preparation. Both prompt
    construction calls use upstream ``build`` with NoShuffle and plain
    state_first. MMLU rows are rejected, never truncated, if they exceed budget.
    """
    if not isinstance(max_length, int) or isinstance(max_length, bool) or max_length < 1:
        raise ValueError("max_length must be a positive integer")
    if key not in request.get("questions", {}) or key in {"search", "search_item_related"}:
        raise ValueError("Unknown or excluded prediction question")
    spec = request["questions"][key]
    if "label" not in spec:
        raise ValueError("Missing gold label")
    # Never pass training-only fields to the serving renderer.
    public = {name: value for name, value in spec.items()
              if name in ("type", "instructions", "criteria")}
    public["isolated"] = False
    rendered = render_question(public)
    original_label = spec["label"]
    if rendered["type"] == "noul":
        if type(original_label) is not bool:
            raise ValueError("Noul gold must be an actual boolean")
        gold = int(original_label)
    elif rendered["type"] == "score":
        if type(original_label) is not int or not 0 <= original_label < len(rendered["options"]):
            raise ValueError("Score gold must be a valid integer level")
        gold = original_label
    else:
        if original_label not in rendered["names"]:
            raise ValueError("Choice gold is not a canonical option key")
        gold = rendered["names"].index(original_label)
    state = render_state(request["state"])
    full_context_text = "Context:\n" + state
    if context_ids is None:
        context_ids = tokenizer.encode(full_context_text, add_special_tokens=False)
    question = SimpleNamespace(text=rendered["question"], options=rendered["options"], gold=gold)
    example = SimpleNamespace(context="", qs=[question], task=key, image=None)
    suffix = build(example, tokenizer, rng=NoShuffle(), max_options=MAX_OPTIONS,
                   max_ctx_tokens=0, layout="state_first", chat=None)
    budget = max_length - len(suffix["ids"])
    prefix_length = len(tokenizer.encode("Context:\n", add_special_tokens=False))
    if budget < prefix_length:
        raise ValueError("Complete question/options leave no room for the state prefix")
    meta = dict(request.get("_meta", {}))
    domain = _domain(meta, key)
    if domain == "mmlu" and len(context_ids) > budget:
        raise ValueError("MMLU exceeds the context budget; truncating its question is forbidden")
    candidate_preserved = None
    if domain == "kuaisar" and "Candidate video:" in state:
        candidate_end = state.find("\n", state.index("Candidate video:"))
        if candidate_end < 0:
            candidate_end = len(state)
        candidate_tokens = len(tokenizer.encode("Context:\n" + state[:candidate_end], add_special_tokens=False))
        candidate_preserved = candidate_tokens <= budget
        if not candidate_preserved:
            raise ValueError("Context budget would truncate the candidate video metadata")
    example.context = state
    native = build(example, _ContextTokens(tokenizer, full_context_text, context_ids),
                   rng=NoShuffle(), max_options=MAX_OPTIONS, max_ctx_tokens=budget,
                   layout="state_first", chat=None)
    canonical = list(range(len(rendered["options"])))
    if (native["perms"] != [canonical] or native["golds"] != [gold]
            or native["nopts"] != [len(canonical)] or native["slots"] != [len(native["ids"]) - 1]
            or native["ids"] != list(context_ids[:budget]) + suffix["ids"]
            or len(native["ids"]) > max_length):
        raise ValueError("Upstream prompt no longer satisfies the canonical single-slot contract")
    if key not in meta.get("question_ids", {}):
        raise ValueError("Missing original source question ID")
    original_id = meta.get("id")
    if not isinstance(original_id, str) or not original_id:
        raise ValueError("Missing original record ID")
    suffix_id = "/question/" + key
    ex_id = original_id if original_id.endswith(suffix_id) else original_id + suffix_id
    qid = meta["question_ids"][key]
    kept = min(len(context_ids), budget)
    meta.update(question_ids={key: qid}, question_id=qid, question_key=key,
                original_record_id=original_id, source_record_index=int(source_record_index),
                domain=domain, qtype=rendered["type"], original_label=original_label, label=gold,
                option_names=rendered["names"], isolated=False,
                context_original_tokens=len(context_ids), context_kept_tokens=kept,
                context_budget=budget, context_truncated=kept < len(context_ids),
                question_option_tokens=len(suffix["ids"]), candidate_preserved=candidate_preserved)
    native.update(task=key, ex_id=ex_id, metadata=meta)
    return native


def write_tokenized_split(requests, directory, split, tokenizer, *, max_length=8192,
                          batch_size=64, single_question=False, expected_records=None,
                          expected_questions=None, progress=None):
    """Stream request batches into a ragged token file and seekable metadata.

    No all-dataset token lists or pickles are created. Multi-question heldout
    requests reuse state tokenization and become one independent row per action.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    names = {"tokens": f"{split}.tokens.bin", "token_offsets": f"{split}.token_offsets.npy",
             "lengths": f"{split}.lengths.npy", "slots": f"{split}.slots.npy",
             "golds": f"{split}.golds.npy", "nopts": f"{split}.nopts.npy",
             "metadata": f"{split}.metadata.jsonl", "metadata_offsets": f"{split}.metadata_offsets.npy"}
    if any((directory / name).exists() for name in names.values()):
        raise FileExistsError("Tokenized split artifacts already exist")
    token_offsets, lengths, slots, golds, nopts, metadata_offsets = [0], [], [], [], [], []
    original_lengths, kept_lengths = [], []
    tasks, domains, truncated_domains = Counter(), Counter(), Counter()
    labels = defaultdict(Counter)
    seen_ids = set()
    token_hash, metadata_hash = hashlib.sha256(), hashlib.sha256()
    source_count = 0

    with (directory / names["tokens"]).open("wb") as token_file, \
            (directory / names["metadata"]).open("wb") as metadata_file:
        def consume(batch):
            nonlocal source_count
            state_texts = ["Context:\n" + render_state(request["state"]) for request in batch]
            encoded_states = tokenizer(state_texts, add_special_tokens=False, truncation=False,
                                       return_attention_mask=False, return_token_type_ids=False)["input_ids"]
            if len(encoded_states) != len(batch):
                raise ValueError("Tokenizer changed the batch cardinality")
            for request, context_ids in zip(batch, encoded_states):
                questions = request.get("questions", {})
                if not questions or (single_question and len(questions) != 1):
                    raise ValueError("Training records must each contain one question")
                for key in questions:
                    item = encode_question(tokenizer, request, key, max_length,
                                           source_record_index=source_count, context_ids=context_ids)
                    if item["ex_id"] in seen_ids:
                        raise ValueError("Duplicate original record/question identity")
                    seen_ids.add(item["ex_id"])
                    ids = np.asarray(item["ids"])
                    if ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids > np.iinfo(np.uint32).max):
                        raise ValueError("Token IDs do not fit the uint32 cache")
                    payload = ids.astype("<u4").tobytes()
                    token_file.write(payload); token_hash.update(payload)
                    token_offsets.append(token_offsets[-1] + len(ids)); lengths.append(len(ids))
                    slots.append(item["slots"][0]); golds.append(item["golds"][0]); nopts.append(item["nopts"][0])
                    metadata_offsets.append(metadata_file.tell())
                    payload = (json.dumps({k: item[k] for k in ("task", "ex_id", "metadata")},
                                          ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()
                    metadata_file.write(payload); metadata_hash.update(payload)
                    meta = item["metadata"]
                    tasks[key] += 1; domains[meta["domain"]] += 1
                    truncated_domains[meta["domain"]] += int(meta["context_truncated"])
                    labels[key][item["golds"][0]] += 1
                    original_lengths.append(meta["context_original_tokens"])
                    kept_lengths.append(meta["context_kept_tokens"])
                source_count += 1
            if progress:
                progress({"split": split, "source_records": source_count,
                          "questions": len(lengths), "tokens_written": token_offsets[-1]})

        batch = []
        for request in requests:
            batch.append(request)
            if len(batch) == batch_size:
                consume(batch); batch = []
        if batch:
            consume(batch)
    if not lengths:
        raise ValueError("Cannot publish an empty tokenized split")
    if expected_records is not None and source_count != expected_records:
        raise ValueError("Source record count changed during preparation")
    if expected_questions is not None and len(lengths) != expected_questions:
        raise ValueError("Preparation lost or added selected questions")
    arrays = {"token_offsets": (token_offsets, "<u8"), "lengths": (lengths, "<u4"),
              "slots": (slots, "<u4"), "golds": (golds, "<i2"), "nopts": (nopts, "<u2"),
              "metadata_offsets": (metadata_offsets, "<u8")}
    for key, (values, dtype) in arrays.items():
        np.save(directory / names[key], np.asarray(values, dtype=dtype))
    files = {key: {"file": name, "bytes": (directory / name).stat().st_size,
                   "sha256": (token_hash.hexdigest() if key == "tokens" else metadata_hash.hexdigest()
                              if key == "metadata" else sha256_file(directory / name))}
             for key, name in names.items()}
    original = np.asarray(original_lengths, dtype=np.int64)
    kept = np.asarray(kept_lengths, dtype=np.int64)
    length_array = np.asarray(lengths)
    return {"source_records": source_count, "n_records": len(lengths), "n_questions": len(lengths),
            "n_tokens": int(token_offsets[-1]), "records_by_task": dict(tasks), "records_by_domain": dict(domains),
            "labels": {key: {"valid": sum(value.values()), "class_counts": [value[i] for i in range(max(value) + 1)]}
                       for key, value in labels.items()},
            "sequence_length": {"min": int(length_array.min()), "max": int(length_array.max()),
                                "mean": float(length_array.mean()), "quantiles": np.quantile(length_array, [0.5, 0.9, 0.99]).tolist()},
            "context": {"token_counts_include_context_header": True, "rows_truncated": int((kept < original).sum()),
                        "rows_truncated_by_domain": dict(truncated_domains),
                        "original_tokens": int(original.sum()), "kept_tokens": int(kept.sum()),
                        "retained_token_fraction": float(kept.sum() / original.sum()),
                        "original_length_max": int(original.max()), "kept_length_max": int(kept.max()),
                        "mmlu_rows_truncated": int(truncated_domains["mmlu"])},
            "files": files}


class TokenizedQuestions:
    """Pickle-safe, read-only ragged cache returning native collate-compatible rows."""

    def __init__(self, directory, split):
        self.directory = Path(directory)
        self.split = split
        if not (self.directory / "COMPLETE").exists():
            raise ValueError("Token cache is incomplete")
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        self.info = self.manifest["splits"][split]
        self._arrays = None
        self._metadata_file = None
        self._pid = None

    def __len__(self):
        return self.info["n_questions"]

    @property
    def lengths(self):
        """Read-only per-row token lengths for padding-aware microbatching."""
        self._open()
        return self._arrays["lengths"]

    def _open(self):
        if self._arrays is not None and self._pid == os.getpid():
            return
        if self._metadata_file is not None:
            self._metadata_file.close()
        names = {key: self.directory / value["file"] for key, value in self.info["files"].items()}
        self._arrays = {key: np.load(path, mmap_mode="r") for key, path in names.items()
                        if key not in ("tokens", "metadata")}
        self._arrays["tokens"] = np.memmap(names["tokens"], dtype="<u4", mode="r")
        n = len(self)
        if (len(self._arrays["token_offsets"]) != n + 1 or self._arrays["token_offsets"][0] != 0
                or self._arrays["token_offsets"][-1] != len(self._arrays["tokens"])
                or any(len(self._arrays[key]) != n for key in ("lengths", "slots", "golds", "nopts", "metadata_offsets"))
                or not np.array_equal(np.diff(self._arrays["token_offsets"]), self._arrays["lengths"])):
            raise ValueError("Corrupt ragged token cache indices")
        self._metadata_file = names["metadata"].open("rb")
        self._pid = os.getpid()

    def __getitem__(self, index):
        if not isinstance(index, (int, np.integer)):
            raise TypeError("Question index must be an integer")
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        self._open()
        arrays = self._arrays
        begin, end = map(int, arrays["token_offsets"][index:index + 2])
        self._metadata_file.seek(int(arrays["metadata_offsets"][index]))
        record = json.loads(self._metadata_file.readline())
        record.update(ids=arrays["tokens"][begin:end].tolist(), slots=[int(arrays["slots"][index])],
                      golds=[int(arrays["golds"][index])], nopts=[int(arrays["nopts"][index])])
        if not (record["slots"] == [end - begin - 1] and 0 <= record["golds"][0] < record["nopts"][0]):
            raise ValueError("Corrupt cached slot or gold label")
        return record

    def __getstate__(self):
        return {**self.__dict__, "_arrays": None, "_metadata_file": None, "_pid": None}

    def __del__(self):
        if getattr(self, "_metadata_file", None) is not None:
            self._metadata_file.close()
