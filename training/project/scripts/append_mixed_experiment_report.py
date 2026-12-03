#!/usr/bin/env python3
"""Append one immutable audited report while preserving every historical byte.

Shared by the new teacher baseline and each mixed-training checkpoint. No old
report or frozen Qwen appender is changed. An interrupted append is resumable.
"""
from __future__ import annotations

import copy
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def digest(path):
    return digest_bytes(Path(path).read_bytes())


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n"); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def verify_metadata(metadata, content, canonical):
    require(metadata.get("status") == "PASS" and Path(metadata["output"]).resolve() == canonical
            and metadata["output_sha256"] == digest_bytes(content) and metadata["output_bytes"] == len(content)
            and metadata["output_lines"] == len(content.decode("utf-8").splitlines()),
            "Canonical report and consolidation metadata do not match")
    require(metadata["n_sources"] == len(metadata["sources"])
            and metadata["source_table_rows"] == sum(s["table_rows"] for s in metadata["sources"])
            and metadata["source_tables_preserved"] is True, "Historical source metadata is inconsistent")


def verify_evidence(evidence):
    require(bool(evidence), "An immutable report requires sealed evidence")
    for name, expected in evidence.items():
        require(Path(name).is_file() and digest(name) == expected, "Report evidence changed: " + name)


def render(source, root, title, anchor):
    original = source.read_text()
    rebased = []
    def link(match):
        destination = match[2]
        parsed = urlsplit(destination)
        if parsed.scheme or parsed.netloc or destination.startswith("#"):
            return match[0]
        path = (source.parent / parsed.path).resolve()
        require(path.is_file() or path.is_dir(), "Report links to a missing local artifact")
        target = os.path.relpath(path, root)
        if parsed.fragment:
            target += "#" + parsed.fragment
        rebased.append({"source": os.path.relpath(source, root), "before": destination, "after": target})
        return match[1] + "(" + target + ")"
    body = re.sub(r"(!?\[[^\]]*\])\(([^\s)]+)\)", link, original)
    # Preserve every table row, demoting only the document's headings.
    body = "\n".join(("##" + line if line.startswith("#") else line) for line in body.splitlines()) + "\n"
    appendix = f'\n\n---\n\n<a id="{anchor}"></a>\n\n## {title}\n\n' + body
    appendix += f"\n来源：[{source.name}]({os.path.relpath(source, root)})；SHA256：`{digest(source)}`。\n"
    return appendix.encode("utf-8"), body, rebased


def append_immutable_report(source, anchor, title, evidence, state_directory, *, root=ROOT):
    root, source, state_directory = map(lambda p: Path(p).resolve(), (root, source, state_directory))
    canonical, metadata_path = root / "exp_res.md", root / "results/exp_res_consolidation.json"
    require(re.fullmatch(r"[a-z0-9_-]+", anchor) is not None, "Invalid report anchor")
    require(root in source.parents and source != canonical, "Source must be a separate report inside this project")
    require(root in state_directory.parents, "Append transaction state must belong to this project")
    require(source.is_file(), "Report is not complete")
    evidence = {str(Path(path).resolve()): value for path, value in evidence.items()}
    evidence[str(source)] = digest(source)
    verify_evidence(evidence)
    state_directory.mkdir(parents=True, exist_ok=True)
    plan_path, appendix_path = state_directory / "plan.json", state_directory / "appendix.md"
    backup_path, proof_path = state_directory / "previous_metadata.json", state_directory / "audit.json"
    with (root / "results/exp_res_append.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        content, metadata_bytes = canonical.read_bytes(), metadata_path.read_bytes()
        metadata = json.loads(metadata_bytes)
        existing = [item for item in metadata.get("appends", []) if item.get("anchor") == anchor]
        if existing:
            verify_metadata(metadata, content, canonical)
            require(len(existing) == 1, "Duplicate canonical report anchor")
            record = existing[0]
            require(record["source_report_sha256"] == digest(source)
                    and digest_bytes(content[:record["append_start_byte"]]) == record["prior_output_sha256"]
                    and digest_bytes(content[record["append_start_byte"]:record["append_end_byte"]]) == record["append_sha256"],
                    "Existing canonical report entry changed")
            require(content.count(f'<a id="{anchor}"></a>'.encode()) == 1, "Duplicate report section")
            proof = {"status": "PASS", "anchor": anchor, "already_appended": True,
                     "output_sha256": digest_bytes(content), "prior_document_preserved_as_exact_prefix": True,
                     "source_report_sha256": digest(source), "evidence_sha256": evidence}
            atomic(proof_path, proof)
            return proof
        if plan_path.exists():
            plan, appendix = read(plan_path), appendix_path.read_bytes()
            require(plan["anchor"] == anchor and plan["evidence_sha256"] == evidence,
                    "Interrupted append has different source/evidence")
            require(digest_bytes(appendix) == plan["append_sha256"], "Interrupted append bytes changed")
            start = plan["prior_output_bytes"]
            require(len(content) >= start and digest_bytes(content[:start]) == plan["prior_output_sha256"]
                    and len(content) <= start + len(appendix)
                    and content[start:] == appendix[:len(content) - start], "Interrupted append is not an exact prefix")
            require(digest_bytes(metadata_bytes) in (plan["prior_metadata_sha256"],
                    digest_bytes((json.dumps(plan["new_metadata"], ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())),
                    "Consolidation metadata changed during interrupted append")
        else:
            verify_metadata(metadata, content, canonical)
            require(f'<a id="{anchor}"></a>'.encode() not in content, "Untracked report anchor exists")
            require(not appendix_path.exists() and not backup_path.exists(), "Untracked append transaction artifacts")
            appendix, body, rebased = render(source, root, title, anchor)
            final = content + appendix
            when = datetime.now().astimezone().isoformat()
            entry = {"path": os.path.relpath(source, root), "source_sha256": digest(source),
                     "source_bytes": source.stat().st_size, "anchor": anchor,
                     "table_rows": sum(line.lstrip().startswith("|") for line in body.splitlines()),
                     "body_sha256": digest_bytes(body.encode()), "body_lines": len(body.splitlines()), "appended_at": when}
            record = {"anchor": anchor, "added_at": when, "prior_output_sha256": digest_bytes(content),
                      "prior_document_preserved_as_exact_prefix": True, "prior_output_bytes": len(content),
                      "prior_n_sources": metadata["n_sources"], "source_report_sha256": digest(source),
                      "append_start_line": len(content.decode().splitlines()) + 1,
                      "append_start_byte": len(content), "append_end_byte": len(final),
                      "append_sha256": digest_bytes(appendix), "evidence_sha256": evidence}
            updated = copy.deepcopy(metadata)
            updated["sources"].append(entry); updated.setdefault("appends", []).append(record)
            updated.update(updated_at=when, output_sha256=digest_bytes(final), output_bytes=len(final),
                           output_lines=len(final.decode().splitlines()), n_sources=len(updated["sources"]),
                           source_table_rows=metadata["source_table_rows"] + entry["table_rows"])
            updated.setdefault("rebased_links", []).extend(rebased)
            updated["local_links_checked"] = metadata.get("local_links_checked", 0) + len(rebased) + 1
            plan = {"anchor": anchor, "prior_output_sha256": digest_bytes(content), "prior_output_bytes": len(content),
                    "prior_metadata_sha256": digest_bytes(metadata_bytes), "append_sha256": digest_bytes(appendix),
                    "evidence_sha256": evidence, "new_metadata": updated}
            with backup_path.open("xb") as handle:
                handle.write(metadata_bytes); handle.flush(); os.fsync(handle.fileno())
            with appendix_path.open("xb") as handle:
                handle.write(appendix); handle.flush(); os.fsync(handle.fileno())
            atomic(plan_path, plan)
        verify_evidence(evidence)
        remaining = appendix[len(content) - plan["prior_output_bytes"]:]
        with canonical.open("ab", buffering=0) as handle:
            require(os.fstat(handle.fileno()).st_size == len(content), "Canonical report changed during append")
            while remaining:
                written = handle.write(remaining)
                require(written is not None and written > 0, "Append write made no progress")
                remaining = remaining[written:]
            os.fsync(handle.fileno())
        final = canonical.read_bytes()
        require(digest_bytes(final[:plan["prior_output_bytes"]]) == plan["prior_output_sha256"]
                and digest_bytes(final) == plan["new_metadata"]["output_sha256"], "Historical bytes or planned append changed")
        previous, updated = read(backup_path), plan["new_metadata"]
        require(updated["sources"][:-1] == previous["sources"]
                and updated["appends"][:-1] == previous.get("appends", []), "Historical sources would be lost")
        atomic(metadata_path, updated)
        verify_metadata(read(metadata_path), final, canonical)
        proof = {"status": "PASS", "anchor": anchor, "already_appended": False,
                 "prior_document_preserved_as_exact_prefix": True, "output_sha256": digest_bytes(final),
                 "source_report_sha256": digest(source), "evidence_sha256": evidence}
        atomic(proof_path, proof)
        return proof
