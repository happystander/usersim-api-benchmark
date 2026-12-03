"""Transactional append for a data3 report, preserving the canonical report bytes.

Uses the existing canonical lock and consolidation format. Only the additional
source and transaction state may live outside the repository. Existing sources
and append records remain exact prefixes of their corresponding metadata lists.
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
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from append_mixed_experiment_report import (atomic, digest, digest_bytes, read,
    render, require, verify_evidence, verify_metadata)


def append_report(source, anchor, title, evidence, state_directory, *, root, allowed_base):
    root, source, state, allowed = (Path(x).resolve() for x in
                                  (root, source, state_directory, allowed_base))
    require(source.is_relative_to(allowed) and state.is_relative_to(allowed),
            'New report and transaction state must reside in the declared data directory')
    require(re.fullmatch(r'[a-z0-9_-]+', anchor), 'Invalid anchor')
    canonical = root/'exp_res.md'; meta_path = root/'results/exp_res_consolidation.json'
    require(source.is_file() and source != canonical, 'Separate report is required')
    evidence = {str(Path(p).resolve()): sha for p, sha in evidence.items()}
    evidence[str(source)] = digest(source); verify_evidence(evidence)
    state.mkdir(parents=True, exist_ok=True)
    plan_path, appendix_path = state/'plan.json', state/'appendix.md'
    backup_path, proof_path = state/'previous_metadata.json', state/'audit.json'
    with (root/'results/exp_res_append.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        content = canonical.read_bytes(); meta_bytes = meta_path.read_bytes()
        metadata = json.loads(meta_bytes)
        existing = [r for r in metadata.get('appends', []) if r.get('anchor') == anchor]
        if existing:
            verify_metadata(metadata, content, canonical)
            require(len(existing) == 1, 'Duplicate anchor in metadata'); r = existing[0]
            require(r['source_report_sha256'] == digest(source)
                and r['evidence_sha256'] == evidence
                and digest_bytes(content[:r['append_start_byte']]) == r['prior_output_sha256']
                and digest_bytes(content[r['append_start_byte']:r['append_end_byte']]) == r['append_sha256']
                and content.count(f'<a id="{anchor}"></a>'.encode()) == 1,
                'Existing report appendix changed')
            # Do not rewrite a valid completed proof on an idempotent invocation.
            if proof_path.exists(): return read(proof_path)
            proof = {'status':'PASS', 'anchor':anchor, 'already_appended':True,
                'prior_document_preserved_as_exact_prefix':True,
                'source_report_sha256':digest(source), 'evidence_sha256':evidence,
                'output_sha256':digest_bytes(content)}
            atomic(proof_path, proof); return proof
        if plan_path.exists():
            plan = read(plan_path); appendix = appendix_path.read_bytes(); start = plan['prior_output_bytes']
            require(plan['anchor'] == anchor and plan['evidence_sha256'] == evidence,
                    'Interrupted append has different evidence')
            require(digest_bytes(appendix) == plan['append_sha256'] and len(content) >= start
                and digest_bytes(content[:start]) == plan['prior_output_sha256']
                and len(content) <= start+len(appendix) and content[start:] == appendix[:len(content)-start],
                'Interrupted canonical append is not an exact prefix')
            planned_meta = (json.dumps(plan['new_metadata'], ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()
            require(digest_bytes(meta_bytes) in (plan['prior_metadata_sha256'], digest_bytes(planned_meta)),
                    'Consolidation metadata changed during append recovery')
        else:
            verify_metadata(metadata, content, canonical)
            require(f'<a id="{anchor}"></a>'.encode() not in content, 'Untracked existing anchor')
            require(not backup_path.exists() and not appendix_path.exists(), 'Untracked transaction artifacts')
            appendix, body, rebased = render(source, root, title, anchor); final = content+appendix
            when = datetime.now().astimezone().isoformat()
            entry = {'path':os.path.relpath(source, root), 'source_sha256':digest(source),
                'source_bytes':source.stat().st_size, 'anchor':anchor,
                'table_rows':sum(s.lstrip().startswith('|') for s in body.splitlines()),
                'body_sha256':digest_bytes(body.encode()), 'body_lines':len(body.splitlines()), 'appended_at':when}
            record = {'anchor':anchor, 'added_at':when, 'prior_output_sha256':digest_bytes(content),
                'prior_document_preserved_as_exact_prefix':True, 'prior_output_bytes':len(content),
                'prior_n_sources':metadata['n_sources'], 'source_report_sha256':digest(source),
                'append_start_line':len(content.decode().splitlines())+1,
                'append_start_byte':len(content), 'append_end_byte':len(final),
                'append_sha256':digest_bytes(appendix), 'evidence_sha256':evidence}
            updated = copy.deepcopy(metadata); updated['sources'].append(entry)
            updated.setdefault('appends', []).append(record)
            updated.update(updated_at=when, output_sha256=digest_bytes(final), output_bytes=len(final),
                output_lines=len(final.decode().splitlines()), n_sources=len(updated['sources']),
                source_table_rows=metadata['source_table_rows']+entry['table_rows'])
            updated.setdefault('rebased_links', []).extend(rebased)
            updated['local_links_checked'] = metadata.get('local_links_checked',0)+len(rebased)+1
            plan = {'anchor':anchor, 'prior_output_sha256':digest_bytes(content),
                'prior_output_bytes':len(content), 'prior_metadata_sha256':digest_bytes(meta_bytes),
                'append_sha256':digest_bytes(appendix), 'evidence_sha256':evidence, 'new_metadata':updated}
            for path, payload in ((backup_path,meta_bytes),(appendix_path,appendix)):
                with path.open('xb') as h: h.write(payload); h.flush(); os.fsync(h.fileno())
            atomic(plan_path, plan)
        verify_evidence(evidence)
        remaining = appendix[len(content)-plan['prior_output_bytes']:]
        with canonical.open('ab', buffering=0) as h:
            require(os.fstat(h.fileno()).st_size == len(content), 'Canonical size changed')
            while remaining:
                n = h.write(remaining); require(n and n > 0, 'Append made no progress'); remaining = remaining[n:]
            os.fsync(h.fileno())
        final = canonical.read_bytes(); previous = read(backup_path); updated = plan['new_metadata']
        require(digest_bytes(final[:plan['prior_output_bytes']]) == plan['prior_output_sha256']
            and digest_bytes(final) == updated['output_sha256'], 'Historical bytes or appendix changed')
        require(updated['sources'][:-1] == previous['sources']
            and updated['appends'][:-1] == previous.get('appends', []), 'Historical metadata would be lost')
        atomic(meta_path, updated); verify_metadata(read(meta_path), final, canonical)
        proof = {'status':'PASS', 'anchor':anchor, 'already_appended':False,
            'prior_document_preserved_as_exact_prefix':True, 'source_report_sha256':digest(source),
            'evidence_sha256':evidence, 'output_sha256':digest_bytes(final)}
        atomic(proof_path, proof); return proof
