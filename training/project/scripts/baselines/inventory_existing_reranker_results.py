#!/usr/bin/env python3
"""Verify and index completed jointRL4 reranking results without rescoring."""
from __future__ import annotations
import argparse
import collections
import datetime as dt
import hashlib
import json
from pathlib import Path

DOMAINS = {"amazon_industrial": 4533, "amazon_games": 6142, "amazon_office": 4866}
RETRIEVERS = ("tiger", "sasrec", "caser", "gru4rec", "hstu", "letter")
METRICS = ("recall_at_5", "ndcg_at_5", "ndcg_at_10")
SFT_SHA = "74e66777775fc1b3c811a7564dc46b6481170b6c3075392576d78d5e473051be"
JOINT_SHA = "94cad9a662e6dd5225d3cde8d85d32f3e25a0bb4e28e464be6538681a9d59014"


def read(path):
    with Path(path).open() as f:
        return json.load(f)


def build(root, out):
    evidence, checked = {}, {}
    def pin(path, expected=None):
        path = Path(path).resolve()
        if path not in checked:
            h = hashlib.sha256()
            with path.open("rb") as f:
                for block in iter(lambda: f.read(8 << 20), b""):
                    h.update(block)
            checked[path] = h.hexdigest()
        if expected is not None and checked[path] != expected:
            raise ValueError(f"Changed sealed evidence: {path}")
        evidence[str(path)] = {"path": str(path), "sha256": checked[path], "bytes": path.stat().st_size}
        return checked[path]

    def verify(directory):
        for location in (directory, directory / "metrics"):
            seal_path = location / "COMPLETE"
            seal = read(seal_path)
            if seal["status"] != "PASS":
                raise ValueError(f"Incomplete result {location}")
            pin(seal_path)
            for filename, expected in seal["files_sha256"].items():
                pin(location / filename, expected)
        metric = read(directory / "metrics/metrics.json")
        if metric["status"] != "PASS":
            raise ValueError(f"Failed metrics {directory}")
        pin(directory / "COMPLETE", metric["evaluation_complete_sha256"])
        return read(directory / "run_config.json"), metric

    run = root / "runs/sidreasoner_joint_rl4_20261021_v2"
    original_report = run / "reports/epoch4/report.md"
    comparison_path = run / "reports/epoch4/comparison.json"
    pin(original_report)
    pin(comparison_path)
    comparison = read(comparison_path)
    if comparison["status"] != "complete" or comparison["epoch"] != 4 or comparison["n_stages"] != comparison["n_planned"]:
        raise ValueError("Original joint report is not complete")
    embedded = {entry["path"]: entry["metrics"] for entry in comparison["results"]}
    expected_ids = {}
    for domain, count in DOMAINS.items():
        p = root / "data/processed/sidreasoner_tiger_20261015" / domain / "test.jsonl"
        pin(p)
        ids = [json.loads(line)["sample_id"] for line in p.open()]
        if len(ids) != count or len(set(ids)) != count:
            raise ValueError("Author test denominator/UID failure")
        expected_ids[domain] = ids
    rows = []
    baseline_by_domain = {}
    for retriever in RETRIEVERS:
        for domain, denominator in DOMAINS.items():
            for variant in ("A", "C"):
                protocol = "tiger_sid" if retriever == "tiger" else "exact_item"
                directory = run / "eval/epoch4" / protocol
                if retriever != "tiger":
                    directory /= retriever
                directory = directory / domain / variant / "test"
                cfg, m = verify(directory)
                if m != embedded[str(directory / "metrics/metrics.json")]:
                    raise ValueError("Existing comparison snapshot differs from its metrics")
                expected_unit = "author_sid_exact_match" if retriever == "tiger" else "exact_catalog_item_id"
                if (m["training_scope"], m["epoch"], m["split"], m["metric_unit"]) != ("joint_three_domains", 4, "test", expected_unit):
                    raise ValueError("Wrong model, epoch, split or metric unit")
                if cfg["adapter"]["files_sha256"]["adapter_model.safetensors"] != JOINT_SHA:
                    raise ValueError("A separate-domain RL model was mixed into the joint panel")
                if m["n_questions"] != denominator or m["overall"]["n_questions"] != denominator:
                    raise ValueError("Partial test result")
                per_queries = [json.loads(line) for line in (directory / "metrics/per_query.jsonl").open()]
                if [x["sample_id"] for x in per_queries] != expected_ids[domain]:
                    raise ValueError("Result does not cover the full original author test UID order")
                baseline_key = "tiger" if retriever == "tiger" else ("sasrec" if retriever == "sasrec" else "retriever")
                baseline = m["overall"]["models"][baseline_key]
                if (retriever, domain) in baseline_by_domain and baseline != baseline_by_domain[retriever, domain]:
                    raise ValueError("Rank-hint modes changed the retrieval baseline")
                baseline_by_domain[retriever, domain] = baseline
                data_path = Path(cfg["data"])
                pin(data_path / "manifest.json", cfg["data_manifest_sha256"])
                pin(data_path / "COMPLETE", cfg["data_complete_sha256"])
                if retriever == "letter" and "sidreasoner_letter_collision_v2_20261020" not in str(data_path):
                    raise ValueError("LETTER result does not use collision-v2 source")
                if retriever != "tiger":
                    ci = m["user_paired_bootstrap"]
                    if ci["resamples"] != 2000 or ci["seed"] != 20261021 or ci["n_users"] != len({x["user_id"] for x in per_queries}):
                        raise ValueError("Unexpected existing paired-bootstrap protocol")
                sft = None
                if retriever == "tiger":
                    sft_dir = Path(m["reference_evaluation"])
                    sc, sm = verify(sft_dir)
                    pin(sft_dir / "COMPLETE", m["reference_evaluation_complete_sha256"])
                    if sc["adapter"]["files_sha256"]["adapter_model.safetensors"] != SFT_SHA:
                        raise ValueError("Reference is not common SFT4375")
                    if sc["data_manifest_sha256"] != cfg["data_manifest_sha256"] or sm["labels_manifest_sha256"] != m["labels_manifest_sha256"]:
                        raise ValueError("SFT comparison does not use exactly the same native cohort")
                    sft_ids = [json.loads(line)["sample_id"] for line in (sft_dir / "metrics/per_query.jsonl").open()]
                    if sft_ids != expected_ids[domain] or sm["n_questions"] != denominator or sm["overall"]["models"]["tiger"] != baseline:
                        raise ValueError("SFT denominator/UID/baseline mismatch")
                    sft = {"status": "COMPLETE", "directory": str(sft_dir), "metrics": sm["overall"]["models"]["decider"]}
                row = {
                    "protocol": protocol, "metric_unit": expected_unit,
                    "retriever": retriever, "implementation_revision": "letter_collision_v2" if retriever == "letter" else None,
                    "domain": domain, "rank_hint_variant": variant,
                    "status": "COMPLETE", "n_questions": denominator,
                    "gt_absent_count": m["overall"]["gt_absent_count"],
                    "pool_unchanged": m["pool_recall_invariant"],
                    "baseline": baseline, "joint_rl4": m["overall"]["models"]["decider"],
                    "sft4375": sft or {"status": "NOT_FOUND_FOR_SAME_EXACT_ITEM_COHORT", "metrics": None, "reason": "Existing transfer evals use old separate-domain RL4 adapters; they are not SFT4375 and are excluded."},
                    "paired_ci_joint_minus_retriever": m.get("user_paired_bootstrap") or {"status": "NOT_PROVIDED_IN_EXISTING_METRICS", "intervals": None},
                    "paired_ci_joint_minus_sft": {"status": "NOT_PROVIDED_IN_EXISTING_METRICS", "intervals": None},
                    "metrics_path": str(directory / "metrics/metrics.json"), "evaluation_directory": str(directory),
                    "adapter_path": cfg["adapter"]["path"], "adapter_sha256": JOINT_SHA,
                    "native_directory": str(data_path),
                    "native_manifest_sha256": cfg["data_manifest_sha256"],
                    "author_test_uid_order_verified": True,
                    "user_cluster_count": len({x["user_id"] for x in per_queries}),
                }
                rows.append(row)
    # Read only existing configs to avoid confusing separate-domain RL4 with SFT.
    search_roots = [root / "runs" / name for name in (
        "sidreasoner_sasrec_tiger_rl_transfer_20261020", "sidreasoner_multi_retriever_transfer_20261020", "sidreasoner_letter_collision_v2_20261020")]
    searched_configs, exact_sft_candidates = [], []
    for search_root in search_roots:
        for path in sorted((search_root / "eval").glob("**/run_config.json")):
            d = read(path)
            searched_configs.append(str(path))
            if d.get("adapter", {}).get("files_sha256", {}).get("adapter_model.safetensors") == SFT_SHA:
                exact_sft_candidates.append(str(path))
    if exact_sft_candidates:
        raise ValueError("Additional SFT exact-item results found; inventory needs explicit same-cohort verification")
    inventory = {
        "schema": "existing_joint_rl4_secondary_results_inventory_v1",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": "COMPLETE_READ_ONLY_INVENTORY_WITH_EXPLICIT_COMPARISON_GAPS",
        "source_training_scope": "joint_three_domains", "epoch": 4, "update": 10360,
        "joint_adapter_sha256": JOINT_SHA, "sft4375_adapter_sha256": SFT_SHA,
        "completion": {"joint_rl4_requested_test_cohorts": 36, "joint_rl4_complete": len(rows), "joint_rl4_incomplete": 0,
                       "retriever_baselines_complete": len(rows), "same_cohort_sft_complete": 6, "same_cohort_sft_not_found": 30,
                       "existing_joint_minus_retriever_user_cluster_ci": sum("intervals" in r["paired_ci_joint_minus_retriever"] and r["paired_ci_joint_minus_retriever"]["intervals"] is not None for r in rows)},
        "domain_test_denominators": DOMAINS, "single_domain_union_questions": sum(DOMAINS.values()),
        "pool_policy": "Natural Top10 unchanged; no GT injection for test; absent GT remains in the full denominator; R@10 invariant under reranking.",
        "panels": {"author_sid_group": "TIGER only; any author SID-group hit earns credit", "actual_item": "SASRec/Caser/GRU4Rec/HSTU/collision-v2 LETTER; exact physical catalog item only"},
        "no_cross_panel_differences_computed": True, "no_new_bootstrap_or_rescoring": True,
        "old_separate_domain_rl_results_excluded": True,
        "existing_report_reused": {"report": str(original_report), "comparison": str(comparison_path), "verified_embedded_metrics_equal_to_original": True},
        "sft_exact_item_search": {"roots": list(map(str, search_roots)), "configs_checked": len(searched_configs), "matching_sft4375_configs": exact_sft_candidates, "limitation": "Not found in these consumed transfer-evaluation roots; no claim that SFT was run on every exact-item pool."},
        "rows": rows, "pinned_evidence": list(evidence.values()),
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "inventory.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n")
    md = ["# 已完成的联合 RL4 候选重排结果核查", "",
          "固定联合三域模型：epoch4 / step10360。36/36 个 A/C 完整 test cohort 已完成并通过原始 seal、预测与 per-query SHA、全量 UID 顺序和 checkpoint 身份核查。三域分母分别 Industrial 4,533、Games 6,142、Office 4,866；每种召回器/模式三域合计 15,541，但下表没有混合计算跨域或跨候选池差值。", "",
          f"既有总报告已核对并引用：[原报告]({original_report})、[原 comparison]({comparison_path})。本页只整理最终轮 baseline/SFT/联合 RL4，原报告不改写。", "",
          "A 给出所有候选排名；C 完全不给排名。测试使用原自然 Top10，不补 GT；GT 不在候选中仍保留在分母。以下每个指标单元格顺序为 **R@5 / NDCG@5 / NDCG@10，全部以百分数表示**。", ""]
    def cell(m):
        return "NA" if m is None else " / ".join(f"{100*m[k]:.4f}" for k in METRICS)
    for panel in ("tiger_sid", "exact_item"):
        md += ["## " + ("Author SID-group：TIGER" if panel == "tiger_sid" else "Actual-item：五种召回器"), "",
               "| 召回器 | 域 | 模式 | 完整 N | baseline R5/N5/N10 (%) | SFT4375 R5/N5/N10 (%) | jointRL4 R5/N5/N10 (%) | GT absent |", "|---|---|---|---:|---|---|---|---:|"]
        for row in rows:
            if row["protocol"] == panel:
                md.append(f"| {row['retriever']} | {row['domain'].removeprefix('amazon_')} | {row['rank_hint_variant']} | {row['n_questions']} | {cell(row['baseline'])} | {cell(row['sft4375']['metrics'])} | {cell(row['joint_rl4'])} | {row['gt_absent_count']} |")
        md.append("")
    md += ["actual-item 的 30 个 SFT 单元格为 NA：已消费的旧 transfer eval 使用的是各域独立 RL4，不是 SFT4375；不能冒充同池 SFT 对照。LETTER 全部绑定 collision-v2 native cache。SID-group 与 actual-item 奖励单位不同，禁止跨 panel 相减。", "",
           "## 已有成组配对区间", "",
           "以下仅照录各 actual-item 完整 test metrics 的 **jointRL4 减召回器 baseline** 的用户聚类配对区间；单位为百分点。每行原设置为 2,000 次重采样、seed20261021、global user_id clustered paired query-weighted bootstrap。未自行重算或混 pool。", "",
           "| 召回器 | 域 | 模式 | 用户簇 | ΔR@5 95% CI (pp) | ΔN@5 95% CI (pp) | ΔN@10 95% CI (pp) |", "|---|---|---|---:|---|---|---|"]
    for row in rows:
        ci = row["paired_ci_joint_minus_retriever"]
        if ci.get("intervals") is not None:
            values = [f"[{100*ci['intervals'][k]['low']:.4f}, {100*ci['intervals'][k]['high']:.4f}]" for k in METRICS]
            md.append(f"| {row['retriever']} | {row['domain'].removeprefix('amazon_')} | {row['rank_hint_variant']} | {ci['n_users']} | " + " | ".join(values) + " |")
    md += ["", "TIGER SID-group 六份既有 metrics 没有排名配对 CI；jointRL4−SFT 的排名配对 CI 也未提供，全部明确 NA，不能据此宣称相对 SFT 显著。", "",
           "完整原始数值、未完成/缺失项、SHA 和每个结果的绝对路径见 [inventory.json](inventory.json)。此整理没有读取任何新 LLM 未完成推理的标签，没有新推理或 GPU 作业，也未改变测试集。", ""]
    (out / "report.md").write_text("\n".join(md))
    complete = {"schema": "existing_joint_rl4_secondary_results_inventory_seal_v1", "status": "PASS", "files_sha256": {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in ("inventory.json", "report.md")}, "n_joint_complete": len(rows)}
    (out / "COMPLETE.json").write_text(json.dumps(complete, indent=2) + "\n")
    print(json.dumps({"out": str(out), "completion": inventory["completion"], "files": complete["files_sha256"]}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--out", type=Path, default=Path("/data3/lyq/usersim_baselines_20261022/runs/secondary_existing_results"))
    a = p.parse_args()
    build(a.root.resolve(), a.out.resolve())
