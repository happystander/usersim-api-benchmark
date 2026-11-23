"""Synthetic semantic fixtures; no model/API calls and no private source paths."""
import gzip
import json
import math
from pathlib import Path
import tempfile
import unittest

from usersim_eval import score as scorer


class ScorerChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.inputs, self.labels, self.predictions = [], [], []

    def tearDown(self):
        self.temp.cleanup()

    def add(self, task, truths, predictions, k, probabilities=None, domain="fixture", values=None, ordered=True):
        for i, (truth, prediction) in enumerate(zip(truths, predictions)):
            key = f"{domain}:{task}:{i}"
            self.inputs.append({"row_uid": key, "domain": domain, "task": task,
                                "options": [str(c) for c in range(k)], "option_values": values if values is not None else list(range(k)),
                                "ordered": ordered, "user_hash": str(i)})
            self.labels.append({"row_uid": key, "label_index": truth, "n_options": k})
            row = {"row_uid": key, "domain": domain, "task": task,
                   "prediction_index": prediction, "invalid": prediction is None, "model_id": "fixture-model"}
            if probabilities is not None and probabilities[i] is not None:
                row.update(probabilities=probabilities[i], probability_source="native_probability_api")
            self.predictions.append(row)

    def save(self, compressed=False):
        paths = [self.directory / (name + (".gz" if compressed else "")) for name in ("inputs.jsonl", "labels.jsonl", "predictions.jsonl")]
        for path, records in zip(paths, (self.inputs, self.labels, self.predictions)):
            content = "".join(json.dumps(row) + "\n" for row in records)
            if compressed:
                with gzip.open(path, "wt", encoding="utf-8") as handle:
                    handle.write(content)
            else:
                path.write_text(content, encoding="utf-8")
        return paths

    def run_score(self, compressed=False, expected_hashes=None):
        inputs, labels, predictions = self.save(compressed)
        return scorer.score_files(inputs, labels, [predictions], expected_hashes=expected_hashes)

    def test_invalid_denominator_task_equal_macro_and_micro(self):
        self.add("binary", [0, 1, 1, 0], [0, 1, None, 1], 2)
        self.add("sixclass", list(range(6)), [0, 1, 2, 3, 4, None], 6)
        result = self.run_score()
        binary = result["tasks"]["fixture__binary"]
        domain = result["domains"]["fixture"]
        self.assertEqual(result["n_questions"], 10)
        self.assertAlmostEqual(domain["accuracy"], .7)
        self.assertAlmostEqual(domain["task_mean_macro_f1"], 17 / 24)
        self.assertAlmostEqual(domain["micro_f1"], 14 / 18)
        self.assertEqual(binary["confusion_matrix"], [[1, 1], [0, 1]])
        self.assertEqual(binary["invalid_by_true_class"], [0, 1])
        self.assertAlmostEqual(binary["macro_f1"], 7 / 12)
        self.assertAlmostEqual(binary["micro_f1"], 4 / 7)
        self.assertEqual(binary["per_class"][1]["false_negative"], 1)
        self.assertIsNone(binary["hard_pearson"])
        self.assertEqual(binary["hard_valid_only"]["n_questions"], 3)
        self.assertIsNotNone(binary["hard_valid_only"]["pearson"])

    def test_declared_absent_classes_count_in_macro(self):
        self.add("three", [0, 0], [0, 0], 3)
        task = self.run_score()["tasks"]["fixture__three"]
        self.assertAlmostEqual(task["macro_f1"], 1 / 3)
        self.assertEqual(len(task["per_class"]), 3)
        self.assertIsNone(task["balanced_accuracy"])
        self.assertIsNone(task["hard_pearson"])

    def test_hard_and_expected_are_distinct_not_faked(self):
        self.add("binary", [0, 1], [0, 0], 2, [[.8, .2], [.3, .7]], ordered=False)
        task = self.run_score()["tasks"]["fixture__binary"]
        self.assertIsNone(task["hard_pearson"])
        self.assertAlmostEqual(task["expected_pearson"], 1)
        self.assertAlmostEqual(task["expected_spearman"], 1)
        self.assertAlmostEqual(task["brier_multiclass_sum"], .13)
        self.assertAlmostEqual(task["nll"], (-math.log(.8) - math.log(.7)) / 2)
        self.assertAlmostEqual(task["auc"], 1)
        self.assertIsNone(task["rps"])

    def test_no_probability_and_partial_probability_main_metrics_na(self):
        self.add("rating", [0, 1, 2], [0, 1, 2], 3, [[.8, .1, .1], None, None])
        task = self.run_score()["tasks"]["fixture__rating"]
        self.assertEqual(task["probability_coverage"], 1)
        self.assertIsNone(task["nll"])
        self.assertIsNone(task["brier_multiclass_sum"])
        self.assertIsNone(task["expected_pearson"])
        self.assertAlmostEqual(task["hard_pearson"], 1)
        self.assertAlmostEqual(task["hard_spearman"], 1)

    def test_rps_brier_use_actual_k_and_original_values(self):
        self.add("rating", [1], [1], 3, [[.2, .5, .3]], values=[1, 2, 3])
        task = self.run_score()["tasks"]["fixture__rating"]
        self.assertAlmostEqual(task["rps"], .065)
        self.assertAlmostEqual(task["brier_multiclass_sum"], .38)
        self.assertAlmostEqual(task["expected_mae"], .1)
        self.assertEqual(task["hard_mae"], 0)

    def test_zero_probability_floor_and_native_underflow(self):
        self.add("binary", [1], [0], 2, [[1, 0]])
        task = self.run_score()["tasks"]["fixture__binary"]
        self.assertAlmostEqual(task["nll"], -math.log(1e-15))
        self.assertEqual(task["nll_floor_clipped_count"], 1)
        self.assertEqual(task["gt_zero_probability_count"], 1)
        self.predictions[0]["log_probabilities"] = [0, -1000]
        task = self.run_score()["tasks"]["fixture__binary"]
        self.assertEqual(task["nll"], 1000)
        self.assertEqual(task["native_logp_count"], 1)
        self.assertEqual(task["nll_floor_clipped_count"], 0)

    def test_correlations_ties_constant_and_empty(self):
        self.assertEqual(scorer.ranks([3, 1, 1, 4]), [2, .5, .5, 3])
        self.assertAlmostEqual(scorer.spearman([1, 1, 3], [4, 4, 1]), -1)
        self.assertIsNone(scorer.pearson([1, 1], [0, 1]))
        self.assertIsNone(scorer.spearman([], []))
        self.assertAlmostEqual(scorer.binary_auc([0, 1, 0, 1], [.1, .5, .5, .9]), .875)
        self.assertIsNone(scorer.binary_auc([0, 0], [.1, .9]))

    def test_binary_hard_phi_equals_mcc(self):
        self.add("click", [0, 0, 1, 1], [0, 1, 1, 1], 2, ordered=False)
        task = self.run_score()["tasks"]["fixture__click"]
        self.assertAlmostEqual(task["mcc"], 1 / math.sqrt(3))
        self.assertAlmostEqual(task["hard_pearson"], task["mcc"])
        self.assertAlmostEqual(task["hard_spearman"], task["mcc"])
        self.assertAlmostEqual(task["positive_f1"], .8)

    def test_no_pooled_multi_action_correlation(self):
        self.add("click", [0, 1], [0, 1], 2, domain="tenrec", ordered=False)
        self.add("like", [0, 1], [1, 0], 2, domain="tenrec", ordered=False)
        result = self.run_score()
        self.assertIsNone(result["domains"]["tenrec"]["hard_pearson"])
        self.assertAlmostEqual(result["tasks"]["tenrec__click"]["hard_pearson"], 1)
        self.assertAlmostEqual(result["tasks"]["tenrec__like"]["hard_pearson"], -1)

    def test_kuairec_sixclass_interpretation(self):
        self.add("watch_ratio", list(range(6)), list(range(6)), 6, domain="kuairec")
        task = self.run_score()["tasks"]["kuairec__watch_ratio"]
        self.assertEqual(task["accuracy"], 1)
        self.assertIn("not continuous", task["value_interpretation"])
        self.assertEqual(task["numeric_scale"], list(range(6)))

    def test_gzip_and_source_hashes(self):
        self.add("binary", [0, 1], [0, 1], 2)
        paths = self.save(True)
        expected = {"inputs": scorer.sha(paths[0]), "labels": scorer.sha(paths[1])}
        result = scorer.score(*paths[:2], [paths[2]], expected_hashes=expected)
        self.assertEqual(result["n_questions"], 2)
        self.assertEqual(result["sources_sha256"]["inputs"], expected["inputs"])
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            scorer.score(*paths[:2], [paths[2]], expected_hashes={"labels": "0" * 64})

    def test_optional_visible_input_hash_must_match(self):
        self.add("binary", [0], [0], 2)
        self.inputs[0]["input_sha256"] = "a" * 64
        self.predictions[0]["input_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "Visible-input SHA256 mismatch"):
            self.run_score()
        self.predictions[0]["input_sha256"] = "a" * 64
        self.assertEqual(self.run_score()["n_questions"], 1)

    def test_missing_extra_duplicate_and_label_coverage_fail(self):
        self.add("binary", [0, 1], [0, 1], 2)
        original = list(self.predictions)
        self.predictions.pop()
        with self.assertRaisesRegex(ValueError, "Exact coverage"):
            self.run_score()
        self.predictions = original + [dict(original[0], row_uid="extra")]
        with self.assertRaisesRegex(ValueError, "Exact coverage"):
            self.run_score()
        self.predictions = original + [original[0]]
        with self.assertRaisesRegex(ValueError, "Duplicate UID"):
            self.run_score()
        self.predictions = original
        self.labels.pop()
        with self.assertRaisesRegex(ValueError, "sidecar UIDs differ"):
            self.run_score()

    def test_cross_shard_duplicate_and_mixed_model_fail(self):
        self.add("binary", [0, 1], [0, 1], 2)
        paths = self.save()
        other = self.directory / "other.jsonl"
        other.write_text(json.dumps(self.predictions[0]) + "\n")
        with self.assertRaisesRegex(ValueError, "Repeated prediction"):
            scorer.score(*paths[:2], [paths[2], other])
        self.predictions[1]["model_id"] = "other-model"
        with self.assertRaisesRegex(ValueError, "Mixed model"):
            self.run_score()

    def test_same_basename_shards_are_supported_without_path_disclosure(self):
        self.add("binary", [0, 1], [0, 1], 2)
        inputs, labels, _ = self.save()
        shards = []
        for i, row in enumerate(self.predictions):
            shard = self.directory / str(i) / "predictions.jsonl"
            shard.parent.mkdir()
            shard.write_text(json.dumps(row) + "\n")
            shards.append(shard)
        result = scorer.score(inputs, labels, shards)
        self.assertEqual(set(result["sources_sha256"]["predictions"]), {"0:predictions.jsonl", "1:predictions.jsonl"})

    def test_domain_task_semantics_and_bad_indices_fail(self):
        self.add("binary", [0, 1], [0, 1], 2)
        self.predictions[0]["domain"] = "wrong"
        with self.assertRaisesRegex(ValueError, "domain mismatch"):
            self.run_score()
        self.predictions[0]["domain"] = "fixture"
        self.predictions[0]["prediction_index"] = True
        with self.assertRaisesRegex(ValueError, "Bad zero-based"):
            self.run_score()
        self.predictions[0]["prediction_index"] = 0
        self.inputs[1]["options"] = ["different", "Yes"]
        with self.assertRaisesRegex(ValueError, "distinct task semantics"):
            self.run_score()

    def test_invalid_choice_and_parse_validity_conflicts_fail(self):
        self.add("binary", [0, 1], [0, None], 2)
        self.predictions[1]["prediction_index"] = 1
        with self.assertRaisesRegex(ValueError, "Invalid row must have null"):
            self.run_score()
        self.predictions[1]["prediction_index"] = None
        self.predictions[1]["parse_valid"] = True
        with self.assertRaisesRegex(ValueError, "Conflicting parse"):
            self.run_score()

    def test_fake_or_malformed_probabilities_fail_closed(self):
        self.add("binary", [0], [0], 2, [[.8, .2]])
        self.predictions[0]["probability_source"] = "model_self_report"
        with self.assertRaisesRegex(ValueError, "Genuine probability_source"):
            self.run_score()
        self.predictions[0]["probability_source"] = "native_probability_api"
        self.predictions[0]["probabilities"] = [.8, .3]
        with self.assertRaisesRegex(ValueError, "Unnormalized"):
            self.run_score()
        self.predictions[0]["probabilities"] = [float("nan"), .2]
        with self.assertRaisesRegex(ValueError, "Invalid probability vector"):
            self.run_score()
        self.predictions[0]["probabilities"] = [.8, .2]
        self.predictions[0]["log_probabilities"] = [math.log(.2), math.log(.8)]
        with self.assertRaisesRegex(ValueError, "identity failed"):
            self.run_score()

    def test_gt_access_and_infrastructure_failures_are_not_model_answers(self):
        self.add("binary", [0], [None], 2)
        self.predictions[0]["test_labels_read"] = True
        with self.assertRaisesRegex(ValueError, "test label access"):
            self.run_score()
        self.predictions[0]["test_labels_read"] = False
        self.predictions[0]["infrastructure_error"] = True
        with self.assertRaisesRegex(ValueError, "Infrastructure/API error"):
            self.run_score()

    def test_all_invalid_stays_in_denominator(self):
        self.add("binary", [0, 1], [None, None], 2)
        task = self.run_score()["tasks"]["fixture__binary"]
        self.assertEqual(task["accuracy"], 0)
        self.assertEqual(task["macro_f1"], 0)
        self.assertEqual(task["micro_f1"], 0)
        self.assertEqual(task["hard_valid_only"]["n_questions"], 0)
        self.assertIsNone(task["hard_pearson"])

    def test_same_cohort_reference_comparison_and_semantic_gate(self):
        self.add("binary", [0, 1], [0, 1], 2)
        result = self.run_score()
        references = {"cohort_semantics_sha256": result["cohort_semantics_sha256"],
                      "n_questions": result["n_questions"],
                      "models": {"baseline": {"domains": result["domains"], "tasks": result["tasks"]}}}
        compared = scorer.compare_references(result, references)
        self.assertTrue(all(row["delta"] in (0, None) for row in compared["rows"]))
        self.assertTrue(any(row["metric"] == "hard_pearson" and row["delta"] == 0 for row in compared["rows"]))
        self.labels[0]["label_index"] = 1
        changed = self.run_score()
        self.assertNotEqual(changed["cohort_semantics_sha256"], result["cohort_semantics_sha256"])
        with self.assertRaisesRegex(ValueError, "cohort/GT/option semantics"):
            scorer.compare_references(changed, references)

    def test_reports_cli_and_no_overwrite(self):
        self.add("rating", [0, 1, 2], [0, 1, 2], 3, values=[1, 2, 3])
        inputs, labels, predictions = self.save()
        out = self.directory / "scores.json"
        scorer.main(["--inputs", str(inputs), "--labels", str(labels), "--predictions", str(predictions), "--out", str(out)])
        for suffix in (".json", ".domains.csv", ".tasks.csv", ".per_class.csv", ".md"):
            self.assertTrue((self.directory / ("scores" + suffix)).exists())
        result = json.loads(out.read_text())
        self.assertEqual(result["status"], "PASS")
        self.assertIn("H Pearson / Spearman", out.with_suffix(".md").read_text())
        with self.assertRaisesRegex(ValueError, "overwrite"):
            scorer.write_reports(result, out)


if __name__ == "__main__":
    unittest.main()
