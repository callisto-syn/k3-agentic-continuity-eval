from __future__ import annotations

import copy
import json
from pathlib import Path
import unittest

from jsonschema import Draft202012Validator, FormatChecker

from contract import (
    COMPARISON_SCHEMA,
    HISTORY_SCHEMA,
    RUN_SCHEMA,
    digest_bytes,
    load_receipt,
    ordered_events_digest,
    validate_comparison,
    validate_history_manifest,
    validate_run,
)


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def load_example(name: str) -> dict:
    return json.loads((EXAMPLES / name).read_text())


class ContractExamplesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fresh, self.fresh_bytes = load_receipt(EXAMPLES / "fresh-green.json")
        self.fork, self.fork_bytes = load_receipt(
            EXAMPLES / "plaintext-fork-green.json"
        )
        self.source, self.source_bytes = load_receipt(
            EXAMPLES / "plaintext-source-manifest.json"
        )

    def test_run_examples_validate(self) -> None:
        validate_run(self.fresh)
        validate_run(load_example("fresh-red.json"))
        validate_run(load_example("opaque-denied.json"))
        validate_run(
            self.fork,
            prerequisite_bytes=self.fresh_bytes,
            history_source_bytes=self.source_bytes,
        )

    def test_comparison_example_binds_exact_receipts(self) -> None:
        validate_comparison(
            load_example("comparison.json"),
            baseline_bytes=self.fresh_bytes,
            candidate_bytes=self.fork_bytes,
            history_source_bytes=self.source_bytes,
        )

    def test_fresh_mode_cannot_claim_parent(self) -> None:
        receipt = copy.deepcopy(self.fresh)
        receipt["thread"]["parent_id_sha256"] = "9" * 64
        with self.assertRaises(Exception):
            validate_run(receipt)

    def test_opaque_mode_is_denial_only(self) -> None:
        receipt = load_example("opaque-denied.json")
        validate_run(receipt)
        with self.assertRaisesRegex(ValueError, "cannot consume plaintext"):
            validate_run(
                receipt,
                prerequisite_bytes=self.fresh_bytes,
                history_source_bytes=self.source_bytes,
            )

    def test_red_receipt_cannot_claim_completed(self) -> None:
        receipt = load_example("fresh-red.json")
        receipt["outcome"]["stop_reason"] = "completed"
        with self.assertRaises(Exception):
            validate_run(receipt)

    def test_green_requires_observed_runtime(self) -> None:
        receipt = copy.deepcopy(self.fresh)
        receipt["reported_runtime"]["source"] = "configured_profile"
        receipt["reported_runtime"].pop("provider_request_id_sha256")
        with self.assertRaises(Exception):
            validate_run(receipt)

    def test_green_requires_all_mechanical_checks(self) -> None:
        receipt = copy.deepcopy(self.fresh)
        receipt["checks"] = [
            check
            for check in receipt["checks"]
            if check["name"] != "dynamic_tool_call"
        ]
        with self.assertRaisesRegex(ValueError, "each declared gate"):
            validate_run(receipt)

    def test_green_requires_observed_event_topology(self) -> None:
        receipt = copy.deepcopy(self.fresh)
        receipt["transcript"]["events"] = []
        receipt["transcript"]["event_count"] = 0
        receipt["transcript"]["ordered_events_sha256"] = (
            "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945"
        )
        receipt["lifecycle"]["source_event_count"] = 0
        receipt["lifecycle"]["source_event_sha256"] = []
        with self.assertRaisesRegex(ValueError, "no observed execution events"):
            validate_run(receipt)

        receipt = copy.deepcopy(self.fresh)
        receipt["transcript"]["events"] = receipt["transcript"]["events"][:1]
        receipt["transcript"]["event_count"] = 1
        receipt["transcript"]["ordered_events_sha256"] = ordered_events_digest(
            receipt["transcript"]["events"]
        )
        receipt["lifecycle"]["source_event_count"] = 1
        receipt["lifecycle"]["source_event_sha256"] = receipt["lifecycle"][
            "source_event_sha256"
        ][:1]
        with self.assertRaisesRegex(ValueError, "unexpected event topology"):
            validate_run(receipt)

    def test_pass_evidence_cannot_be_missing(self) -> None:
        receipt = copy.deepcopy(self.fresh)
        receipt["checks"][3]["evidence"].pop("sha256")
        receipt["checks"][3]["evidence"].pop("bytes")
        with self.assertRaisesRegex(ValueError, "nonce gate"):
            validate_run(receipt)

        receipt = copy.deepcopy(self.fresh)
        receipt["checks"][2]["evidence"].pop("source_event_sha256")
        with self.assertRaisesRegex(ValueError, "source-event"):
            validate_run(receipt)

        receipt = copy.deepcopy(self.fresh)
        receipt["checks"][2]["evidence"]["source_event_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "unobserved source event"):
            validate_run(receipt)

        receipt = copy.deepcopy(self.fresh)
        receipt["lifecycle"]["source_event_count"] += 1
        with self.assertRaisesRegex(ValueError, "does not match"):
            validate_run(receipt)

    def test_fresh_tool_roundtrip_is_exact_and_ordered(self) -> None:
        receipt = copy.deepcopy(self.fresh)
        receipt["transcript"]["events"][1].pop("tool_name")
        receipt["transcript"]["ordered_events_sha256"] = ordered_events_digest(
            receipt["transcript"]["events"]
        )
        with self.assertRaises(Exception):
            validate_run(receipt)

        receipt = copy.deepcopy(self.fresh)
        receipt["transcript"]["events"][1], receipt["transcript"]["events"][2] = (
            receipt["transcript"]["events"][2],
            receipt["transcript"]["events"][1],
        )
        for seq, event in enumerate(receipt["transcript"]["events"]):
            event["seq"] = seq
        receipt["transcript"]["ordered_events_sha256"] = ordered_events_digest(
            receipt["transcript"]["events"]
        )
        with self.assertRaisesRegex(ValueError, "unexpected event topology"):
            validate_run(receipt)

        receipt = copy.deepcopy(self.fresh)
        receipt["transcript"]["events"][1].pop("call_id_sha256")
        receipt["transcript"]["ordered_events_sha256"] = ordered_events_digest(
            receipt["transcript"]["events"]
        )
        with self.assertRaises(Exception):
            validate_run(receipt)

        receipt = copy.deepcopy(self.fresh)
        receipt["transcript"]["events"].append(
            {
                "seq": 4,
                "kind": "error",
                "payload_sha256": "0" * 64,
                "payload_bytes": 0,
            }
        )
        receipt["transcript"]["event_count"] = 5
        receipt["lifecycle"]["source_event_count"] = 5
        receipt["lifecycle"]["source_event_sha256"].append("0" * 64)
        receipt["transcript"]["ordered_events_sha256"] = ordered_events_digest(
            receipt["transcript"]["events"]
        )
        with self.assertRaisesRegex(ValueError, "unexpected event topology"):
            validate_run(receipt)

    def test_event_count_order_and_digest_are_checked(self) -> None:
        receipt = copy.deepcopy(self.fresh)
        receipt["transcript"]["events"][1]["seq"] = 7
        with self.assertRaisesRegex(ValueError, "dense and ordered"):
            validate_run(receipt)

        receipt = copy.deepcopy(self.fresh)
        receipt["transcript"]["events"][0]["payload_bytes"] += 1
        with self.assertRaisesRegex(ValueError, "ordered_events_sha256"):
            validate_run(receipt)

    def test_fork_requires_exact_green_fresh_prerequisite(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires exact prerequisite"):
            validate_run(self.fork)

        wrong_bytes = self.fresh_bytes + b"\n"
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            validate_run(
                self.fork,
                prerequisite_bytes=wrong_bytes,
                history_source_bytes=self.source_bytes,
            )

        receipt = copy.deepcopy(self.fork)
        receipt["prerequisite"]["run_id"] = "another-control"
        with self.assertRaisesRegex(ValueError, "run ID mismatch"):
            validate_run(
                receipt,
                prerequisite_bytes=self.fresh_bytes,
                history_source_bytes=self.source_bytes,
            )

        red_bytes = (EXAMPLES / "fresh-red.json").read_bytes()
        receipt = copy.deepcopy(self.fork)
        receipt["prerequisite"]["run_id"] = "fresh-control-002"
        receipt["prerequisite"]["receipt_sha256"] = digest_bytes(red_bytes)
        with self.assertRaisesRegex(ValueError, "not a green fresh control"):
            validate_run(
                receipt,
                prerequisite_bytes=red_bytes,
                history_source_bytes=self.source_bytes,
            )

    def test_fork_binds_exact_sanitized_history_source(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires exact history source"):
            validate_run(self.fork, prerequisite_bytes=self.fresh_bytes)

        wrong_source = self.source_bytes + b"\n"
        with self.assertRaisesRegex(ValueError, "manifest digest mismatch"):
            validate_run(
                self.fork,
                prerequisite_bytes=self.fresh_bytes,
                history_source_bytes=wrong_source,
            )

        receipt = copy.deepcopy(self.fork)
        receipt["checks"][5]["evidence"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "source challenge"):
            validate_run(
                receipt,
                prerequisite_bytes=self.fresh_bytes,
                history_source_bytes=self.source_bytes,
            )

    def test_history_source_manifest_validates(self) -> None:
        validate_history_manifest(self.source)
        Draft202012Validator(
            HISTORY_SCHEMA, format_checker=FormatChecker()
        ).validate(self.source)

        manifest = copy.deepcopy(self.source)
        manifest["items"][0].pop("challenge_sha256")
        manifest["ordered_items_sha256"] = ordered_events_digest(manifest["items"])
        with self.assertRaisesRegex(ValueError, "challenge carrier"):
            validate_history_manifest(manifest)

    def test_auth_failure_cannot_show_later_execution(self) -> None:
        receipt = load_example("fresh-red.json")
        receipt["checks"][1]["status"] = "pass"
        receipt["checks"][1]["evidence"]["code"] = "provider_request_observed"
        with self.assertRaisesRegex(ValueError, "ran after stop"):
            validate_run(receipt)

        receipt = load_example("fresh-red.json")
        receipt["lifecycle"]["post_stop_event_count"] = 1
        with self.assertRaises(Exception):
            validate_run(receipt)

        receipt = load_example("fresh-red.json")
        receipt["checks"][0]["status"] = "fail"
        receipt["checks"][3]["status"] = "fail"
        receipt["outcome"]["stop_reason"] = "nonce_mismatch"
        with self.assertRaisesRegex(ValueError, "exactly one failed gate"):
            validate_run(receipt)

        receipt = copy.deepcopy(self.fresh)
        receipt["outcome"] = {
            "status": "red",
            "stop_reason": "nonce_mismatch",
            "failure_class": "nonce_mismatch",
        }
        receipt["checks"][0]["status"] = "not_run"
        receipt["checks"][3]["status"] = "fail"
        receipt["checks"][4]["status"] = "not_run"
        with self.assertRaisesRegex(ValueError, "did not pass before stop"):
            validate_run(receipt)

    def test_red_failure_is_bound_to_observed_event_and_semantics(self) -> None:
        receipt = load_example("fresh-red.json")
        receipt["checks"][0]["evidence"].pop("source_event_sha256")
        with self.assertRaisesRegex(ValueError, "observed source-event"):
            validate_run(receipt)

        receipt = load_example("fresh-red.json")
        receipt["outcome"]["failure_class"] = "runner_fault"
        with self.assertRaisesRegex(ValueError, "failure class"):
            validate_run(receipt)

        receipt = load_example("fresh-red.json")
        receipt["checks"][0]["evidence"]["code"] = "runner_fault"
        with self.assertRaisesRegex(ValueError, "failed-gate evidence"):
            validate_run(receipt)

        receipt = load_example("fresh-red.json")
        receipt["checks"][1]["evidence"]["code"] = "provider_request_observed"
        with self.assertRaisesRegex(ValueError, "not-run gate"):
            validate_run(receipt)

    def test_history_failures_are_bound_to_history_mode(self) -> None:
        receipt = load_example("fresh-red.json")
        receipt["outcome"] = {
            "status": "red",
            "stop_reason": "history_mode_not_authorized",
            "failure_class": "opaque_history_denied",
        }
        receipt["checks"][0]["evidence"]["code"] = "opaque_history_denied"
        with self.assertRaisesRegex(ValueError, "requires forked_opaque"):
            validate_run(receipt)

        receipt = copy.deepcopy(self.fresh)
        receipt["outcome"] = {
            "status": "red",
            "stop_reason": "history_rejected",
            "failure_class": "history_import_rejected",
        }
        receipt["checks"][5] = {
            "name": "history_portability",
            "status": "fail",
            "evidence": {
                "code": "plaintext_history_rejected",
                "source_event_sha256": receipt["lifecycle"]["source_event_sha256"][-1],
            },
        }
        with self.assertRaisesRegex(ValueError, "requires forked_plaintext"):
            validate_run(receipt)

    def test_passing_gate_evidence_codes_are_semantically_bound(self) -> None:
        receipt = copy.deepcopy(self.fresh)
        receipt["checks"][0]["evidence"]["code"] = "opaque_history_denied"
        with self.assertRaisesRegex(ValueError, "contradictory evidence"):
            validate_run(receipt)

        receipt = copy.deepcopy(self.fresh)
        receipt["checks"][1]["evidence"]["code"] = "model_event_observed"
        with self.assertRaisesRegex(ValueError, "contradictory evidence"):
            validate_run(receipt)

    def test_schema_has_no_free_text_escape_hatches(self) -> None:
        serialized = json.dumps(load_example("fresh-green.json"))
        for key in ("public_message", "public_detail", "public_excerpt"):
            self.assertNotIn(key, serialized)

        receipt = copy.deepcopy(self.fresh)
        receipt["outcome"]["public_message"] = "eyJhbGciOiJIUzI1NiJ9.payload.sig"
        with self.assertRaises(Exception):
            validate_run(receipt)

        receipt = copy.deepcopy(self.fresh)
        receipt["reported_runtime"]["model"] = "sk_live_secret"
        with self.assertRaises(Exception):
            validate_run(receipt)

        receipt = copy.deepcopy(self.fresh)
        receipt["reported_runtime"]["provider_request_id_sha256"] = [
            "sk_live_secret"
        ]
        with self.assertRaises(Exception):
            validate_run(receipt)

    def test_comparison_rejects_semantic_contradictions(self) -> None:
        comparison = load_example("comparison.json")
        comparison["harness_fit"] = "fail"
        with self.assertRaisesRegex(ValueError, "harness_fit"):
            validate_comparison(
                comparison,
                baseline_bytes=self.fresh_bytes,
                candidate_bytes=self.fork_bytes,
                history_source_bytes=self.source_bytes,
            )

        comparison = load_example("comparison.json")
        comparison["history_portability"] = "not_tested"
        with self.assertRaisesRegex(ValueError, "history_portability"):
            validate_comparison(
                comparison,
                baseline_bytes=self.fresh_bytes,
                candidate_bytes=self.fork_bytes,
                history_source_bytes=self.source_bytes,
            )

        comparison = load_example("comparison.json")
        comparison["axes"] = [
            axis for axis in comparison["axes"] if axis["name"] != "history_import"
        ]
        with self.assertRaisesRegex(ValueError, "every declared axis"):
            validate_comparison(
                comparison,
                baseline_bytes=self.fresh_bytes,
                candidate_bytes=self.fork_bytes,
                history_source_bytes=self.source_bytes,
            )

        comparison = load_example("comparison.json")
        candidate = copy.deepcopy(self.fork)
        candidate["reported_runtime"]["model"] = "different-model"
        candidate_bytes = json.dumps(candidate, indent=2).encode()
        comparison["candidate_receipt_sha256"] = digest_bytes(candidate_bytes)
        with self.assertRaises(Exception):
            validate_comparison(
                comparison,
                baseline_bytes=self.fresh_bytes,
                candidate_bytes=candidate_bytes,
                history_source_bytes=self.source_bytes,
            )

        comparison = load_example("comparison.json")
        comparison["axes"][0]["evidence_code"] = "plaintext_history_rejected"
        with self.assertRaisesRegex(ValueError, "evidence contradicts"):
            validate_comparison(
                comparison,
                baseline_bytes=self.fresh_bytes,
                candidate_bytes=self.fork_bytes,
                history_source_bytes=self.source_bytes,
            )

    def test_opaque_denial_can_be_compared_without_plaintext_evidence(self) -> None:
        opaque_bytes = (EXAMPLES / "opaque-denied.json").read_bytes()
        opaque = json.loads(opaque_bytes)
        comparison = {
            "schema_version": 1,
            "comparison_id": "opaque-denial-comparison-001",
            "baseline_run_id": self.fresh["run_id"],
            "baseline_receipt_sha256": digest_bytes(self.fresh_bytes),
            "candidate_run_id": opaque["run_id"],
            "candidate_receipt_sha256": digest_bytes(opaque_bytes),
            "baseline_history_mode": "fresh",
            "candidate_history_mode": "forked_opaque",
            "harness_fit": "pass",
            "history_portability": "not_tested",
            "axes": [
                {"name": "provider_route", "result": "unknown", "evidence_code": "not_observed"},
                {"name": "reported_model", "result": "unknown", "evidence_code": "not_observed"},
                {"name": "nonce_continuity", "result": "unknown", "evidence_code": "not_observed"},
                {"name": "tool_surface", "result": "unknown", "evidence_code": "not_observed"},
                {"name": "event_order", "result": "not_applicable", "evidence_code": "not_applicable"},
                {"name": "history_import", "result": "not_applicable", "evidence_code": "not_applicable"},
            ],
            "conclusion": {"code": "opaque_history_not_tested"},
        }
        validate_comparison(
            comparison,
            baseline_bytes=self.fresh_bytes,
            candidate_bytes=opaque_bytes,
        )
        with self.assertRaisesRegex(ValueError, "cannot consume plaintext"):
            validate_comparison(
                comparison,
                baseline_bytes=self.fresh_bytes,
                candidate_bytes=opaque_bytes,
                history_source_bytes=self.source_bytes,
            )

    def test_unobserved_baseline_does_not_become_negative_evidence(self) -> None:
        red_bytes = (EXAMPLES / "fresh-red.json").read_bytes()
        red = json.loads(red_bytes)
        comparison = {
            "schema_version": 1,
            "comparison_id": "unobserved-baseline-001",
            "baseline_run_id": red["run_id"],
            "baseline_receipt_sha256": digest_bytes(red_bytes),
            "candidate_run_id": self.fresh["run_id"],
            "candidate_receipt_sha256": digest_bytes(self.fresh_bytes),
            "baseline_history_mode": "fresh",
            "candidate_history_mode": "fresh",
            "harness_fit": "unknown",
            "history_portability": "not_tested",
            "axes": [
                {"name": "provider_route", "result": "unknown", "evidence_code": "not_observed"},
                {"name": "reported_model", "result": "unknown", "evidence_code": "not_observed"},
                {"name": "nonce_continuity", "result": "unknown", "evidence_code": "not_observed"},
                {"name": "tool_surface", "result": "unknown", "evidence_code": "not_observed"},
                {"name": "event_order", "result": "unknown", "evidence_code": "not_observed"},
                {"name": "history_import", "result": "not_applicable", "evidence_code": "not_applicable"},
            ],
            "conclusion": {"code": "fresh_control_failed"},
        }
        validate_comparison(
            comparison,
            baseline_bytes=red_bytes,
            candidate_bytes=self.fresh_bytes,
        )
        with self.assertRaisesRegex(ValueError, "fresh control cannot consume"):
            validate_comparison(
                comparison,
                baseline_bytes=red_bytes,
                candidate_bytes=self.fresh_bytes,
                history_source_bytes=self.source_bytes,
            )

        comparison["harness_fit"] = "fail"
        with self.assertRaisesRegex(ValueError, "harness_fit"):
            validate_comparison(
                comparison,
                baseline_bytes=red_bytes,
                candidate_bytes=self.fresh_bytes,
            )

    def test_applicable_unobserved_history_is_unknown(self) -> None:
        candidate = copy.deepcopy(self.fork)
        candidate["outcome"] = {
            "status": "red",
            "stop_reason": "runner_error",
            "failure_class": "runner_fault",
        }
        candidate["checks"][5] = {
            "name": "history_portability",
            "status": "fail",
            "evidence": {
                "code": "runner_fault",
                "source_event_sha256": candidate["lifecycle"]["source_event_sha256"][-1],
            },
        }
        candidate_bytes = json.dumps(candidate, indent=2).encode()
        validate_run(
            candidate,
            prerequisite_bytes=self.fresh_bytes,
            history_source_bytes=self.source_bytes,
        )

        comparison = copy.deepcopy(load_example("comparison.json"))
        comparison["candidate_receipt_sha256"] = digest_bytes(candidate_bytes)
        comparison["history_portability"] = "unknown"
        comparison["axes"][-1] = {
            "name": "history_import",
            "result": "unknown",
            "evidence_code": "not_observed",
        }
        comparison["conclusion"]["code"] = "inconclusive"
        validate_comparison(
            comparison,
            baseline_bytes=self.fresh_bytes,
            candidate_bytes=candidate_bytes,
            history_source_bytes=self.source_bytes,
        )

        comparison["axes"][-1] = {
            "name": "history_import",
            "result": "not_applicable",
            "evidence_code": "not_applicable",
        }
        with self.assertRaisesRegex(ValueError, "history_import"):
            validate_comparison(
                comparison,
                baseline_bytes=self.fresh_bytes,
                candidate_bytes=candidate_bytes,
                history_source_bytes=self.source_bytes,
            )

    def test_comparison_rejects_wrong_receipt_digest(self) -> None:
        comparison = load_example("comparison.json")
        comparison["candidate_receipt_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "exact receipt"):
            validate_comparison(
                comparison,
                baseline_bytes=self.fresh_bytes,
                candidate_bytes=self.fork_bytes,
                history_source_bytes=self.source_bytes,
            )

    def test_comparison_wire_schema_still_validates_example(self) -> None:
        Draft202012Validator.check_schema(RUN_SCHEMA)
        Draft202012Validator.check_schema(HISTORY_SCHEMA)
        Draft202012Validator.check_schema(COMPARISON_SCHEMA)
        Draft202012Validator(
            COMPARISON_SCHEMA, format_checker=FormatChecker()
        ).validate(load_example("comparison.json"))


if __name__ == "__main__":
    unittest.main()
