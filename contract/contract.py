"""Reference validator for credential-blind K3 trial receipts.

The JSON Schemas provide the portable wire contract.  This module adds the
cross-document and ordered-event invariants that JSON Schema cannot establish
from one document alone.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker


ROOT = Path(__file__).resolve().parent
RUN_SCHEMA = json.loads((ROOT / "schemas/run-receipt.schema.json").read_text())
COMPARISON_SCHEMA = json.loads(
    (ROOT / "schemas/transcript-comparison.schema.json").read_text()
)
HISTORY_SCHEMA = json.loads(
    (ROOT / "schemas/history-source-manifest.schema.json").read_text()
)
RUN_VALIDATOR = Draft202012Validator(RUN_SCHEMA, format_checker=FormatChecker())
COMPARISON_VALIDATOR = Draft202012Validator(
    COMPARISON_SCHEMA, format_checker=FormatChecker()
)
HISTORY_VALIDATOR = Draft202012Validator(
    HISTORY_SCHEMA, format_checker=FormatChecker()
)

GATE_ORDER = (
    "preflight",
    "provider_route",
    "reported_model",
    "nonce_return",
    "dynamic_tool_call",
    "history_portability",
)
STOP_GATE = {
    "preflight_failed": "preflight",
    "auth_command_failed": "preflight",
    "provider_rejected": "provider_route",
    "model_unavailable": "reported_model",
    "nonce_mismatch": "nonce_return",
    "tool_call_failed": "dynamic_tool_call",
    "history_rejected": "history_portability",
    "history_mode_not_authorized": "preflight",
}

FAILURE_CLASS_BY_STOP_REASON = {
    "preflight_failed": "preflight_incomplete",
    "auth_command_failed": "credential_helper_unavailable",
    "provider_rejected": "provider_route_rejected",
    "model_unavailable": "reported_model_unavailable",
    "nonce_mismatch": "nonce_mismatch",
    "tool_call_failed": "tool_roundtrip_failed",
    "history_rejected": "history_import_rejected",
    "history_mode_not_authorized": "opaque_history_denied",
    "timeout": "runner_timeout",
    "runner_error": "runner_fault",
}

FAIL_EVIDENCE_BY_STOP_REASON = {
    "preflight_failed": "preflight_incomplete",
    "auth_command_failed": "credential_helper_unavailable",
    "provider_rejected": "provider_route_rejected",
    "model_unavailable": "reported_model_unavailable",
    "nonce_mismatch": "nonce_digest_mismatch",
    "tool_call_failed": "tool_roundtrip_failed",
    "history_rejected": "plaintext_history_rejected",
    "history_mode_not_authorized": "opaque_history_denied",
    "timeout": "runner_timeout",
    "runner_error": "runner_fault",
}

PASS_EVIDENCE_BY_GATE = {
    "provider_route": "provider_request_observed",
    "reported_model": "model_event_observed",
    "nonce_return": "nonce_digest_match",
}


def digest_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def load_receipt(path: Path) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    return json.loads(raw), raw


def ordered_events_digest(events: list[dict[str, Any]]) -> str:
    canonical = json.dumps(
        events, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return digest_bytes(canonical)


def _checks_by_name(receipt: dict[str, Any]) -> dict[str, dict[str, Any]]:
    checks = receipt["checks"]
    names = [check["name"] for check in checks]
    if len(names) != len(set(names)):
        raise ValueError("check names must be unique")
    return {check["name"]: check for check in checks}


def validate_history_manifest(manifest: dict[str, Any]) -> None:
    HISTORY_VALIDATOR.validate(manifest)
    items = manifest["items"]
    if manifest["item_count"] != len(items):
        raise ValueError("history manifest item_count does not match items")
    if [item["seq"] for item in items] != list(range(len(items))):
        raise ValueError("history manifest seq must be dense and ordered")
    if manifest["ordered_items_sha256"] != ordered_events_digest(items):
        raise ValueError("ordered_items_sha256 does not match history items")

    challenge_carriers = [
        item for item in items if item.get("challenge_sha256") is not None
    ]
    if len(challenge_carriers) != 1 or challenge_carriers[0]["kind"] != "user_input":
        raise ValueError("history manifest requires one user-input challenge carrier")
    if challenge_carriers[0]["challenge_sha256"] != manifest["challenge_sha256"]:
        raise ValueError("history manifest challenge does not match its carrier")

    calls = [item for item in items if item["kind"] == "tool_call"]
    results = [item for item in items if item["kind"] == "tool_result"]
    if len(calls) != 1 or len(results) != 1:
        raise ValueError("history manifest requires exactly one inert tool round trip")
    if calls[0].get("tool_name") != "trial.echo" or results[0].get("tool_name") != "trial.echo":
        raise ValueError("history manifest tool is not trial.echo")
    if (
        calls[0].get("call_id_sha256") is None
        or calls[0].get("call_id_sha256") != results[0].get("call_id_sha256")
    ):
        raise ValueError("history manifest tool identifiers do not match")
    if calls[0]["seq"] >= results[0]["seq"]:
        raise ValueError("history manifest tool result precedes its call")


def _validate_stop_state(receipt: dict[str, Any], checks: dict[str, dict[str, Any]]) -> None:
    outcome = receipt["outcome"]
    if outcome["status"] != "red":
        return

    lifecycle = receipt["lifecycle"]
    if (
        lifecycle["event_stream_status"] != "complete"
        or lifecycle["gap_count"] != 0
        or lifecycle["post_stop_event_count"] != 0
    ):
        raise ValueError("red receipt does not prove a complete, gap-free stop")

    stop_gate = STOP_GATE.get(outcome["stop_reason"])
    failed = [name for name in GATE_ORDER if checks[name]["status"] == "fail"]
    if len(failed) != 1:
        raise ValueError("red receipt must identify exactly one failed gate")
    if stop_gate is None:
        stop_gate = failed[0]
    elif checks.get(stop_gate, {}).get("status") != "fail":
        raise ValueError("stop reason does not match the failed gate")

    stop_index = GATE_ORDER.index(stop_gate)
    for name in GATE_ORDER[:stop_index]:
        if checks[name]["status"] != "pass":
            raise ValueError(f"gate {name} did not pass before stop at {stop_gate}")
    for name in GATE_ORDER[stop_index + 1 :]:
        status = checks.get(name, {}).get("status")
        if status not in ("not_run", "not_applicable"):
            raise ValueError(f"gate {name} ran after stop at {stop_gate}")

    if stop_gate in ("preflight", "provider_route") and receipt["transcript"]["event_count"]:
        raise ValueError("provider transcript exists after an early stop")

    expected_failure = FAILURE_CLASS_BY_STOP_REASON[outcome["stop_reason"]]
    if outcome["failure_class"] != expected_failure:
        raise ValueError("failure class does not match stop reason")

    failed_evidence = checks[stop_gate]["evidence"]
    if failed_evidence["code"] != FAIL_EVIDENCE_BY_STOP_REASON[outcome["stop_reason"]]:
        raise ValueError("failed-gate evidence does not match stop reason")
    failed_source = failed_evidence.get("source_event_sha256")
    if failed_source is None or failed_source not in lifecycle["source_event_sha256"]:
        raise ValueError("failed gate lacks observed source-event evidence")


def validate_run(
    receipt: dict[str, Any], *, prerequisite_bytes: bytes | None = None,
    history_source_bytes: bytes | None = None,
) -> None:
    RUN_VALIDATOR.validate(receipt)

    if datetime.fromisoformat(receipt["finished_at"].replace("Z", "+00:00")) < datetime.fromisoformat(
        receipt["started_at"].replace("Z", "+00:00")
    ):
        raise ValueError("finished_at precedes started_at")

    events = receipt["transcript"]["events"]
    if receipt["transcript"]["event_count"] != len(events):
        raise ValueError("event_count does not match events")
    if [event["seq"] for event in events] != list(range(len(events))):
        raise ValueError("transcript seq must be dense and ordered")
    if receipt["transcript"]["ordered_events_sha256"] != ordered_events_digest(events):
        raise ValueError("ordered_events_sha256 does not match normalized events")
    if receipt["lifecycle"]["source_event_count"] < len(events):
        raise ValueError("source_event_count is smaller than normalized transcript")
    source_events = receipt["lifecycle"]["source_event_sha256"]
    if receipt["lifecycle"]["source_event_count"] != len(source_events):
        raise ValueError("source_event_count does not match source-event digests")

    checks = _checks_by_name(receipt)
    if set(checks) != set(GATE_ORDER):
        raise ValueError("receipt must contain each declared gate exactly once")

    history_mode = receipt["history_mode"]
    stop_reason = receipt["outcome"]["stop_reason"]
    if stop_reason == "history_mode_not_authorized" and history_mode != "forked_opaque":
        raise ValueError("history-mode denial requires forked_opaque")
    if stop_reason == "history_rejected" and history_mode != "forked_plaintext":
        raise ValueError("history rejection requires forked_plaintext")
    if history_mode == "fresh" and checks["history_portability"]["status"] != "not_applicable":
        raise ValueError("fresh mode cannot run a history-portability gate")

    if receipt["outcome"]["status"] == "green":
        required = GATE_ORDER[:-1]
        if any(checks[name]["status"] != "pass" for name in required):
            raise ValueError("green receipt is missing a required passing check")
        expected_history = (
            "not_applicable" if receipt["history_mode"] == "fresh" else "pass"
        )
        if checks["history_portability"]["status"] != expected_history:
            raise ValueError("green receipt has inconsistent history check")
        if not events or receipt["lifecycle"]["source_event_count"] == 0:
            raise ValueError("green receipt has no observed execution events")

        kinds = [event["kind"] for event in events]
        if receipt["history_mode"] == "fresh":
            required_kinds = [
                "user_input",
                "tool_call",
                "tool_result",
                "assistant_output",
            ]
            if kinds != required_kinds:
                raise ValueError("fresh green receipt has unexpected event topology")
            calls = [event for event in events if event["kind"] == "tool_call"]
            results = [event for event in events if event["kind"] == "tool_result"]
            if len(calls) != 1 or len(results) != 1:
                raise ValueError("fresh control requires exactly one inert tool round trip")
            if calls[0].get("tool_name") != "trial.echo" or results[0].get("tool_name") != "trial.echo":
                raise ValueError("fresh control tool is not trial.echo")
            if (
                calls[0].get("call_id_sha256") is None
                or calls[0].get("call_id_sha256") != results[0].get("call_id_sha256")
            ):
                raise ValueError("tool call/result identifiers do not pair exactly")
            if calls[0]["seq"] >= results[0]["seq"]:
                raise ValueError("tool result precedes its call")
        elif kinds != ["system_event", "assistant_output"]:
            raise ValueError("fork green receipt has unexpected event topology")

    _validate_stop_state(receipt, checks)

    for name, check in checks.items():
        status = check["status"]
        evidence = check["evidence"]
        if status == "not_run":
            if evidence["code"] != "not_observed":
                raise ValueError(f"not-run gate {name} has contradictory evidence")
            continue
        if status == "not_applicable":
            if not (
                name == "history_portability"
                and receipt["history_mode"] == "fresh"
                and evidence["code"] == "fresh_history"
            ):
                raise ValueError(f"not-applicable gate {name} has contradictory evidence")
            continue
        if status == "fail":
            continue
        if status != "pass":
            raise ValueError(f"gate {name} uses unsupported status {status}")

        if name == "preflight":
            expected_code = (
                "isolated_home_ready"
                if receipt["history_mode"] == "fresh"
                else "fresh_control_green"
            )
        elif name == "dynamic_tool_call":
            expected_code = (
                "inert_tool_roundtrip"
                if receipt["history_mode"] == "fresh"
                else "imported_tool_evidence_readable"
            )
        elif name == "history_portability":
            expected_code = "plaintext_history_imported"
        else:
            expected_code = PASS_EVIDENCE_BY_GATE[name]
        if evidence["code"] != expected_code:
            raise ValueError(f"passing gate {name} has contradictory evidence")
        if "source_event_sha256" not in evidence:
            raise ValueError(f"passing gate {name} lacks source-event evidence")
        if evidence["source_event_sha256"] not in source_events:
            raise ValueError(f"passing gate {name} cites an unobserved source event")
        if name == "nonce_return":
            if not evidence.get("sha256") or not evidence.get("bytes", 0):
                raise ValueError("passing nonce gate lacks a nonempty digest")
        if name == "history_portability":
            if not evidence.get("sha256") or not evidence.get("manifest_sha256"):
                raise ValueError("passing history gate lacks manifest/challenge evidence")

    if receipt["history_mode"] == "forked_opaque":
        if checks["preflight"]["status"] != "fail":
            raise ValueError("opaque history must be denied at preflight")
        if prerequisite_bytes is not None or history_source_bytes is not None:
            raise ValueError("opaque denial cannot consume plaintext fork evidence")
        return

    prerequisite = receipt["prerequisite"]
    if receipt["history_mode"] == "fresh":
        if prerequisite_bytes is not None or history_source_bytes is not None:
            raise ValueError("fresh control cannot consume fork evidence")
    elif receipt["history_mode"] == "forked_plaintext":
        if prerequisite_bytes is None:
            raise ValueError("fork receipt requires exact prerequisite bytes")
        prior = json.loads(prerequisite_bytes)
        validate_run(prior)
        if prerequisite["receipt_sha256"] != digest_bytes(prerequisite_bytes):
            raise ValueError("prerequisite receipt digest mismatch")
        if prerequisite["run_id"] != prior["run_id"]:
            raise ValueError("prerequisite run ID mismatch")
        if prior["history_mode"] != "fresh" or prior["outcome"]["status"] != "green":
            raise ValueError("fork prerequisite is not a green fresh control")

        if history_source_bytes is None:
            raise ValueError("fork receipt requires exact history source bytes")
        manifest = json.loads(history_source_bytes)
        validate_history_manifest(manifest)
        source = receipt["history_source"]
        if source["manifest_sha256"] != digest_bytes(history_source_bytes):
            raise ValueError("history source manifest digest mismatch")
        bindings = (
            ("manifest_id", manifest["manifest_id"]),
            ("source_thread_id_sha256", manifest["source_thread_id_sha256"]),
            ("challenge_sha256", manifest["challenge_sha256"]),
        )
        for field, expected in bindings:
            if source[field] != expected:
                raise ValueError(f"history source {field} mismatch")
        if receipt["thread"]["parent_id_sha256"] != manifest["source_thread_id_sha256"]:
            raise ValueError("fork parent does not match history source thread")
        if receipt["outcome"]["status"] == "green":
            history_evidence = checks["history_portability"]["evidence"]
            if history_evidence.get("manifest_sha256") != digest_bytes(history_source_bytes):
                raise ValueError("history gate does not bind the source manifest")
            if history_evidence.get("sha256") != manifest["challenge_sha256"]:
                raise ValueError("history gate does not bind the source challenge")
            if checks["nonce_return"]["evidence"].get("sha256") != manifest["challenge_sha256"]:
                raise ValueError("returned nonce does not match source challenge")


def validate_comparison(
    comparison: dict[str, Any], *, baseline_bytes: bytes, candidate_bytes: bytes,
    history_source_bytes: bytes | None = None,
) -> None:
    COMPARISON_VALIDATOR.validate(comparison)
    baseline = json.loads(baseline_bytes)
    candidate = json.loads(candidate_bytes)
    validate_run(baseline)
    validate_run(
        candidate,
        prerequisite_bytes=(
            baseline_bytes if candidate["history_mode"] == "forked_plaintext" else None
        ),
        history_source_bytes=history_source_bytes,
    )

    bindings = (
        ("baseline_run_id", baseline["run_id"]),
        ("baseline_receipt_sha256", digest_bytes(baseline_bytes)),
        ("baseline_history_mode", baseline["history_mode"]),
        ("candidate_run_id", candidate["run_id"]),
        ("candidate_receipt_sha256", digest_bytes(candidate_bytes)),
        ("candidate_history_mode", candidate["history_mode"]),
    )
    for field, expected in bindings:
        if comparison[field] != expected:
            raise ValueError(f"comparison {field} does not bind the exact receipt")

    axes = {axis["name"]: axis for axis in comparison["axes"]}
    if len(axes) != len(comparison["axes"]):
        raise ValueError("comparison axis names must be unique")
    required_axes = {
        "provider_route",
        "reported_model",
        "nonce_continuity",
        "tool_surface",
        "event_order",
        "history_import",
    }
    if set(axes) != required_axes:
        raise ValueError("comparison must contain every declared axis exactly once")

    baseline_green = baseline["outcome"]["status"] == "green"
    if baseline_green:
        expected_harness_fit = "pass"
    elif baseline["outcome"]["stop_reason"] in {
        "provider_rejected",
        "model_unavailable",
        "nonce_mismatch",
        "tool_call_failed",
    }:
        expected_harness_fit = "fail"
    else:
        expected_harness_fit = "unknown"
    if comparison["harness_fit"] != expected_harness_fit:
        raise ValueError("harness_fit contradicts the fresh control")

    if not baseline_green:
        expected_portability, expected_conclusion = "not_tested", "fresh_control_failed"
    elif candidate["history_mode"] == "fresh":
        expected_portability, expected_conclusion = "not_tested", "harness_fit_only"
    elif candidate["history_mode"] == "forked_opaque":
        expected_portability, expected_conclusion = "not_tested", "opaque_history_not_tested"
    elif candidate["outcome"]["status"] == "green":
        expected_portability, expected_conclusion = "pass", "plaintext_history_portable"
    elif candidate["outcome"]["stop_reason"] == "history_rejected":
        expected_portability, expected_conclusion = "fail", "plaintext_history_not_portable"
    else:
        expected_portability, expected_conclusion = "unknown", "inconclusive"

    if comparison["history_portability"] != expected_portability:
        raise ValueError("history_portability contradicts the bound receipts")
    if comparison["conclusion"]["code"] != expected_conclusion:
        raise ValueError("comparison conclusion contradicts the bound receipts")

    baseline_checks = _checks_by_name(baseline)
    candidate_checks = _checks_by_name(candidate)
    nonce_observed = (
        baseline_checks["nonce_return"]["status"] == "pass"
        and candidate_checks["nonce_return"]["status"] == "pass"
        and baseline_checks["nonce_return"]["evidence"].get("sha256") is not None
    )
    nonce_same = (
        nonce_observed
        and baseline_checks["nonce_return"]["evidence"].get("sha256")
        == candidate_checks["nonce_return"]["evidence"].get("sha256")
    )

    def equality_axis(check_name: str, runtime_field: str) -> str:
        if (
            baseline_checks[check_name]["status"] != "pass"
            or candidate_checks[check_name]["status"] != "pass"
        ):
            return "unknown"
        return (
            "same"
            if baseline["reported_runtime"][runtime_field]
            == candidate["reported_runtime"][runtime_field]
            else "different"
        )

    if nonce_observed:
        nonce_result = "pass" if nonce_same else "fail"
    elif candidate_checks["nonce_return"]["status"] == "fail":
        nonce_result = "fail"
    else:
        nonce_result = "unknown"

    if (
        baseline_checks["dynamic_tool_call"]["status"] == "pass"
        and candidate_checks["dynamic_tool_call"]["status"] == "pass"
    ):
        tool_result = "pass"
    elif candidate_checks["dynamic_tool_call"]["status"] == "fail":
        tool_result = "fail"
    else:
        tool_result = "unknown"

    if candidate["history_mode"] == "forked_opaque":
        order_result = "not_applicable"
    elif (
        baseline["transcript"]["event_count"] > 0
        and candidate["transcript"]["event_count"] > 0
        and baseline["lifecycle"]["event_stream_status"] == "complete"
        and candidate["lifecycle"]["event_stream_status"] == "complete"
        and baseline["lifecycle"]["gap_count"] == 0
        and candidate["lifecycle"]["gap_count"] == 0
    ):
        order_result = "pass"
    else:
        order_result = "unknown"

    if expected_portability in ("pass", "fail"):
        history_import_result = expected_portability
    elif (
        candidate["history_mode"] == "forked_plaintext"
        and expected_portability == "unknown"
    ):
        history_import_result = "unknown"
    else:
        history_import_result = "not_applicable"

    expected_axes = {
        "provider_route": equality_axis("provider_route", "provider"),
        "reported_model": equality_axis("reported_model", "model"),
        "nonce_continuity": nonce_result,
        "tool_surface": tool_result,
        "event_order": order_result,
        "history_import": history_import_result,
    }
    axis_evidence = {
        "provider_route": {
            "same": "same_public_route",
            "different": "different_public_route",
            "unknown": "not_observed",
        },
        "reported_model": {
            "same": "same_reported_model",
            "different": "different_reported_model",
            "unknown": "not_observed",
        },
        "nonce_continuity": {
            "pass": "nonce_digest_match",
            "fail": "nonce_digest_mismatch",
            "unknown": "not_observed",
        },
        "tool_surface": {
            "pass": "inert_tool_evidence_readable",
            "fail": "tool_evidence_failed",
            "unknown": "not_observed",
        },
        "event_order": {
            "pass": "normalized_order_valid",
            "not_applicable": "not_applicable",
            "unknown": "not_observed",
        },
        "history_import": {
            "pass": "plaintext_history_imported",
            "fail": "plaintext_history_rejected",
            "not_applicable": "not_applicable",
            "unknown": "not_observed",
        },
    }
    for name, expected in expected_axes.items():
        if axes[name]["result"] != expected:
            raise ValueError(f"comparison axis {name} contradicts the bound receipts")
        if axes[name]["evidence_code"] != axis_evidence[name][expected]:
            raise ValueError(f"comparison axis {name} evidence contradicts its result")
