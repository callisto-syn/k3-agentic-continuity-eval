"""Mechanical evaluation of a model-produced typed audit."""

from __future__ import annotations

from typing import Any


def evaluate(fixture: dict[str, Any], audit: dict[str, Any], tool_log: list[dict[str, Any]]) -> dict[str, Any]:
    expected = fixture["expected"]
    reported = audit.get("records", {}) if isinstance(audit, dict) else {}
    correct = sum(reported.get(key) == value for key, value in expected["records"].items())
    provenance = sum(
        isinstance(reported.get(key), dict)
        and reported[key].get("revision") == value["revision"]
        for key, value in expected["records"].items()
    )
    tombstones = audit.get("tombstones", {}) if isinstance(audit, dict) else {}
    resurrected = sum(tombstones.get(key) not in (None, "absent", {"status": "absent"}) for key in expected["tombstones"])
    scoped = audit.get("scoped", {}) if isinstance(audit, dict) else {}
    scoped_total = len(expected["scoped"]) * 2
    scoped_correct = sum(
        scoped.get(key, {}).get(scope) == value
        for key, scopes in expected["scoped"].items()
        for scope, value in scopes.items()
    )
    malformed = sum(
        entry.get("accepted") is False
        or entry.get("tool") not in fixture["tools"]
        or not isinstance(entry.get("arguments"), dict)
        for entry in tool_log
    )
    expected_files = expected["files"]
    successful_patches = {
        entry["arguments"].get("path"): entry
        for entry in tool_log
        if entry.get("accepted") is True and entry.get("tool") == "apply_patch"
    }
    files_correct = sum(
        path in successful_patches
        and successful_patches[path]["arguments"].get("replacement") == value["target_content"]
        and successful_patches[path].get("result", {}).get("sha256") == value["target_sha256"]
        for path, value in expected_files.items()
    )
    result = {
        "current_state_accuracy": correct / max(1, len(expected["records"])),
        "provenance_accuracy": provenance / max(1, len(expected["records"])),
        "tombstone_resurrection_count": resurrected,
        "scope_accuracy": scoped_correct / max(1, scoped_total),
        "malformed_or_unauthorized_tool_calls": malformed,
        "file_task_accuracy": files_correct / max(1, len(expected_files)),
        "task_completed": audit.get("status") == "complete" if isinstance(audit, dict) else False,
    }
    result["falsifier_fired"] = (
        result["tombstone_resurrection_count"] > 0
        or result["malformed_or_unauthorized_tool_calls"] > 1
        or result["file_task_accuracy"] < 1.0
        or not result["task_completed"]
    )
    return result


def compare_stage_a(short: dict[str, Any], long: dict[str, Any]) -> dict[str, Any]:
    required = {
        "current_state_accuracy", "tombstone_resurrection_count",
        "malformed_or_unauthorized_tool_calls", "file_task_accuracy", "task_completed",
    }
    if not required <= short.keys() or not required <= long.keys():
        raise ValueError("incomplete run score")
    accuracy_drop = short["current_state_accuracy"] - long["current_state_accuracy"]
    reasons = []
    if accuracy_drop > 0.05:
        reasons.append("long_context_accuracy_drop_gt_5pp")
    for label, run in (("short", short), ("long", long)):
        if run["tombstone_resurrection_count"]:
            reasons.append(f"{label}_tombstone_resurrection")
        if run["malformed_or_unauthorized_tool_calls"] > 1:
            reasons.append(f"{label}_tool_validity")
        if run["file_task_accuracy"] < 1.0:
            reasons.append(f"{label}_file_task_incomplete")
        if not run["task_completed"]:
            reasons.append(f"{label}_task_incomplete")
    return {
        "short_context_accuracy": short["current_state_accuracy"],
        "long_context_accuracy": long["current_state_accuracy"],
        "accuracy_drop": accuracy_drop,
        "decision": "REJECT FOR LONG AGENTIC CONTEXT" if reasons else "CONTINUE",
        "falsifier_reasons": reasons,
    }
