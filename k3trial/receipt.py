"""Build Syne-contract-compatible fresh-control receipts.

This module shapes only already-normalized evidence. It never receives OAuth
state, HTTP headers, raw provider payloads, or private transcript content.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
from typing import Any


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _iso(value: datetime) -> str:
    if value.tzinfo is None:
        raise ValueError("receipt timestamps must be timezone-aware")
    return value.isoformat().replace("+00:00", "Z")


def build_fresh_green_receipt(
    evidence: dict[str, Any],
    *,
    run_id: str,
    thread_id: str,
    nonce: str,
    started_at: datetime,
    finished_at: datetime,
) -> dict[str, Any]:
    """Build a green fresh-control receipt from normalized evidence."""
    if not run_id or not thread_id or not nonce:
        raise ValueError("run_id, thread_id, and nonce must be nonempty")
    if finished_at < started_at:
        raise ValueError("finished_at precedes started_at")

    transcript = evidence["transcript"]
    lifecycle = evidence["lifecycle"]
    events = transcript["events"]
    if [event["kind"] for event in events] != [
        "user_input", "tool_call", "tool_result", "assistant_output"
    ]:
        raise ValueError("fresh-control topology is not exact")
    ordered_sources = lifecycle["source_event_sha256"]
    preflight = evidence["preflight_source_event_sha256"]
    runtime_sources = evidence["runtime_source_event_sha256"]
    if len(ordered_sources) < 7 or not runtime_sources:
        raise ValueError("normalized evidence is incomplete")
    for digest in [preflight, *runtime_sources]:
        if digest not in ordered_sources:
            raise ValueError("receipt evidence cites an unobserved source event")

    # The normalizer orders preflight, four transcript envelopes, the runtime
    # observation, then turn completion. Cite envelope digests, not payloads.
    tool_result_source = ordered_sources[3]
    assistant_source = ordered_sources[4]

    return {
        "schema_version": 1,
        "run_id": run_id,
        "stage": "fresh_control",
        "history_mode": "fresh",
        "prerequisite": None,
        "history_source": None,
        "started_at": _iso(started_at),
        "finished_at": _iso(finished_at),
        "reported_runtime": evidence["reported_runtime"],
        "thread": {"id_sha256": _sha256_text(thread_id), "parent_id_sha256": None},
        "outcome": {"status": "green", "stop_reason": "completed"},
        "checks": [
            {"name": "preflight", "status": "pass", "evidence": {
                "code": "isolated_home_ready", "source_event_sha256": preflight}},
            {"name": "provider_route", "status": "pass", "evidence": {
                "code": "provider_request_observed", "source_event_sha256": runtime_sources[0]}},
            {"name": "reported_model", "status": "pass", "evidence": {
                "code": "model_event_observed", "source_event_sha256": runtime_sources[0]}},
            {"name": "nonce_return", "status": "pass", "evidence": {
                "code": "nonce_digest_match", "sha256": _sha256_text(nonce),
                "bytes": len(nonce.encode("utf-8")), "source_event_sha256": assistant_source}},
            {"name": "dynamic_tool_call", "status": "pass", "evidence": {
                "code": "inert_tool_roundtrip", "source_event_sha256": tool_result_source}},
            {"name": "history_portability", "status": "not_applicable",
             "evidence": {"code": "fresh_history"}},
        ],
        "transcript": transcript,
        "lifecycle": lifecycle,
        "safety": {
            "credential_material_observed": False,
            "discord_writes": False,
            "identity_packet_loaded": False,
            "live_seat_mutated": False,
            "raw_private_content_emitted": False,
            "redactions": [
                {"field": "thread.id", "reason": "stable_identifier"},
                {"field": "transcript.payload", "reason": "private_content"},
            ],
        },
    }
