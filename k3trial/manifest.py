"""Immutable manifest helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .fixture import CALIBRATED_BYTES_PER_TOKEN


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    sealed = dict(manifest)
    sealed.pop("manifest_sha256", None)
    encoded = json.dumps(sealed, sort_keys=True, separators=(",", ":")).encode()
    sealed["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
    return sealed


def verify_manifest(manifest: dict[str, Any]) -> None:
    if seal_manifest(manifest)["manifest_sha256"] != manifest.get("manifest_sha256"):
        raise ValueError("manifest digest mismatch")


def build_manifest(
    root: Path,
    fixture: dict[str, Any],
    *,
    context_limit: int,
    model: str,
    catalog_receipt_sha256: str | None = None,
    max_stage_a_cost_usd: str | None = None,
    output_tokens_per_request_max: int | None = None,
) -> dict[str, Any]:
    if context_limit <= 0:
        raise ValueError("context_limit must be positive")
    files = {}
    for path in sorted(root.rglob("*")):
        if (
            path.is_file()
            and "__pycache__" not in path.parts
            and ".git" not in path.parts
            and "artifacts" not in path.parts
        ):
            files[str(path.relative_to(root))] = file_sha256(path)
    manifest = {
        "schema": 1,
        "fixture_sha256": fixture["fixture_sha256"],
        "reported_model_required": model,
        "advertised_context_limit": context_limit,
        "trace_sizing": {
            "method": "empirical_conservative_bytes_per_token",
            "bytes_per_target_token": CALIBRATED_BYTES_PER_TOKEN,
            "calibration_observed_bytes_per_billed_token": "2.0338",
            "limitation": "estimate_not_provider_tokenizer",
        },
        "stage_a": [
            {"load": "10%", "target_tokens": context_limit // 10},
            {"load": "90%", "target_tokens": context_limit * 9 // 10},
        ],
        "files": files,
        "paid_execution_authorized": False,
    }
    if catalog_receipt_sha256 is not None:
        manifest["catalog_receipt_sha256"] = catalog_receipt_sha256
    if max_stage_a_cost_usd is not None:
        manifest["max_stage_a_cost_usd"] = max_stage_a_cost_usd
    if output_tokens_per_request_max is not None:
        manifest["output_tokens_per_request_max"] = output_tokens_per_request_max
    return seal_manifest(manifest)
