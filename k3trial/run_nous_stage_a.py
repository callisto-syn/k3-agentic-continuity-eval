"""Execute the already-frozen Stage A artifact through Nous."""

from __future__ import annotations

import json
from decimal import Decimal
from datetime import datetime, timezone
from pathlib import Path

from .manifest import file_sha256, verify_manifest
from .nous_transport import MAX_AUTHORIZED_USD, NousTransport, validate_postflight, validate_spend_preflight
from .stage_a_runner import run_stage_a


ROOT = Path(__file__).resolve().parents[1]
FROZEN_MANIFEST_SHA256 = "0f212e3281dd03aeb3e52667eb4022d701d9f08491bebb9dcd8f7494e0b0b1b0"


def verify_frozen_inputs(frozen: Path, catalog_path: Path) -> dict:
    manifest = json.loads((frozen / "manifest.json").read_text())
    if manifest.get("manifest_sha256") != FROZEN_MANIFEST_SHA256:
        raise ValueError("frozen manifest does not match the reviewed anchor")
    verify_manifest(manifest)
    for name, expected in manifest["generated_files"].items():
        if file_sha256(frozen / name) != expected:
            raise ValueError(f"frozen artifact digest mismatch: {name}")
    if file_sha256(catalog_path) != manifest["catalog_receipt_sha256"]:
        raise ValueError("catalog receipt digest mismatch")
    for name in ("k3trial/stage_a_runner.py", "k3trial/evaluator.py"):
        if file_sha256(ROOT / name) != manifest["files"][name]:
            raise ValueError(f"frozen implementation digest mismatch: {name}")
    authorization = json.loads((ROOT / "artifacts" / "stage-a-execution-authorization.json").read_text())
    if (
        authorization.get("authorized") is not True
        or authorization.get("model") != "moonshotai/kimi-k3"
        or authorization.get("maximum_usd") != "10.27"
        or authorization.get("request_count") != 4
        or authorization.get("output_tokens_per_request") != 4096
        or authorization.get("retry_count") != 0
        or authorization.get("source") != "discord:1513061867713593424:1534399703389831178"
    ):
        raise ValueError("execution authorization receipt is invalid")
    return manifest


def main() -> None:
    frozen = ROOT / "artifacts" / "stage-a-frozen"
    fixture = json.loads((frozen / "fixture.json").read_text())
    catalog_path = ROOT / "catalog" / "kimi-k3-2026-08-05.json"
    verify_frozen_inputs(frozen, catalog_path)
    catalog = json.loads(catalog_path.read_text())
    validate_spend_preflight(catalog, MAX_AUTHORIZED_USD)
    traces = {label: (frozen / f"trace-{label.removesuffix('%')}.txt").read_text() for label in ("10%", "90%")}
    transport = NousTransport()
    result = run_stage_a(fixture=fixture, traces=traces, transport=transport)
    ledger = transport.ledger.snapshot()
    exact_cost = validate_postflight(transport.receipts, ledger, catalog)
    output = {
        "schema": 1,
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "provider": "nous",
        "requested_model": "moonshotai/kimi-k3",
        "paid_execution_performed": True,
        "result": result,
        "provider_receipts": transport.receipts,
        "execution_ledger": ledger,
        "exact_cost_usd": exact_cost,
        "authorized_ceiling_usd": str(MAX_AUTHORIZED_USD),
    }
    destination = ROOT / "artifacts" / "stage-a-live-result.json"
    destination.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"artifact": str(destination), "comparison": result["comparison"]}, indent=2))


if __name__ == "__main__":
    main()
