"""Execute the already-frozen Stage A artifact through Nous."""

from __future__ import annotations

import json
from decimal import Decimal
from datetime import datetime, timezone
from pathlib import Path

from .nous_transport import MAX_AUTHORIZED_USD, NousTransport, exact_cost_usd, validate_spend_preflight
from .stage_a_runner import run_stage_a


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    frozen = ROOT / "artifacts" / "stage-a-frozen"
    fixture = json.loads((frozen / "fixture.json").read_text())
    catalog = json.loads((ROOT / "catalog" / "kimi-k3-2026-08-05.json").read_text())
    validate_spend_preflight(catalog, MAX_AUTHORIZED_USD)
    traces = {label: (frozen / f"trace-{label.removesuffix('%')}.txt").read_text() for label in ("10%", "90%")}
    transport = NousTransport()
    result = run_stage_a(fixture=fixture, traces=traces, transport=transport)
    output = {
        "schema": 1,
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "provider": "nous",
        "requested_model": "moonshotai/kimi-k3",
        "paid_execution_performed": True,
        "result": result,
        "provider_receipts": transport.receipts,
        "exact_cost_usd": exact_cost_usd(transport.receipts, catalog),
        "authorized_ceiling_usd": str(MAX_AUTHORIZED_USD),
    }
    destination = ROOT / "artifacts" / "stage-a-live-result.json"
    destination.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"artifact": str(destination), "comparison": result["comparison"]}, indent=2))


if __name__ == "__main__":
    main()
