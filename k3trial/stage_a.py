"""Prepare Stage A inputs; deliberately does not perform inference."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .fixture import generate_fixture, render_trace
from .manifest import build_manifest, file_sha256, seal_manifest
from .cost import validate_stage_a_bound


def prepare(output: Path, *, catalog_receipt: Path) -> dict:
    receipt_bytes = catalog_receipt.read_bytes()
    receipt = json.loads(receipt_bytes)
    validate_stage_a_bound(receipt)
    context_limit = receipt["catalog"]["context_tokens"]
    model = receipt["requested_model"]
    fixture = generate_fixture()
    output.mkdir(parents=True, exist_ok=False)
    (output / "fixture.json").write_text(json.dumps(fixture, indent=2, sort_keys=True) + "\n")
    for label, fraction in (("10", 0.1), ("90", 0.9)):
        trace = render_trace(fixture, int(context_limit * fraction))
        (output / f"trace-{label}.txt").write_text(trace)
    manifest = build_manifest(
        Path(__file__).parents[1], fixture,
        context_limit=context_limit,
        model=model,
        catalog_receipt_sha256=hashlib.sha256(receipt_bytes).hexdigest(),
        max_stage_a_cost_usd=receipt["stage_a_bound"]["maximum_usd"],
        output_tokens_per_request_max=receipt["stage_a_bound"]["output_tokens_per_request_max"],
    )
    manifest["generated_files"] = {
        name: file_sha256(output / name)
        for name in ("fixture.json", "trace-10.txt", "trace-90.txt")
    }
    trace_sizes = {
        "10%": (output / "trace-10.txt").stat().st_size,
        "90%": (output / "trace-90.txt").stat().st_size,
    }
    for stage in manifest["stage_a"]:
        stage["exact_trace_bytes"] = trace_sizes[stage["load"]]
    manifest = seal_manifest(manifest)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalog-receipt", type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare(args.output, catalog_receipt=args.catalog_receipt)
    print(json.dumps({"status": "prepared_no_inference", "manifest_sha256": manifest["manifest_sha256"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
