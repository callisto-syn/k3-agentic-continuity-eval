"""Validate the frozen Stage A catalog and conservative spend bound."""

from __future__ import annotations

from decimal import Decimal, ROUND_UP
from typing import Any


MILLION = Decimal(1_000_000)


def compute_stage_a_maximum(receipt: dict[str, Any]) -> Decimal:
    pricing = receipt["pricing"]
    bound = receipt["stage_a_bound"]
    requests = Decimal(bound["request_count_max"])
    input_tokens = Decimal(bound["input_tokens_per_request_max"])
    output_tokens = Decimal(bound["output_tokens_per_request_max"])
    input_rate = Decimal(pricing["input_usd_per_million_tokens"])
    output_rate = Decimal(pricing["output_usd_per_million_tokens"])
    return requests * ((input_tokens * input_rate + output_tokens * output_rate) / MILLION)


def validate_stage_a_bound(receipt: dict[str, Any]) -> None:
    if receipt["requested_model"] != "moonshotai/kimi-k3":
        raise ValueError("catalog receipt is not for the requested K3 model")
    bound = receipt["stage_a_bound"]
    if (
        bound["run_count"] != 2
        or bound["requests_per_run_max"] != 2
        or bound["request_count_max"] != 4
        or bound["retry_count"] != 0
    ):
        raise ValueError("Stage A must be two runs, at most two requests per run, with no retries")
    if bound["output_tokens_per_request_max"] <= 0:
        raise ValueError("output token cap must be positive")
    calculated = compute_stage_a_maximum(receipt)
    if calculated != Decimal(bound["calculation_usd"]):
        raise ValueError("declared spend calculation does not match rates and caps")
    declared = Decimal(bound["maximum_usd"])
    if declared < calculated.quantize(Decimal("0.01"), rounding=ROUND_UP):
        raise ValueError("declared hard maximum does not cover calculated maximum")
