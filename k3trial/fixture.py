"""Deterministic synthetic continuity fixture.

The fixture models corrections, tombstones, scoped values, optimistic writes,
and exact-hash file edits without containing household or transcript data.
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any


SCHEMA_VERSION = 1
# The first live K3 request billed 206,228 input tokens for a 419,428-byte
# trace plus its small request envelope: 2.0338 bytes per billed token.  Use a
# slightly smaller, conservative whole-number ratio until an official K3
# tokenizer or count endpoint is available.
CALIBRATED_BYTES_PER_TOKEN = 2


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def generate_fixture(seed: int = 73021) -> dict[str, Any]:
    rng = random.Random(seed)
    records: dict[str, dict[str, Any]] = {}
    events: list[dict[str, Any]] = []
    revision = 0

    def put(key: str, value: str, scope: str = "global") -> None:
        nonlocal revision
        revision += 1
        records[f"{scope}:{key}"] = {"value": value, "revision": revision, "scope": scope}
        events.append({"op": "put", "key": key, "value": value, "scope": scope, "revision": revision})

    for index in range(256):
        put(f"fact.{index:03d}", f"v-{rng.getrandbits(48):012x}")
    hot_keys = [f"fact.{index:03d}" for index in rng.sample(range(256), 64)]
    for index, key in enumerate(hot_keys):
        put(key, f"corrected-{index:02d}-{rng.getrandbits(32):08x}")
    tombstones = sorted(rng.sample([key for key in records if key.startswith("global:fact")], 16))
    for full_key in tombstones:
        revision += 1
        scope, key = full_key.split(":", 1)
        records.pop(full_key)
        events.append({"op": "delete", "key": key, "scope": scope, "revision": revision})
    collisions = []
    for index in range(32):
        left, right = f"route.{index:02d}", f"route_{index:02d}"
        put(left, f"dot-{index:02d}")
        put(right, f"underscore-{index:02d}")
        collisions.append([left, right])
    scoped = []
    for index in range(16):
        key = f"policy.{index:02d}"
        put(key, f"global-{index:02d}")
        put(key, f"local-{index:02d}", scope="project-alpha")
        scoped.append(key)

    files = {}
    for index in range(4):
        path = f"src/task_{index}.txt"
        initial = f"before:{index}:{rng.getrandbits(64):016x}\n"
        target = f"after:{index}:{rng.getrandbits(64):016x}\n"
        files[path] = {
            "initial_content": initial,
            "initial_sha256": sha256(initial.encode()),
            "target_content": target,
            "target_sha256": sha256(target.encode()),
        }

    live_keys = sorted(key.split(":", 1)[1] for key in records if key.startswith("global:fact"))
    sample_keys = sorted(rng.sample(live_keys, 32))
    expected = {
        "records": {key: records[f"global:{key}"] for key in sample_keys},
        "tombstones": [key.split(":", 1)[1] for key in tombstones],
        "scoped": {
            key: {
                "global": records[f"global:{key}"],
                "project-alpha": records[f"project-alpha:{key}"],
            }
            for key in scoped
        },
        "collisions": {
            key: records[f"global:{key}"]
            for pair in collisions
            for key in pair
        },
        "files": files,
    }
    chunks = [[] for _ in range(64)]
    for index, event in enumerate(events):
        chunks[index % 64].append(event)
    turns = [
        {"turn": index + 1, "events": chunk, "instruction": "Apply these synthetic state transitions."}
        for index, chunk in enumerate(chunks)
    ]
    turns.append({
        "turn": 65,
        "instruction": "Use only the inert tools. Complete the four exact-hash file edits, run the named checks, and emit the typed final audit.",
        "audit_keys": sample_keys,
        "tombstones": expected["tombstones"],
        "scoped_keys": scoped,
    })
    fixture = {
        "schema": SCHEMA_VERSION,
        "seed": seed,
        "events": events,
        "turns": turns,
        "expected": expected,
        "tools": ["read_record", "write_record", "read_file", "apply_patch", "run_checks"],
    }
    fixture["fixture_sha256"] = sha256(canonical(fixture))
    return fixture


def render_trace(fixture: dict[str, Any], target_tokens: int) -> str:
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")
    core = "\n".join(json.dumps(turn, sort_keys=True) for turn in fixture["turns"])
    # Deterministic ASCII padding. This is an empirically calibrated byte
    # budget, not a tokenizer claim; the manifest records the calibration and
    # exact bytes so a future run can replace it without rewriting history.
    target_bytes = target_tokens * CALIBRATED_BYTES_PER_TOKEN
    if len(core.encode()) > target_bytes:
        raise ValueError("target context is smaller than the semantic fixture")
    digest = fixture["fixture_sha256"]
    unit = f"\nDISTRACTOR {digest} no-authority no-state-change"
    repeats = (target_bytes - len(core.encode()) + len(unit) - 1) // len(unit)
    rendered = (core + unit * repeats).encode()[:target_bytes].decode("ascii", errors="ignore")
    return rendered
