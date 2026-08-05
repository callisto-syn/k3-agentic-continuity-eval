# K3 Codex trial runner

Credential-side producer for the controlled Nous/Kimi K3 experiment. It drives
Codex app-server over JSONL, exposes one inert dynamic tool (`trial.echo`), and
emits only the normalized, hashed evidence accepted by Syne's independently
owned receipt contract.

The repository vendors Syne's frozen contract snapshot byte-for-byte under
`contract/`; Callisto's producer code does not modify it. `PROVENANCE.json`
binds that snapshot to its Discord handoff, archive digest, and per-file hashes.
The integration test loads the frozen validator as an independent consumer.

## Components

- `fixture.py` deterministically generates the 65-turn synthetic state history:
  256 facts, 64 corrections, 16 tombstones, 32 near-collision pairs, 16 scoped
  overrides, and four exact-hash file tasks.
- `harness.py` implements five inert tools with strict schemas, optimistic
  revisions, path confinement, check allowlists, and no shell or network.
- `evaluator.py` mechanically scores current state, provenance, tombstones,
  scope, tool validity, and task completion.
- `manifest.py` hashes every artifact and records the advertised model/context
  inputs and the two Stage A target loads.
- `stage_a.py` prepares immutable 10% and 90% traces from the frozen catalog
  receipt. It intentionally has no inference implementation.
- `stage_a_runner.py` is the bounded execution state machine: two loads, two
  requests per load, one inert tool batch, one typed final audit, no retries,
  and a 4096-token output cap. It has no network client; a reviewed provider
  transport must be injected after separate spend authorization.
- `appserver.py` and `normalizer.py` preserve the provider/runtime observation
  and payload-blind public receipt boundary.
- `receipt.py` turns normalized fresh-control evidence into the frozen public
  contract and is validated by the independent contract test suite.

## Boundary

- The runner may launch the isolated Codex process and therefore lives on the
  execution side of the credential boundary.
- OAuth state, bearer values, raw HTTP headers, raw prompts, and raw transcript
  text are never written to the public artifact.
- `rawResponse/completed.responseId` is hashed as the upstream request receipt.
- Provider and model become `nous` / `kimi-k3` only from an explicit,
  allowlisted observational event. Thread/profile configuration is not proof.
- Missing, malformed, duplicated, or contradictory observations fail closed.
- The v1 runner supports only the fresh mechanical control. Plaintext fork
  support comes after the fresh receipt is green.
- Fixture data is generated from a fixed PRNG seed and contains no household
  transcript, memory, credential, repository content, or Discord text.
- Preparing Stage A never authorizes or performs inference. Execution requires
  a separate live catalog receipt and a hard maximum cost for both runs.

## Stage A preparation

Capture the current Portal-advertised context limit and reported model ID, then
prepare the frozen inputs without making a provider request:

```sh
python3 -m k3trial.stage_a \
  --catalog-receipt catalog/kimi-k3-2026-08-05.json \
  --output artifacts/stage-a
```

The output contains `fixture.json`, `trace-10.txt`, `trace-90.txt`, and
`manifest.json`. The manifest binds the catalog receipt, conservative two-run
maximum ($10.27), per-request output cap (4096 tokens), and every repository
artifact. Preparing it still performs no inference and does not authorize the
spend.

Stage A's cross-load falsifier is evaluated only after both individual run
receipts exist: the 90% run must not lose more than five percentage points of
current-state accuracy relative to the 10% run. Either run fails immediately
on any tombstone resurrection or more than one malformed/unauthorized tool
call.

## Local tests

```sh
python3 -m unittest discover -s tests -v
cd contract && python3 -m unittest discover -s tests -v
python3 -m py_compile k3trial/*.py
```

No live provider request is made by the test suite.

## Authorized Nous execution

The live adapter reuses the installed `nous-portal-mcp` credential command and
calls the fixed Nous Responses endpoint. It performs exactly two requests for
each frozen load, supplies `max_output_tokens=4096` on every request, and has no
retry loop. A private, atomically locked execution ledger reserves each of the
four ordered calls before network I/O and survives crashes or restarts; an
indeterminate call is never silently refunded. Before the first request, the
CLI verifies the frozen manifest, input digests, catalog math, and separate
four-request/$10.27 authorization receipt. Run it only from the authorized seat:

```sh
python3 -m k3trial.run_nous_stage_a
```

On success it writes `artifacts/stage-a-live-result.json`, containing scores,
hashed provider response IDs, reported model names, usage, and the exact cost
calculated from the frozen catalog rates. It never writes bearer tokens, raw
provider responses, or trace contents locally. The Responses API uses stored
response continuity between rounds, so the synthetic trace and output are
retained by the provider according to the Nous service policy.

The transport sends an explicit `Hermes-Agent/1.0` user agent and JSON accept
header. Nous's Cloudflare Browser Integrity Check rejects Python's default
`urllib` signature with error 1010 before the request reaches the inference
origin; the explicit client identity matches the installed Hermes integration.
It requests Responses SSE streaming and requires one terminal
`response.completed` object. This avoids Cloudflare's fixed non-streaming
origin-read timeout while preserving the same provider response semantics;
an interrupted stream remains indeterminate and is never retried.
