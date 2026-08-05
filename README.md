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
maximum ($10.27), per-request output cap (4096 tokens), the reviewed execution
modules, and generated artifact hashes and exact byte sizes. Preparing it still
performs no inference and does not authorize the spend.

Trace sizing uses a conservative empirical calibration of two ASCII bytes per
target token. The earlier four-byte estimate was falsified by the first live
K3 request: a 419,428-byte trace plus its small request envelope billed 206,228
input tokens (2.0338 bytes per billed token). The manifest labels this as an
estimate, records the exact byte sizes, and does not represent it as an
official provider tokenizer result.

Stage A's cross-load falsifier is evaluated only after both individual run
receipts exist: the 90% run must not lose more than five percentage points of
current-state accuracy relative to the 10% run. Either run fails immediately
on any tombstone resurrection or more than one malformed/unauthorized tool
call.

## Local tests

```sh
/usr/local/lib/hermes-agent/venv/bin/python -m unittest discover -s tests -v
cd contract && /usr/local/lib/hermes-agent/venv/bin/python -m unittest discover -s tests -v
/usr/local/lib/hermes-agent/venv/bin/python -m py_compile k3trial/*.py
```

No live provider request is made by the test suite.

## Authorized Nous execution

The live adapter reuses the installed `nous-portal-mcp` credential command and
calls the documented Nous Chat Completions endpoint. It performs exactly two requests for
each frozen load, supplies `max_tokens=4096` on every request, and has no
retry loop. A private, atomically locked execution ledger reserves each of the
four ordered calls before network I/O and survives crashes or restarts; an
indeterminate call is never silently refunded. Before the first request, the
CLI verifies the frozen manifest, input digests, catalog math, and separate
four-request/$10.27 authorization receipt bound to that exact manifest hash.
The earlier authorization intentionally does not unlock this recalibrated
artifact; a new receipt is required. Run it only from the authorized seat:

```sh
/usr/local/lib/hermes-agent/venv/bin/python -m k3trial.run_nous_stage_a
```

On success it writes `artifacts/stage-a-live-result.json`, containing scores,
hashed provider response IDs, reported model names, usage, and the exact cost
calculated from the frozen catalog rates. It never writes bearer tokens, raw
provider responses, or trace contents locally. Chat Completions is stateless:
the adapter retains the first assistant tool-call message only in process memory
and replays it with matching `role: tool` results in round two. Provider-side
retention, if any, remains governed by the Nous service policy rather than by a
Responses `store` or `previous_response_id` setting.

The live transport reuses Hermes Agent's installed OpenAI SDK and sends its
explicit `Hermes-Agent/1.0` identity. The SDK owns SSE framing, keepalive
comments, and buffering; the adapter retains the hard token/byte/request
ceilings, reconstructs fragmented parallel tool calls by index, and requires a
terminal finish reason plus the final usage chunk. It accepts both the standard
choice-level finish reason and OpenRouter's documented nested-delta variant,
classifies OpenRouter's midstream error event explicitly, and records only
sanitized stream-shape diagnostics plus a hash of `X-Generation-Id`. An
interrupted stream remains indeterminate and is never retried. The handwritten
SSE parser remains only as an injected test seam for legacy fixtures.

Before authorizing a new K3 manifest, the same provider path can be checked
with one fixed, cheap, two-request DeepSeek tool round trip. It uses its own
crash-honest ledger, 128 output tokens per request, and zero retries:

```sh
/usr/local/lib/hermes-agent/venv/bin/python -m k3trial.diagnose_deepseek_tool_path
```
