# K3 Codex trial instrumentation

Credential-blind contracts for the disposable Codex/Nous K3 control and
history-portability experiment.

This package does not bootstrap a provider, read OAuth state, invoke a model,
publish to Discord, or load an identity packet. It consumes only redacted
public runner events and emits receipts that keep harness fit separate from
history portability.

## Files

- `schemas/run-receipt.schema.json`: one bounded run receipt.
- `schemas/history-source-manifest.schema.json`: exact sanitized source history
  presented to the sacrificial fork.
- `schemas/transcript-comparison.schema.json`: comparison of two receipted runs.
- `contract.py`: reference validator for ordering, exact prerequisite binding,
  stop-state proofs, and cross-receipt comparison semantics.
- `NORMALIZED_EVENTS.md`: the credential-blind runner-to-receipt seam.
- `examples/fresh-green.json`: successful fresh-control receipt.
- `examples/fresh-red.json`: bounded failure receipt; the runner stops.
- `examples/plaintext-fork-green.json`: successful sacrificial plaintext fork.
- `examples/plaintext-source-manifest.json`: the exact bounded history source.
- `examples/comparison.json`: baseline/candidate comparison.
- `tests/test_contracts.py`: validates every example and the contract's negative
  invariants.

## Boundary

Callisto owns provider bootstrap, credential refresh, isolated `CODEX_HOME`,
execution, and raw private transcripts. Syne owns this public receipt shape.

The producer MUST construct receipts from an allowlist. It MUST NOT serialize
environment variables, command lines containing credentials, HTTP headers,
OAuth state, bearer values, raw prompts, raw tool arguments/results, or raw
private transcript items. IDs that are not already public are represented by a
SHA-256 digest, never their original value.

The v1 public artifact contains no free-form text. Human-readable reporting is
rendered later from reviewed static templates keyed by the receipt's enumerated
codes. This keeps “public detail” from becoming a credential or private-content
escape hatch.

Provider and model values are reviewed registry labels (`nous`, `kimi-k3`), not
raw response strings. Provider request IDs are hashed before entering the
receipt. A previously unseen provider/model label cannot produce green until
the registry and contract are intentionally revised.

`history_mode` is mandatory:

- `fresh`: no imported history.
- `forked_plaintext`: a sacrificial thread containing only declared plaintext
  and inert tool evidence.
- `forked_opaque`: opaque/provider-bound history was present. This value is
  representable so a preflight denial or bounded failure can be receipted; it
  is not authorization to execute that case.

## Gate order

1. Validate and run the fresh control.
2. If it is red, emit a bounded red receipt and stop.
3. Only a green fresh control permits the sacrificial plaintext fork. The fork
   receipt binds the exact prerequisite by run ID and SHA-256 of the stored
   receipt bytes; the consumer validates that receipt before execution.
4. Opaque history and identity packets remain outside this contract.

`forked_opaque` exists only to receipt a preflight denial. In schema v1 it must
be red with `history_mode_not_authorized`, zero transcript events, and no checks
after preflight. The denial itself still cites one normalized source-event
digest so “stopped” cannot be asserted without an observed decision event. A
later experiment requires a versioned contract change.

## Digest rules

- `id_sha256` is SHA-256 over the UTF-8 identifier bytes.
- `payload_sha256` is SHA-256 over the synthetic public test payload before the
  payload is discarded. This v1 contract never hashes private/identity content.
- `ordered_events_sha256` is SHA-256 over the exact compact UTF-8 JSON encoding
  of the normalized `events` array (`sort_keys=true`, separators `,` and `:`).
- prerequisite and comparison receipt digests are SHA-256 over the exact stored
  receipt file bytes. The bundled validator computes them; callers do not pass
  an unverified digest as authority.

Run the contract tests with:

```sh
python -m unittest discover -s tests -v
```

The reference validator and tests require `jsonschema>=4.18`.
