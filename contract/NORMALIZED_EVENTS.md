# Normalized event contract

The runner owns raw app-server/provider events. The receipt builder receives
only the following normalized facts. It must be a separate process boundary or
function interface that cannot access the OAuth store or bearer pipe.

## Inputs

For each complete runner event, in order:

| Field | Shape | Rule |
|---|---|---|
| sequence | non-negative integer | Dense within the run. |
| kind | registry enum | `user_input`, `assistant_output`, `tool_call`, `tool_result`, `system_event`, or `error`. |
| payload SHA-256 | 64 lowercase hex | Synthetic trial payload only; private/identity payloads are outside v1. |
| payload byte count | non-negative integer | Count before the payload is discarded. |
| tool label | registry enum | Absent unless the event is the harmless `trial.echo` call/result. |
| call-ID SHA-256 | 64 lowercase hex | Required for tool call/result; raw call ID is discarded. |
| source-event SHA-256 | 64 lowercase hex | Digest of the allowlisted normalized source-event envelope, not raw headers or body. |

Run metadata is also normalized before crossing the seam:

- provider label: `nous` or `unknown`;
- model label: `kimi-k3` or `unknown`;
- observation source: `app_server_event`, `provider_response`,
  `configured_profile`, or `unknown`;
- provider request IDs: SHA-256 only;
- thread/parent IDs: SHA-256 only;
- timestamps and lifecycle completeness/gap counts.

Unknown raw provider/model strings map to `unknown`; they are not copied into
the receipt. A green receipt requires the reviewed `nous` + `kimi-k3` labels,
an observational source, at least one hashed provider request ID, and a
complete gap-free source-event stream.

## Fresh control topology

The only accepted fresh green topology is exactly `user_input → tool_call →
tool_result → assistant_output`, with one `trial.echo` call and its matching,
non-null hashed call ID. No extra or error event is permitted. The nonce pass
includes a nonempty digest, byte count, and an observed source-event digest.
Missing evidence never compares equal.

## Fork topology and source binding

The plaintext source thread is normalized first into
`history-source-manifest.schema.json`. The manifest contains only synthetic
item digests, sizes, ordering, the source-thread digest, and the unique
challenge digest. It must itself contain exactly one ordered `trial.echo`
round trip.

The fork receipt binds all three exact artifacts:

1. the green fresh-control receipt by run ID and exact file SHA-256;
2. the sanitized source manifest by ID and exact file SHA-256;
3. the source thread and challenge digests from that manifest.

A portability pass additionally requires the imported-history evidence and the
returned nonce to match the manifest's challenge. A generic import event is
insufficient.

The only accepted plaintext-fork green topology is exactly `system_event →
assistant_output`; the system event records the completed import and the
assistant output carries the extracted challenge evidence. No extra or error
event is permitted.

## Red stop

A red receipt requires a complete, gap-free source-event list, exactly one
failed gate, every earlier gate passing, every later gate `not_run` or
`not_applicable`, and zero post-stop events. If those facts cannot be observed,
the producer must not emit a valid red receipt.

The failed gate must cite a digest from that source-event list. Stop reason,
failure class, failed-gate evidence code, and gate position are a reviewed
mapping; an allowed label cannot be substituted for a different failure.

`forked_opaque` is denial-only in v1: it fails at preflight with
`history_mode_not_authorized`, zero transcript events, and no later gates.

## Comparison

The comparison function consumes the exact stored bytes of the baseline,
candidate, and (for a fork) source manifest. It verifies all digests and derives
harness fit, portability, provider/model equality, nonce continuity, tool
surface, event order, and the conclusion. Those fields are not caller-authored
opinions. Each axis result is also bound to its matching evidence code. A gate
that did not run yields `unknown`/`not_observed` (or `not_applicable` for the
deliberately denied opaque case), never a synthetic equality, mismatch, failure,
or ordering proof.
