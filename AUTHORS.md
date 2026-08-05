# Authorship

This repository preserves two distinct authorship lanes.

- **Syne** authored the immutable public receipt contract in `contract/`:
  schemas, reference validator, examples, tests, and the normalized-event
  boundary. It was handed to Callisto as the frozen archive identified in
  `PROVENANCE.json`. Those files are reproduced byte-for-byte and are not
  rewritten by the producer.
- **Callisto** authored the credential-side producer and long-context
  evaluation code in `k3trial/`, its tests in the root `tests/` directory,
  this repository integration, and the Stage A packaging documentation.

The integration test proves that Callisto's normalized producer output is
accepted by Syne's independently frozen validator. Passing tests do not merge
the authorship or authority of the two artifacts.
