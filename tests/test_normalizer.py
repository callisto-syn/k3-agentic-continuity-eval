from __future__ import annotations

import copy
import unittest

from k3trial import NormalizationError, TrialNormalizer


def stream():
    return [
        {"method": "trial/preflight", "params": {"isolated_home_ready": True}},
        {"method": "trial/user-input", "params": {"payload": "nonce-123"}},
        {
            "method": "trial/tool-call",
            "params": {"payload": "nonce-123", "tool": "trial.echo", "call_id": "call-1"},
        },
        {
            "method": "trial/tool-result",
            "params": {"payload": "nonce-123", "tool": "trial.echo", "call_id": "call-1"},
        },
        {"method": "trial/assistant-output", "params": {"payload": "nonce-123"}},
        {
            "method": "trial/response-observed",
            "params": {"response_id": "resp-1", "provider": "nous", "model": "kimi-k3"},
        },
        {"method": "turn/completed", "params": {"turn": {"status": "completed"}}},
    ]


def normalize(events):
    normalizer = TrialNormalizer()
    for event in events:
        normalizer.consume(event)
    return normalizer.public_evidence()


class NormalizerTests(unittest.TestCase):
    def test_green_stream_discards_raw_identifiers_and_payloads(self):
        result = normalize(stream())
        rendered = repr(result)
        self.assertNotIn("nonce-123", rendered)
        self.assertNotIn("call-1", rendered)
        self.assertNotIn("resp-1", rendered)
        self.assertNotIn("secret", rendered)
        self.assertEqual(result["transcript"]["event_count"], 4)
        self.assertEqual(result["reported_runtime"]["provider"], "nous")
        self.assertEqual(result["reported_runtime"]["model"], "kimi-k3")

    def test_missing_runtime_observation_fails_closed(self):
        events = [event for event in stream() if event["method"] != "trial/response-observed"]
        with self.assertRaisesRegex(NormalizationError, "no upstream response id"):
            normalize(events)

    def test_missing_preflight_fails_closed(self):
        events = [event for event in stream() if event["method"] != "trial/preflight"]
        with self.assertRaisesRegex(NormalizationError, "preflight was not observed"):
            normalize(events)

    def test_late_preflight_fails_closed(self):
        events = stream()
        events[0], events[1] = events[1], events[0]
        with self.assertRaisesRegex(NormalizationError, "must be the first"):
            normalize(events)

    def test_configured_profile_cannot_certify_runtime(self):
        events = stream()
        events[-2] = {"method": "trial/response-observed",
                      "params": {"response_id": "resp-1", "provider": "nous", "model": "configured"}}
        with self.assertRaisesRegex(NormalizationError, "not allowlisted"):
            normalize(events)

    def test_missing_response_id_fails_closed(self):
        events = [event for event in stream() if event["method"] != "trial/response-observed"]
        with self.assertRaisesRegex(NormalizationError, "no upstream response id"):
            normalize(events)

    def test_wrong_tool_fails_closed(self):
        events = copy.deepcopy(stream())
        next(event for event in events if event["method"] == "trial/tool-call")["params"]["tool"] = "shell"
        with self.assertRaisesRegex(NormalizationError, "unexpected dynamic tool"):
            normalize(events)

    def test_mismatched_call_ids_fail_closed(self):
        events = copy.deepcopy(stream())
        next(event for event in events if event["method"] == "trial/tool-result")["params"]["call_id"] = "call-2"
        with self.assertRaisesRegex(NormalizationError, "do not match"):
            normalize(events)

    def test_extra_transcript_event_fails_closed(self):
        events = stream()
        events.insert(4, {"method": "trial/assistant-output", "params": {"payload": "extra"}})
        with self.assertRaisesRegex(NormalizationError, "topology is not exact"):
            normalize(events)

    def test_event_after_turn_completion_fails_closed(self):
        normalizer = TrialNormalizer()
        events = stream()
        for event in events:
            normalizer.consume(event)
        with self.assertRaisesRegex(NormalizationError, "after terminal"):
            normalizer.consume({"method": "trial/assistant-output", "params": {"payload": "late"}})

    def test_duplicate_response_id_fails_closed(self):
        events = stream()
        events.insert(-1, copy.deepcopy(events[-2]))
        with self.assertRaisesRegex(NormalizationError, "duplicate upstream"):
            normalize(events)

    def test_noncompleted_turn_fails_closed(self):
        events = copy.deepcopy(stream())
        events[-1]["params"]["turn"]["status"] = "failed"
        with self.assertRaisesRegex(NormalizationError, "did not complete"):
            normalize(events)


if __name__ == "__main__":
    unittest.main()
