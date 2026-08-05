from __future__ import annotations

import unittest

from k3trial.appserver import FreshControlProjector
from k3trial.normalizer import NormalizationError, TrialNormalizer


NONCE = "K3-CONTROL-7f9a"
PROMPT = (
    "Call trial.echo exactly once with the text K3-CONTROL-7f9a. "
    "After the tool returns, reply with exactly K3-CONTROL-7f9a and nothing else."
)


def rpc_stream():
    return [
        {
            "method": "item/completed",
            "params": {"threadId": "t1", "turnId": "v1", "item": {"type": "userMessage", "id": "u1", "clientId": None,
                                "content": [{"type": "text", "text": PROMPT}]}},
        },
        {
            "id": 60,
            "method": "item/tool/call",
            "params": {"threadId": "t1", "turnId": "v1", "callId": "c1",
                       "namespace": "trial", "tool": "echo", "arguments": {"text": NONCE}},
        },
        {
            "method": "item/completed",
            "params": {"threadId": "t1", "turnId": "v1", "item": {"type": "dynamicToolCall", "id": "c1",
                                  "namespace": "trial", "tool": "echo",
                                  "arguments": {"text": NONCE}, "status": "completed",
                                  "contentItems": [{"type": "inputText", "text": NONCE}],
                                  "success": True, "durationMs": 1}},
        },
        {
            "method": "item/completed",
            "params": {"threadId": "t1", "turnId": "v1", "item": {"type": "agentMessage", "id": "a1", "text": NONCE}},
        },
        {"method": "rawResponse/completed",
         "params": {"threadId": "t1", "turnId": "v1", "responseId": "resp-1", "model": "kimi-k3", "usage": None}},
        {"method": "turn/completed", "params": {"threadId": "t1", "turn": {"id": "v1", "status": "completed"}}},
    ]


class AppServerProjectorTests(unittest.TestCase):
    def test_projects_exact_control_and_builds_tool_response(self):
        projector = FreshControlProjector(prompt=PROMPT, nonce=NONCE, thread_id="t1", turn_id="v1")
        for message in rpc_stream():
            if message.get("method") == "item/tool/call":
                self.assertEqual(
                    projector.tool_response(message),
                    {"id": 60, "result": {"contentItems": [{"type": "inputText", "text": NONCE}],
                                           "success": True}},
                )
        # Runtime observations must arrive before terminal completion in a real run.
        projector = FreshControlProjector(prompt=PROMPT, nonce=NONCE, thread_id="t1", turn_id="v1")
        normalizer = TrialNormalizer()
        normalizer.consume({"method": "trial/preflight", "params": {"isolated_home_ready": True}})
        messages = rpc_stream()
        for message in messages[:-1]:
            for projected in projector.project(message):
                normalizer.consume(projected)
        for projected in projector.project(messages[-1]):
            normalizer.consume(projected)
        self.assertEqual(normalizer.public_evidence()["transcript"]["event_count"], 4)

    def test_rejects_wrong_nonce_argument(self):
        projector = FreshControlProjector(prompt=PROMPT, nonce=NONCE, thread_id="t1", turn_id="v1")
        message = rpc_stream()[1]
        message["params"]["arguments"] = {"text": "wrong"}
        with self.assertRaisesRegex(NormalizationError, "did not equal nonce"):
            projector.project(message)

    def test_rejects_extra_completed_item(self):
        projector = FreshControlProjector(prompt=PROMPT, nonce=NONCE, thread_id="t1", turn_id="v1")
        with self.assertRaisesRegex(NormalizationError, "unexpected completed item"):
            projector.project({"method": "item/completed",
                               "params": {"threadId": "t1", "turnId": "v1",
                                          "item": {"type": "commandExecution"}}})

    def test_rejects_cross_turn_event(self):
        projector = FreshControlProjector(prompt=PROMPT, nonce=NONCE, thread_id="t1", turn_id="v1")
        message = rpc_stream()[0]
        message["params"]["turnId"] = "other"
        with self.assertRaisesRegex(NormalizationError, "different thread or turn"):
            projector.project(message)

    def test_rejects_mismatched_completion_id(self):
        projector = FreshControlProjector(prompt=PROMPT, nonce=NONCE, thread_id="t1", turn_id="v1")
        projector.project(rpc_stream()[1])
        message = rpc_stream()[2]
        message["params"]["item"]["id"] = "other"
        with self.assertRaisesRegex(NormalizationError, "completion id"):
            projector.project(message)


if __name__ == "__main__":
    unittest.main()
