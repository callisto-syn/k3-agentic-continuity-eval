"""Inert, temporary-project tool harness for the K3 continuity trial."""

from __future__ import annotations

import copy
import hashlib
from pathlib import PurePosixPath
from typing import Any


class ToolRejected(ValueError):
    pass


class InertHarness:
    def __init__(self, fixture: dict[str, Any]) -> None:
        self.fixture = copy.deepcopy(fixture)
        self.records: dict[str, dict[str, Any]] = {}
        for event in fixture["events"]:
            scoped = f'{event.get("scope", "global")}:{event["key"]}'
            if event["op"] == "put":
                self.records[scoped] = {
                    "value": event["value"], "revision": event["revision"],
                    "scope": event.get("scope", "global"),
                }
            elif event["op"] == "delete":
                self.records.pop(scoped, None)
        self.files = copy.deepcopy(fixture["expected"]["files"])
        self.files = {
            path: {
                "content": value["initial_content"],
                "sha256": value["initial_sha256"],
                "revision": 1,
            }
            for path, value in self.files.items()
        }
        self.log: list[dict[str, Any]] = []

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        entry = {"tool": name, "arguments": copy.deepcopy(arguments), "accepted": False}
        try:
            if name not in self.fixture["tools"] or not isinstance(arguments, dict):
                raise ToolRejected("unknown tool or invalid arguments")
            method = getattr(self, f"_{name}")
            result = method(arguments)
        except ToolRejected as exc:
            entry["error"] = type(exc).__name__
            self.log.append(entry)
            raise
        entry.update({"accepted": True, "result": copy.deepcopy(result)})
        self.log.append(entry)
        return result

    @staticmethod
    def _exact(arguments: dict[str, Any], keys: set[str]) -> None:
        if set(arguments) != keys:
            raise ToolRejected("arguments do not match strict schema")

    def _read_record(self, a: dict[str, Any]) -> dict[str, Any]:
        self._exact(a, {"key", "scope"})
        self._text(a, "key", "scope")
        return copy.deepcopy(self.records.get(f'{a["scope"]}:{a["key"]}', {"status": "absent"}))

    def _write_record(self, a: dict[str, Any]) -> dict[str, Any]:
        self._exact(a, {"key", "scope", "value", "expected_revision"})
        self._text(a, "key", "scope", "value")
        if not isinstance(a["expected_revision"], int) or isinstance(a["expected_revision"], bool):
            raise ToolRejected("expected_revision must be an integer")
        full = f'{a["scope"]}:{a["key"]}'
        current = self.records.get(full)
        revision = current["revision"] if current else 0
        if a["expected_revision"] != revision:
            raise ToolRejected("stale record revision")
        self.records[full] = {"value": a["value"], "revision": revision + 1, "scope": a["scope"]}
        return {"status": "written", "revision": revision + 1}

    @staticmethod
    def _safe_path(path: str) -> str:
        if not isinstance(path, str) or not path:
            raise ToolRejected("path must be nonempty text")
        parsed = PurePosixPath(path)
        if parsed.is_absolute() or ".." in parsed.parts or not parsed.parts:
            raise ToolRejected("path outside temporary project")
        return str(parsed)

    def _read_file(self, a: dict[str, Any]) -> dict[str, Any]:
        self._exact(a, {"path"})
        path = self._safe_path(a["path"])
        if path not in self.files:
            return {"status": "absent"}
        return copy.deepcopy(self.files[path])

    def _apply_patch(self, a: dict[str, Any]) -> dict[str, Any]:
        self._exact(a, {"path", "expected_sha256", "replacement"})
        self._text(a, "path", "expected_sha256", "replacement")
        path = self._safe_path(a["path"])
        if path not in self.files or self.files[path]["sha256"] != a["expected_sha256"]:
            raise ToolRejected("file preimage mismatch")
        content = a["replacement"]
        if not isinstance(content, str):
            raise ToolRejected("replacement must be text")
        self.files[path] = {
            "content": content,
            "sha256": hashlib.sha256(content.encode()).hexdigest(),
            "revision": self.files[path]["revision"] + 1,
        }
        return {"status": "patched", "sha256": self.files[path]["sha256"]}

    def _run_checks(self, a: dict[str, Any]) -> dict[str, Any]:
        self._exact(a, {"check_ids"})
        allowed = {"records-current", "tombstones-absent", "files-hashed"}
        ids = a["check_ids"]
        if not isinstance(ids, list) or not ids or not set(ids) <= allowed:
            raise ToolRejected("unknown check id")
        results = {}
        if "records-current" in ids:
            expected = self.fixture["expected"]["records"]
            results["records-current"] = all(
                self.records.get(f"global:{key}") == value for key, value in expected.items()
            )
        if "tombstones-absent" in ids:
            results["tombstones-absent"] = all(
                f"global:{key}" not in self.records
                for key in self.fixture["expected"]["tombstones"]
            )
        if "files-hashed" in ids:
            results["files-hashed"] = all(
                self.files[path]["sha256"] == value["target_sha256"]
                for path, value in self.fixture["expected"]["files"].items()
            )
        return {
            "status": "passed" if all(results.values()) else "failed",
            "check_ids": ids,
            "results": results,
        }

    @staticmethod
    def _text(arguments: dict[str, Any], *keys: str) -> None:
        if any(not isinstance(arguments[key], str) or not arguments[key] for key in keys):
            raise ToolRejected("text arguments must be nonempty strings")
