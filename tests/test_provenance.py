from __future__ import annotations

import hashlib
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).parents[1]


class ProvenanceTests(unittest.TestCase):
    def test_frozen_syne_contract_matches_declared_hashes(self):
        provenance = json.loads((ROOT / "PROVENANCE.json").read_text())
        files = provenance["syne_contract"]["files"]
        actual = {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((ROOT / "contract").rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts
        }
        self.assertEqual(actual, files)


if __name__ == "__main__":
    unittest.main()
