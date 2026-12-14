import io
import unittest
from types import SimpleNamespace

import warm


class Warm(unittest.TestCase):
    def test_decode(self):
        proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(
            "T 9\nT 12\nT 11\nSTAT pcie=2.000 engram_ms=0.013\nDONE 3 2 987 20 length 0 0 0 0 0\n"))
        row = warm.request(proc, [72, 65])
        self.assertEqual(proc.stdin.getvalue(), "GEN 128 temperature=0 72,65\n")
        self.assertEqual(row["decode_tps"], 100)
        self.assertEqual(row["stats"]["pcie"], "2.000")

    def test_failure(self):
        for msg in ["ERR invalid", "", "T 7\nDONE 1 2 10 1 cancel", "T 8\nDONE 2 2 1 1 stop"]:
            with self.subTest(msg=msg), self.assertRaises(RuntimeError):
                warm.request(SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(msg)), [1])

    def test_placement(self):
        base = dict(ids=[1, 3], stats={}, decode_tps=90)
        rows = dict(baseline=[base], stream=[dict(base, decode_tps=103)],
                    profile=[dict(base, decode_tps=95)],
                    profile_stream=[dict(base, ids=[1, 4], stats={"pcie": "3"}, decode_tps=110)])
        self.assertEqual(warm.choose(rows), ("profile", {"baseline": 90, "profile": 95}))
