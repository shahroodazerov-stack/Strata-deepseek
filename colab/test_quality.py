import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import quality


class Quality(unittest.TestCase):
    def test_corrupt(self):
        first = [["0", "7", "-0.3", "3"]]
        for bad in [[], [["0", "6", "-0.3", "3"]], [["0", "7", "nan", "3"]]]:
            with self.assertRaises(ValueError):
                quality.compare(first, bad)

    def test_fallback(self):
        for top, logp, accept in [(3, -0.305, True), (4, -0.3, False), (3, -0.32, False)]:
            def score(*args, env):
                out = args[args.index("--score-out") + 1]
                row = (logp, top) if env["DS4_STREAM"] == "1" else (-0.3, 3)
                out.write_text("0\t7\t%f\t%d\n" % row)

            with tempfile.TemporaryDirectory() as tmp, patch.object(quality.a100, "run", score), \
                    patch.object(quality.a100.smoke, "tokenizer") as tok:
                tok.return_value.encode.return_value = [3, 7]
                variant = quality.validate(Path(tmp), ("none", 1), Path(tmp), ["a b"])
                self.assertEqual(variant[1], int(accept))
