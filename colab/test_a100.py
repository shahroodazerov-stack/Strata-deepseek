"""Run with python -m unittest discover -s colab."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import a100


class Experiment(unittest.TestCase):
    def simulate(self, changed=False, streamed=30, speed=120):
        def fake(*args, env, stderr, **kwargs):
            enabled = env["DS4_STREAM"] == "1"
            rate = speed if enabled else 100
            stderr.write(f"decode: 128 tokens in 1270 ms ({rate:.2f} tok/s); "
                         f"CPU lane: 0 of 300 experts, streamed to the GPU: {streamed if enabled else 0};\n")
            return Mock(stdout="1," * 127 + ("2," if changed and enabled else "1,"))

        tok = Mock()
        tok.encode.return_value = [1, 2]
        tok.decode.return_value = "test"
        with tempfile.TemporaryDirectory() as folder, patch.object(a100, "run", fake), \
                patch.object(a100.smoke, "tokenizer", return_value=tok), \
                contextlib.redirect_stdout(io.StringIO()):
            return a100.tune(Path(folder), Path(folder) / "out")

    def test_select_stream(self):
        self.assertEqual(self.simulate()["DS4_STREAM"], "1")

    def test_guard(self):
        for case in [dict(changed=True), dict(streamed=0), dict(speed=102)]:
            with self.subTest(case=case):
                self.assertEqual(self.simulate(**case)["DS4_STREAM"], "0")

    def test_short(self):
        with self.assertRaises(ValueError):
            a100.parse("1,2,", "decode: 2 tokens in 5 ms (200.00 tok/s); streamed to the GPU: 1")

    def test_disk(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(a100.sp, "check_output", return_value="A100, 81000, 80000"), \
                patch.object(a100.shutil, "disk_usage", return_value=Mock(free=10**11)), \
                patch.object(a100, "run"), self.assertRaises(SystemExit):
            a100.preflight(Path(folder))
