"""Integration test. Fetch only GGUF headers into disposable sparse files, never run inference."""
import argparse
import hashlib
from pathlib import Path
import tempfile
import urllib.request

import a100


def inspect(engine=None):
    with tempfile.TemporaryDirectory() as tmp:
        for name, (size, digest) in a100.MODEL["files"].items():
            shard = Path(tmp) / name
            shard.parent.mkdir(exist_ok=True)
            url = "https://huggingface.co/{repo}/resolve/{revision}/".format(**a100.MODEL) + name
            count = min(6_000_001, size)
            req = urllib.request.Request(url, headers={"Range": f"bytes=0-{count-1}"})
            with urllib.request.urlopen(req, timeout=60) as response:
                data = response.read(count)
            if len(data) != count or not data.startswith(b"GGUF"):
                raise ValueError(f"Invalid GGUF header for {name}")
            if count == size and hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("First shard hash mismatch")
            with shard.open("wb") as f:
                f.write(data)
                f.truncate(size)
        pack = a100.pack_model(Path(tmp) / "IQ1_M")
        tok = a100.smoke.tokenizer(pack)
        ids = tok.encode(a100.smoke.PROMPT, parse_special=True)
        if len(ids) != 17:
            raise ValueError("Smoke prompt token count changed")
        if engine:
            a100.run(engine.resolve(), "--pack", pack, "--pack-info")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", type=Path)
    inspect(parser.parse_args().engine)
