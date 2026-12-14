"""Calibrate expert placement on local text, then compare persistent single-stream runs."""
import contextlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

import a100


def calibrate(pack, tok, texts, dest):
    segments = []
    for text in texts:
        ids = tok.encode(text, parse_special=False)
        for j in range(0, len(ids), 2048):
            if len(ids[j:j+2048]) >= 16:
                segments.append(dict(name=str(len(segments)), ids=ids[j:j+2048]))
    if not segments:
        raise ValueError("Provide calibration text of at least 16 tokens")
    profile = dest / "routing-1214.bin"
    with tempfile.TemporaryDirectory() as tmp:
        corpus = Path(tmp) / "ids.json"
        corpus.write_text(json.dumps(segments))
        a100.run(a100.EXE, "--pack", pack, "--gpus", "0", "--dspark", "none",
                 "--max-context", "8192", "--reserve-mib", "1536", "--window", "512",
                 "--profile-run", corpus, "--expert-profile", profile,
                 env=dict(os.environ, DS4_STREAM="0"))
    counts = profile.read_bytes()
    if len(counts) != 40 * 384 * 4 or not any(counts):
        raise RuntimeError("Invalid 1214 routing profile")
    return profile


@contextlib.contextmanager
def engine(pack, profile, stream, log):
    cmd = [a100.EXE, "--pack", pack, "--serve", "--gpus", "0", "--max-context", "8192",
           "--reserve-mib", "1536", "--window", "16", "--dspark", "none",
           "--expert-profile", profile, "--profile-readonly"]
    with log.open("w") as err, subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True,
            bufsize=1, env=dict(os.environ, DS4_STREAM=str(stream))) as proc:
        try:
            for line in proc.stdout:
                if line.startswith("READY"):
                    break
            else:
                raise RuntimeError(f"Engine failed to start. See {log}")
            yield proc
        finally:
            if proc.poll() is None:
                with contextlib.suppress(BrokenPipeError):
                    print("QUIT", file=proc.stdin, flush=True)
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    proc.kill()


def request(proc, ids, limit=128):
    if not ids or limit < 1 or len(ids) + limit > 8192:
        raise ValueError("Invalid prompt or generation length")
    print("GEN", limit, "temperature=0", ",".join(map(str, ids)), file=proc.stdin, flush=True)
    output, stats = [], {}
    for line in proc.stdout:
        words = line.split()
        if not words:
            continue
        if words[0] == "ERR":
            raise RuntimeError(line)
        if words[0] == "T":
            output.append(int(words[1]))
        if words[0] == "STAT":
            stats = dict(field.split("=", 1) for field in words[1:] if "=" in field)
        if words[0] == "DONE":
            ms = float(words[4])
            if (int(words[1]) != len(output) or words[5] not in ("stop", "length")
                    or not math.isfinite(ms) or ms <= 0 or not output):
                raise RuntimeError(line)
            return dict(ids=output, prefill_ms=float(words[3]), decode_ms=ms, stats=stats,
                        decode_tps=(len(output) - 1) * 1000 / ms)
    raise RuntimeError("Unexpected engine exit")


def encode(tok, prompt):
    return (tok.encode("<｜begin▁of▁sentence｜><｜User｜>", parse_special=True)
            + tok.encode(prompt, parse_special=False)
            + tok.encode("<｜Assistant｜></think>", parse_special=True))


def choose(rows):
    base = rows["baseline"]
    eligible = {}
    for name, runs in rows.items():
        if len(runs) != len(base) or any(a["ids"] != b["ids"] for a, b in zip(runs, base)):
            continue
        if name.endswith("stream") and not any(float(r["stats"].get("pcie", 0)) > 0 for r in runs):
            continue
        eligible[name] = statistics.median(r["decode_tps"] for r in runs)
    best = max(eligible, key=eligible.get)
    return (best if eligible[best] > eligible["baseline"] * 1.03 else "baseline"), eligible


def benchmark(pack, texts=()):
    dest = Path(tempfile.mkdtemp(prefix="a100-", dir=pack.parent))
    print("Results", dest, flush=True)
    tok = a100.smoke.tokenizer(pack)
    variants = {"baseline": ("none", 0), "stream": ("none", 1)}
    if texts:
        path = calibrate(pack, tok, texts, dest)
        variants.update(profile=(path, 0), profile_stream=(path, 1))
    rows = {}
    for name, (profile, stream) in variants.items():
        rows[name] = []
        with engine(pack, profile, stream, dest / f"{name}.log") as proc:
            for trial in range(4):
                for i, prompt in enumerate(a100.PROMPTS):
                    row = request(proc, encode(tok, prompt))
                    if len(row["ids"]) < 64:
                        raise RuntimeError("Short generation, inspect engine log")
                    row["text"] = tok.decode(row["ids"])
                    (dest / f"{name}-{trial}-{i}.json").write_text(json.dumps(row))
                    if trial:
                        rows[name].append(row)
                        print(name, i, round(row["decode_tps"], 2), row["stats"], flush=True)
    best, rates = choose(rows)
    result = dict(selected=best, eligible_median_tps=rates, target=100,
                  excluded=sorted(set(rows) - set(rates)), revision=a100.MODEL["revision"])
    (dest / "result.json").write_text(json.dumps(result, indent=2))
    print(result)
    return variants[best], dest
