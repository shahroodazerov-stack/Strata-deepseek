"""Compare teacher-forced next-token predictions at decode window 1."""
import json
import math
import os
from pathlib import Path
import statistics
import tempfile

import a100

HOLDOUT = [
    "For a fair six-sided die, the probability of rolling an even number is three out of six, or one half.",
    "def binary_search(values, x):\n    lo, hi = 0, len(values)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if values[mid] < x:\n            lo = mid + 1\n        else:\n            hi = mid\n    return lo",
    "太阳系中最大的行星是木星。它的主要成分是氢和氦，没有像地球一样的固体表面。",
]


def compare(base, trial):
    if not base or len(base) != len(trial):
        raise ValueError("Score lengths differ or no scores")
    gaps = []
    changed = 0
    for a, b in zip(base, trial):
        if a[:2] != b[:2]:
            raise ValueError("Different positions or target token IDs")
        delta = float(a[2]) - float(b[2])
        if not math.isfinite(delta):
            raise ValueError("Nonfinite log probability")
        gaps.append(delta)
        changed += a[3] != b[3]
    return dict(positions=len(base), top1_changes=changed, mean_nll_delta=statistics.mean(gaps),
                max_abs_logp_delta=max(map(abs, gaps)))


def validate(pack, variant, dest, texts=HOLDOUT):
    if variant == ("none", 0):
        return variant
    tok = a100.smoke.tokenizer(pack)
    segments = [dict(name=str(i), ids=tok.encode(t, parse_special=False)) for i, t in enumerate(texts)]
    if any(not 2 <= len(s["ids"]) <= 8192 for s in segments):
        raise ValueError("Each holdout needs 2 to 8192 tokens")
    with tempfile.TemporaryDirectory() as tmp:
        ids = Path(tmp) / "ids.json"
        ids.write_text(json.dumps(segments))
        scores = []
        for i, (profile, stream) in enumerate([("none", 0), variant]):
            out = Path(tmp) / f"{i}.tsv"
            a100.run(a100.EXE, "--pack", pack, "--score", ids, "--score-out", out,
                     "--max-context", "8192", "--reserve-mib", "1536", "--gpus", "0",
                     "--dspark", "none", "--expert-profile", profile, "--profile-readonly",
                     "--window", "1", env=dict(os.environ, DS4_STREAM=str(stream), DS4_SCORE_PREFIX="0"))
            rows = [line.split("\t") for line in out.read_text().splitlines()]
            if len(rows) != sum(len(s["ids"]) - 1 for s in segments):
                raise ValueError("Incomplete score output")
            scores.append(rows)
    report = compare(*scores)
    ok = report["top1_changes"] == 0 and report["max_abs_logp_delta"] <= 0.01
    report["accepted"] = ok
    (dest / "quality.json").write_text(json.dumps(report, indent=2))
    print(report)
    return variant if ok else ("none", 0)
