"""Single-stream DeepSeek 1214 experiment. Run from the repository root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess as sp
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TOOLS = ROOT / "tools/dsv41"
sys.path.insert(0, str(TOOLS))
import smoke

MODEL = json.loads((HERE / "iq1.json").read_text())
TEMPLATE = "fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910"
EXE = ROOT / "build-a100/strata-dsv41"
PROMPTS = [
    "Write Python code implementing a red-black tree with insert, delete and unit tests.",
    "Explain the proof of the prime number theorem in detail, starting with the zeta function.",
]
MODES = {"baseline": "0", "stream": "1"}


def run(*args, **kw):
    return sp.run(args, check=True, text=True, **kw)


def preflight(root):
    gpu = sp.check_output(["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
                           "--format=csv,noheader,nounits"], text=True).strip()
    print(gpu, flush=True)
    if "\n" in gpu or "A100" not in gpu or int(gpu.split(",")[1]) < 76000:
        raise SystemExit("Select one A100 80 GB runtime")
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    missing = sum(n for f, (n, _) in MODEL["files"].items()
                  if not (root / f).exists() or (root / f).stat().st_size != n)
    print("Available disk GB", free / 1e9, "remaining checkpoint GB", missing / 1e9)
    run("free", "-h")
    if free < missing + 10_000_000_000:
        raise SystemExit("Insufficient local disk for this checkpoint and build")


def download(root):
    from huggingface_hub import hf_hub_download
    for f, (size, digest) in MODEL["files"].items():
        path = Path(hf_hub_download(MODEL["repo"], f, revision=MODEL["revision"], local_dir=root))
        sha = hashlib.sha256()
        with path.open("rb") as src:
            for block in iter(lambda: src.read(8 << 20), b""):
                sha.update(block)
        if path.stat().st_size != size or sha.hexdigest() != digest:
            raise ValueError(f"Checkpoint integrity failure in {path}")


def pack_model(folder):
    run(sys.executable, TOOLS / "pack_gguf.py", "--model", folder, "--shards",
        *(Path(f).name for f in MODEL["files"]))
    pack = folder / "maya-ds4"
    template = (pack / "tokenizer/chat_template.jinja").read_bytes()
    if hashlib.sha256(template).hexdigest() != TEMPLATE:
        raise ValueError("Unexpected 1214 chat template")
    roles = set()
    for line in (pack / "tensors.txt").read_text().splitlines():
        fields = line.split()
        if fields[0] == "t" and ".ffn.experts." in fields[1]:
            roles.add(fields[1])
    expected = {f"layers.{l}.ffn.experts.{e}.w{w}.weight"
                for l in range(40) for e in range(384) for w in (1, 2, 3)}
    if roles != expected:
        raise ValueError(f"Unexpected expert mapping ({len(roles)} tensors)")
    return pack


def parse(out, err):
    ids = [int(i) for i in out.strip().splitlines()[-1].strip(",").split(",")]
    match = re.search(r"decode: (\d+) tokens in [\d.]+ ms \(([\d.]+) tok/s\).*?streamed to the GPU: (\d+)", err)
    if not match or int(match[1]) != len(ids) or len(ids) < 64 or float(match[2]) <= 0:
        raise ValueError("Missing or short decode. Inspect the engine log")
    return ids, float(match[2]), int(match[3])


def tune(pack, dest):
    tok = smoke.tokenizer(pack)
    results = {m: [] for m in MODES}
    valid = True
    active = False
    dest.mkdir(parents=True, exist_ok=False)
    for i, prompt in enumerate(PROMPTS):
        ids = tok.encode(smoke.PROMPT.replace("What is the capital of France? Answer in one short sentence.", prompt),
                         parse_special=True)
        inp = dest / f"input-{i}.txt"
        inp.write_text(",".join(map(str, ids)))
        reference = None
        for trial in range(3):
            for mode in (list(MODES) if trial % 2 == 0 else list(reversed(MODES))):
                tag = dest / f"{i}-{trial}-{mode}"
                with tag.with_suffix(".log").open("w") as log:
                    r = run(EXE, "--pack", pack, "--ids", "@" + str(inp), "--n", "128",
                            "--max-context", "8192", "--dspark", "none", "--profile-readonly",
                            "--gpus", "0", "--reserve-mib", "1536", "--window", "16",
                            env=dict(os.environ, DS4_STREAM=MODES[mode], DS4_TOKLOG="1"),
                            stdout=sp.PIPE, stderr=log)
                output, rate, streamed = parse(r.stdout, tag.with_suffix(".log").read_text())
                tag.with_suffix(".json").write_text(json.dumps(dict(ids=output, text=tok.decode(output),
                                                                    decode_tps=rate, streamed=streamed)))
                print(tag.name, rate, "tok/s", streamed, "experts streamed", flush=True)
                if reference is None:
                    reference = output
                valid &= output == reference
                if trial:
                    results[mode].append(rate)
                    active |= mode == "stream" and streamed > 0
    med = {k: statistics.median(v) for k, v in results.items()}
    best = "stream" if valid and active and med["stream"] > med["baseline"] * 1.03 else "baseline"
    report = dict(stream_active=active, median_decode_tps=med, exact_match=valid, target_tps=100,
                  selected=best, DS4_STREAM=MODES[best], revision=MODEL["revision"])
    (dest / "result.json").write_text(json.dumps(report, indent=2))
    print(dest, report)
    return report


def generate(pack, report, prompt):
    tok = smoke.tokenizer(pack)
    ids = tok.encode("<｜begin▁of▁sentence｜><｜User｜>" + prompt + "<｜Assistant｜></think>",
                     parse_special=True)
    if len(ids) > 7680:
        raise ValueError("Prompt exceeds 7680 tokens")
    result = run(EXE, "--pack", pack, "--ids", ",".join(map(str, ids)), "--n", "512",
                 "--max-context", "8192", "--dspark", "none", "--profile-readonly",
                 "--gpus", "0", "--reserve-mib", "1536", "--window", "16",
                 env=dict(os.environ, DS4_STREAM=report["DS4_STREAM"]), stdout=sp.PIPE)
    print(tok.decode([int(x) for x in result.stdout.strip().splitlines()[-1].strip(",").split(",")]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("/content/ds1214"))
    p.add_argument("--prompt", help="Generate after tuning using the selected mode")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    root = args.root.resolve()
    preflight(root)
    if args.check:
        return
    run("bash", ROOT / "packaging/build_dsv41_cuda.sh",
        env=dict(os.environ, CUDA="/usr/local/cuda", ARCH="80-real", B=str(EXE.parent), JOBS="3"))
    download(root)
    pack = pack_model(root / "IQ1_M")
    run(EXE, "--pack", pack, "--pack-info")
    run(sys.executable, TOOLS / "smoke.py", "--exe", EXE, "--pack", pack, "--gpus", "0",
        env=dict(os.environ, DS4_STREAM="0"))
    report = tune(pack, Path(tempfile.mkdtemp(dir=root)) / "benchmark")
    if args.prompt:
        generate(pack, report, args.prompt)


if __name__ == "__main__":
    main()
