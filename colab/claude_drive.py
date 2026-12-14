# DeepSeek V4.1 Flash 1214 IQ1_M + Strata + Claude Code | one Google Colab cell
MODE = "download"  # auto = cache on Drive and launch. download = CPU runtime, Drive only
DRIVE_SPACE_CONFIRMED = False  # only override if Drive web storage confirms enough space
CONTEXT = 32768
API_PORT, TERM_PORT = 18085, 17681
ALLOW_DRIVE_ENGRAM = False  # experimental, very slow random reads. Needs ~131 GB local
STREAM_EXPERTS = False     # leave off until benchmarked
BRANCH = "deepseek-1214-performance"
COMMIT = "11e3b9714378a19bf3626d94a7d0173927e31a1f"
MODEL_ID = "deepseek-v4.1-flash-1214"
import hashlib, html, json, os, shutil, signal, socket, subprocess as sp, sys, time
from pathlib import Path
import requests
from google.colab import drive, output
from IPython.display import HTML, display
from tqdm.auto import tqdm

ROOT = Path("/content/drive/MyDrive/ClaudeCode-DeepSeek1214")
WORK, STATE, LOG = [ROOT / n for n in ("workspace", "claude-state", "logs")]
CACHE = ROOT / "models/1214-IQ1_M"
LOCAL = Path("/content/ds1214-local")
SRC = LOCAL / ("Strata-" + COMMIT[:10])
BASE = f"http://127.0.0.1:{API_PORT}"
BLOCK = 8 * 1024**2

def run(*args, **kw):
    return sp.run(args, check=True, text=True, **kw)

def stop_deepseek():
    for p in reversed(globals().get("_ds_children", [])):
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(30)
            except sp.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
            except ProcessLookupError:
                pass

def start(cmd, cwd, env, logfile):
    with logfile.open("w") as out:
        p = sp.Popen(cmd, cwd=cwd, env=env, stdout=out, stderr=sp.STDOUT, start_new_session=True)
    _ds_children.append(p)
    return p

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(BLOCK), b""):
            h.update(b)
    return h.hexdigest()

def transfer(url, dst, size, sha):
    # A closed partial file can resume on the next run. Never append a full 200 response.
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.stat().st_size != size:
            raise ValueError(f"Unexpected existing file size. Rename {dst} and rerun.")
        return
    tmp = dst.with_suffix(".gguf.part")
    for attempt in range(7):
        pos = tmp.stat().st_size if tmp.exists() else 0
        if pos == size:
            break
        if pos > size:
            raise ValueError(f"Oversized partial file {tmp}")
        try:
            headers = {"Accept-Encoding":"identity", "Range":f"bytes={pos}-"}
            if attempt:
                headers["Cache-Control"] = "no-cache"
            params = {"download":"true","retry":str(time.time_ns())} if attempt else None
            with requests.get(url, params=params, headers=headers, stream=True, timeout=(30,180)) as r:
                if r.status_code in (401,403,404) and attempt >= 1:
                    raise RuntimeError(f"HTTP {r.status_code} for {dst.name} after refreshing the link. "
                                       "Drive files retained. Check the pinned model source.")
                r.raise_for_status()
                if r.status_code == 206:
                    if r.headers.get("Content-Range") != f"bytes {pos}-{size-1}/{size}":
                        raise ValueError("Unexpected HTTP byte range")
                elif pos or r.status_code != 200:
                    raise ValueError("Server did not honor resume. Partial file retained.")
                with tmp.open("ab" if pos else "wb") as f, tqdm(total=size, initial=pos,
                        unit="B", unit_scale=True, desc=dst.name[-20:]) as bar:
                    for b in r.iter_content(BLOCK):
                        f.write(b)
                        bar.update(len(b))
            if tmp.stat().st_size == size:
                break
        except requests.RequestException as exc:
            if attempt == 6:
                raise RuntimeError(f"Failed to download {dst.name}. Partial data retained.") from None
            code = exc.response.status_code if exc.response is not None else type(exc).__name__
            print("Transfer interrupted, refreshing link", code)
            time.sleep(min(60, 2**attempt))
    if tmp.stat().st_size != size:
        raise IOError(f"Incomplete download. Rerun to resume {tmp}")
    print("Checking SHA-256", dst.name)
    if digest(tmp) != sha:
        raise ValueError(f"Checksum mismatch. Rename {tmp} before retrying.")
    tmp.replace(dst)

def stage(src, dst, sha, remote):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        dst.unlink()
    if dst.exists() and digest(dst) == sha:
        return
    if remote:
        if digest(src) != sha:
            raise ValueError(f"Drive checksum mismatch for {src}")
        if dst.exists():
            raise ValueError(f"Unexpected local file {dst}")
        dst.symlink_to(src)
        return
    tmp = dst.with_suffix(".local-part")
    h = hashlib.sha256()
    with src.open("rb") as f, tmp.open("wb") as g, tqdm(total=src.stat().st_size,
            unit="B", unit_scale=True, desc="Drive → SSD") as bar:
        for b in iter(lambda: f.read(BLOCK), b""):
            h.update(b)
            g.write(b)
            bar.update(len(b))
    if h.hexdigest() != sha:
        raise ValueError(f"Drive checksum mismatch for {src}. Rename it and rerun.")
    tmp.replace(dst)

def engine_config(exe, pack):
    return dict(exe=str(exe), cwd=str(SRC), arch="deepseek41", model_name=MODEL_ID,
                tokenizer=str(pack/"tokenizer"), port=API_PORT, engine_ready_s=5400,
                log=str(LOG/"engine.log"), lib_dirs=["/usr/local/cuda/lib64"],
                args=["--pack", str(pack), "--gpus", "0", "--max-context", str(CONTEXT),
                      "--eos","1","--vision","off","--dspark","none","--reserve-mib","1536"],
                env={"DS4_STREAM":str(int(STREAM_EXPERTS)), "STRATA_DS4_RAM_SKIP_W":"0",
                     "STRATA_DS4_DISK_SKIP_W":"0"})

def ready(proc, port, logfile, seconds, api=False):
    until = time.monotonic() + seconds
    while time.monotonic() < until and proc.poll() is None:
        try:
            if api:
                r = requests.get(BASE+"/v1/models",timeout=5)
                if r.ok and any(x["id"] == MODEL_ID for x in r.json()["data"]):
                    return
            else:
                with socket.create_connection(("127.0.0.1", port),timeout=2):
                    return
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(2)
    raise RuntimeError(f"Startup failed. See {logfile}\n"+logfile.read_text(errors="replace")[-1800:])

def main():
    global _ds_children
    if MODE not in ("auto","download"):
        raise ValueError("Choose auto or download")
    if not Path("/content/drive/MyDrive").is_dir():
        drive.mount("/content/drive")
    for folder in (WORK, STATE, LOG, CACHE, LOCAL):
        folder.mkdir(parents=True, exist_ok=True)
    if not SRC.exists():
        run("git","clone","--single-branch","--branch",BRANCH,"--no-checkout",
            "https://github.com/shahroodazerov-stack/Strata-deepseek.git",SRC)
        run("git","-C",SRC,"checkout","--detach",COMMIT)
    if sp.check_output(["git","-C",SRC,"rev-parse","HEAD"],text=True).strip() != COMMIT:
        raise RuntimeError(f"Expected {COMMIT} in {SRC}. Use a fresh runtime.")
    manifest = json.loads((SRC/"colab/iq1.json").read_text())
    files = manifest["files"]
    missing = 0
    for f, (n, _) in files.items():
        dst = CACHE / f
        part = dst.with_suffix(".gguf.part")
        if dst.exists() and dst.stat().st_size != n:
            raise ValueError(f"Unexpected file size. Rename {dst} and rerun.")
        if not dst.exists():
            missing += max(0, n - (part.stat().st_size if part.exists() else 0))
    free = shutil.disk_usage(CACHE).free
    print(f"Drive cache {CACHE} | {missing/1e9:.2f} GB remaining | {free/1e9:.2f} GB reported free")
    if free < missing and not DRIVE_SPACE_CONFIRMED:
        raise RuntimeError("Insufficient reported Drive storage. Check https://one.google.com/storage "
                           "and free space first. Set DRIVE_SPACE_CONFIRMED=True only if the mount "
                           "underreports your actual free space.")
    if MODE == "auto":
        stop_deepseek()
        _ds_children = []
        for port in (API_PORT, TERM_PORT):
            with socket.socket() as sock:
                if sock.connect_ex(("127.0.0.1",port)) == 0:
                    raise RuntimeError(f"Port {port} already in use")
        info = sp.check_output(["nvidia-smi","--query-gpu=name,memory.total,compute_cap",
                               "--format=csv,noheader,nounits"],text=True).strip()
        print(info)
        if "\n" in info or "A100" not in info or int(info.split(",")[1]) < 76000:
            raise RuntimeError("Choose a single A100 80 GB or use MODE='download'")
        run("free","-h")
        space = shutil.disk_usage(LOCAL).free
        need = sum(n for f,(n,_) in files.items() if not (LOCAL/f).is_file() or (LOCAL/f).is_symlink())
        mixed = space < need + 10_000_000_000
        large = max(files,key=lambda f: files[f][0])
        if mixed and (not ALLOW_DRIVE_ENGRAM or space < need - (0 if (LOCAL/large).is_file()
                and not (LOCAL/large).is_symlink() else files[large][0]) + 10_000_000_000):
            raise RuntimeError(f"Local disk free {space/1e9:.1f} GB. Need {(need+1e10)/1e9:.1f} GB. "
                               "Use download mode for Drive only, or try ALLOW_DRIVE_ENGRAM with 131 GB local.")
        print("Storage:", "Engram on Drive (experimental)" if mixed else "local SSD with Drive backup")
        run(sys.executable,"-m","pip","install","-q","cmake>=3.24,<4","ninja","regex","jinja2","pyyaml","psutil")
        run("bash",SRC/"packaging/build_dsv41_cuda.sh",cwd=SRC,
            env=dict(os.environ,CUDA="/usr/local/cuda",ARCH="80-real",B=str(SRC/"build-a100"),JOBS="3"))
        sys.path.insert(0,str(SRC/"colab"))
        import a100
        run(a100.EXE,"--version")
        # Validate the actual local pack below, including when all shards are cached.
    for f,(n,sha) in files.items():
        dst = CACHE/f
        existed = dst.exists()
        transfer("https://huggingface.co/{repo}/resolve/{revision}/".format(**manifest)+f,dst,n,sha)
        if MODE == "auto":
            stage(dst,LOCAL/f,sha,mixed and f == large)
        elif existed and digest(dst) != sha:
            raise ValueError(f"Drive checksum mismatch for {dst}")
    if MODE == "download":
        print("Verified Drive cache. Allow Drive to finish syncing before disconnecting.")
        return
    pack = a100.pack_model(LOCAL/"IQ1_M")
    run(a100.EXE,"--pack",pack,"--pack-info")
    cfg = LOCAL/"server.json"
    cfg.write_text(json.dumps(engine_config(a100.EXE,pack)))
    print("Loading DeepSeek. Check", LOG/"engine.log")
    server = start([sys.executable,"-u",SRC/"serve/server.py","--engine","strata","--config",cfg,
                    "--host","127.0.0.1","--port",str(API_PORT),"--parallel","1","--no-api-key",
                    "--fit-max-tokens"],SRC,os.environ.copy(),LOG/"server.log")
    ready(server,API_PORT,LOG/"server.log",5500,True)
    probe = requests.post(BASE+"/v1/messages",headers={"anthropic-version":"2023-06-01"},
             json=dict(model=MODEL_ID,max_tokens=48,temperature=0,thinking={"type":"disabled"},
             messages=[dict(role="user",content="What is the capital of France? Answer in one word.")]),timeout=600)
    probe.raise_for_status()
    answer = "".join(x.get("text","") for x in probe.json()["content"])
    print("Anthropic API test:",answer[:150])
    if "paris" not in answer.lower():
        raise RuntimeError("Unexpected smoke-test answer. Inspect engine.log before using Claude Code.")
    launch_terminal()

def launch_terminal():
    claude = Path.home()/".local/bin/claude"
    if not shutil.which("rg"):
        run("apt-get","update","-qq")
        run("apt-get","install","-y","-qq","ripgrep")
    if not claude.is_file():
        run("curl","-fsSL","--retry","3","https://claude.ai/install.sh","-o",LOCAL/"install-claude.sh")
        run("bash",LOCAL/"install-claude.sh")
    tty = LOCAL/"ttyd"
    if not tty.is_file():
        run("curl","-fL","--retry","3","https://github.com/tsl0922/ttyd/releases/download/1.7.7/ttyd.x86_64",
            "-o",LOCAL/"ttyd.tmp")
        (LOCAL/"ttyd.tmp").replace(tty)
    if digest(tty) != "8a217c968aba172e0dbf3f34447218dc015bc4d5e59bf51db2f2cd12b7be4f55":
        raise ValueError("Unexpected ttyd 1.7.7 binary")
    tty.chmod(0o755)
    if not (WORK/".git").exists():
        run("git","init","-q",WORK)
    env = dict(os.environ,CLAUDE_CONFIG_DIR=str(STATE),ANTHROPIC_BASE_URL=BASE,
               ANTHROPIC_AUTH_TOKEN="local-strata",ANTHROPIC_API_KEY="",ANTHROPIC_MODEL=MODEL_ID,
               CLAUDE_CODE_SUBAGENT_MODEL=MODEL_ID,CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
               CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS="1",CLAUDE_CODE_MAX_CONTEXT_TOKENS=str(CONTEXT),
               CLAUDE_CODE_MAX_OUTPUT_TOKENS="4096",DISABLE_TELEMETRY="1",TERM="xterm-256color",
               PATH=str(claude.parent)+":"+os.environ["PATH"])
    for k in ("OPUS","SONNET","HAIKU"):
        env[f"ANTHROPIC_DEFAULT_{k}_MODEL"] = MODEL_ID
    run(claude,"--version",env=env,cwd=WORK)
    try:
        test = sp.run([claude,"-p","Reply with only READY.","--model",MODEL_ID,"--max-turns","1"],
                      cwd=WORK,env=env,text=True,capture_output=True,timeout=600)
        print("Claude CLI check:",(test.stdout or test.stderr)[-300:])
    except sp.TimeoutExpired:
        print("Claude CLI check timed out. Inspect the terminal.")
    term = start([tty,"-i","127.0.0.1","-p",str(TERM_PORT),"-W","-m","1","-t","fontSize=15",
                  claude,"--model",MODEL_ID],WORK,env,LOG/"terminal.log")
    ready(term,TERM_PORT,LOG/"terminal.log",30)
    url = output.eval_js(f"google.colab.kernel.proxyPort({TERM_PORT})")
    gpu = sp.check_output(["nvidia-smi","--query-gpu=name,memory.used,memory.total","--format=csv,noheader"],text=True)
    display(HTML(f"""<div style="background:#101822;color:#e3edf5;padding:26px;border-radius:14px;font:15px/1.8 sans-serif">
    <b style="font-size:21px">Claude Code × DeepSeek V4.1 Flash 1214</b><br>
    {html.escape(gpu)} · used / total<br>IQ1_M · hybrid inference · {CONTEXT:,} context · 1 slot<br>
    {BASE}/v1/messages<br>Workspace · {html.escape(str(WORK))}<br>
    <a target="_blank" rel="noopener noreferrer" href="{html.escape(url,quote=True)}"
    style="display:inline-block;margin:16px 0;background:#59e3b7;color:#10201f;padding:12px 20px;border-radius:8px">
    Open Claude Code terminal ↗</a><br>Keep the terminal private. Run stop_deepseek() in another cell to stop.</div>"""))

main()
