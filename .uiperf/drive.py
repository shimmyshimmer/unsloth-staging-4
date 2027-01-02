"""drive.py: start the before / after / after-again servers from source and run studiobench blocks against them (throwaway measurement)."""
import argparse, json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path
ap = argparse.ArgumentParser()
for k in ("before-src", "before-dist", "before-py", "after-src", "after-dist", "after-py", "out", "tier", "rungs", "blocks"): ap.add_argument("--" + k, required=True)
ap.add_argument("--reps", type=int, default=2); ap.add_argument("--shots", action="store_true"); a = ap.parse_args()
R = lambda p: Path(p).resolve()
out = R(a.out); out.mkdir(parents=True, exist_ok=True)
def env_for(src, home):
    e = {k: v for k, v in os.environ.items() if not re.search("TOKEN|API_KEY|SECRET", k) and not re.match("HF_|HUGGINGFACE|TORCH_|UNSLOTH_", k)}
    return e | {"PYTHONPATH": os.pathsep.join([str(src), str(src / "studio/backend")]), "UNSLOTH_STUDIO_HOME": str(home), "UNSLOTH_HOME": str(home), "HF_HOME": str(home / "hf"), "PYTHONUTF8": "1", "UNSLOTH_DISABLE_STATS": "1", "HF_HUB_OFFLINE": "1"}
S = {"before": (a.before_src, a.before_dist, a.before_py, 5401), "after": (a.after_src, a.after_dist, a.after_py, 5402), "after2": (a.after_src, a.after_dist, a.after_py, 5403)}
procs, pw = {}, {}
rc_all = 0
try:
    for n, (src, dist, py, port) in S.items():
        home = R("sb_home") / n; home.mkdir(parents=True, exist_ok=True); src = R(src)
        # not .resolve() on the interpreter: a venv python is a link and would lose its packages
        procs[n] = subprocess.Popen([os.path.abspath(py), str(src / "studio/backend/run.py"), "--port", str(port), "--host", "127.0.0.1", "--frontend", str(R(dist))], env=env_for(src, home), cwd=str(home), stdout=open(out / f"server_{n}.log", "w"), stderr=subprocess.STDOUT)
    for n, (_s, _d, _p, port) in S.items():
        t0 = time.time()
        while True:
            assert procs[n].poll() is None and time.time() - t0 < 400, f"{n} did not start:\n" + (out / f"server_{n}.log").read_text(errors="replace")[-3000:]
            try: urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=5).read(); break
            except Exception: time.sleep(0.5)
        pw[n] = (R("sb_home") / n / "auth/.bootstrap_password").read_text().strip(); print(f"server {n} up on {port} after {time.time()-t0:.0f}s", flush=True)
    ARMS = {"ab": ("before", "after"), "null": ("after", "after2"), "ba": ("after", "before")}
    for i, b in enumerate(a.blocks.split(",")):
        solo = b.startswith("solo-"); x, y = (b[5:], None) if solo else ARMS[b]; o = out / f"{b}_{a.rungs.replace(',', '-')}_{i}"; t0 = time.time()
        cmd = [sys.executable, "-u", "-m", "tests.studio.studiobench", "--tier", a.tier, "--rungs", a.rungs, "--reps", str(a.reps), "--branch", x, "--ab", y or "-", "--attach", f"http://127.0.0.1:{S[x][3]}", "--attach-b", f"http://127.0.0.1:{S[y or x][3]}", "--password", pw[x], "--password-b", pw[y or x], "--out", str(o)]
        if solo:
            for f in ("--ab", "--attach-b", "--password-b"): k = cmd.index(f); del cmd[k:k + 2]
            cmd += ["--windowed-arm", "base"]
        else: cmd += ["--windowed-arm", "base,treatment"]
        if a.shots: cmd += ["--parity-shots", str(o / "shots")]
        print(f"=== block {i} {b}: {x} -> {y}", flush=True)
        p = subprocess.Popen(cmd, cwd=str(R(a.after_src)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        with open(out / f"run_{i}_{b}.log", "w", encoding="utf-8") as f:
            for line in p.stdout: f.write(line); f.flush(); print(line[:300], end="", flush=True)
        rc = p.wait(); rc_all |= rc; print(f"=== block {i} {b} rc={rc} {time.time()-t0:.0f}s", flush=True)
finally:
    for p in procs.values(): p.terminate()
sys.exit(rc_all)
