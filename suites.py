"""Every Studio test file that mentions sd.cpp, on main and on main + the pin change (head.diff). Runs in cloud_pool's Studio environment."""
import json, os, re, subprocess
from pathlib import Path
H = Path(os.getcwd()); S = next(p for p in (Path(__file__).resolve().parent, H) if (p / "head.diff").exists()); PY = os.environ.get("STUDIO_PYTHON") or "python3"; A = H / "artifacts"; A.mkdir(exist_ok=True); BASE = os.environ["BASE_FULL"]
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True, errors="replace")  # noqa: E731
print(sh(f"{PY} -m pytest --version").stdout.strip(), os.cpu_count(), flush=True)
def arm(name, diff):
    t = H / f"t_{name}"; r = sh(f"mkdir -p {t} && cd {t} && git init -q && git fetch -q --depth 1 https://github.com/unslothai/unsloth {BASE} && git checkout -q FETCH_HEAD" + (f" && git apply {S}/head.diff && git diff --stat | tail -1" if diff and (S / "head.diff").stat().st_size else "")); print(name, r.returncode, r.stdout, r.stderr[-400:], flush=True); assert r.returncode == 0
    be = t / "studio/backend"; fs = sorted(str(p.relative_to(be)) for p in (be / "tests").rglob("test_*.py") if re.search(r"sd_cpp|sd-cli|sd-server", p.read_text(errors="replace")))
    env = {**{k: v for k, v in os.environ.items() if "TOKEN" not in k}, "UNSLOTH_STUDIO_HOME": str(H / f"home_{name}"), "UNSLOTH_IS_PRESENT": "1", "CUDA_VISIBLE_DEVICES": ""}
    with open(A / f"{name}.log", "w") as f: rc = subprocess.run([PY, "-m", "pytest", "-q", "-n", str(min(8, os.cpu_count() or 4)), "--dist", "loadfile", "-p", "no:cacheprovider", "-rfE", "--basetemp", str(H / f"pt_{name}"), *fs], cwd=be, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    x = (A / f"{name}.log").read_text(errors="replace"); bad = sorted(set(re.findall(r"^(?:FAILED|ERROR) (\S+)", x, re.M))); print("ARM", name, json.dumps(dict(rc=rc, files=len(fs), last=x.strip().splitlines()[-1], fails=bad))[:5000], flush=True); return set(bad), rc
b, rb = arm("base", False); h, rh = arm("head", True); print("NEW_FAILURES", sorted(h - b), "ONLY_BASE", sorted(b - h), flush=True)
left = 0
print("FAIL_ON_BOTH", len(b & h), sorted(b & h)[:40], flush=True)
for t in sorted(b ^ h):   # a test that fails on one side only: alone, three times per side (a timing test on a loaded machine passes here)
    r = {}
    for n in ("base", "head"):
        env = {**{k: v for k, v in os.environ.items() if "TOKEN" not in k}, "UNSLOTH_STUDIO_HOME": str(H / f"home_{n}"), "UNSLOTH_IS_PRESENT": "1", "CUDA_VISIBLE_DEVICES": ""}
        r[n] = [subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", t], cwd=H / f"t_{n}/studio/backend", env=env, capture_output=True).returncode for _ in range(3)]
    print("ALONE", t, r, flush=True); left += any(r["head"]) and not any(r["base"])
print("SUITES_DONE left", left)
raise SystemExit(1 if left or rh not in (0, 1) or rb not in (0, 1) else 0)
