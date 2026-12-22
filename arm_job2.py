"""ARM64 CPU row: Studio's pinned stable-diffusion.cpp (S) against newest upstream built here at its best flags (U).
Portable copy of scripts/sdcpp_cpu_dec21/job.py (Linux + Windows ARM64). Same files, prompt, seed, sampler; resident sd-server; order S U U S.
env: MODEL=klein4b|zimage  SMOKE=1 (shipped binary in both arms, 128 px, no build)  CYCLES=1|2"""
import base64, hashlib, io, json, os, platform, re, shutil, statistics, subprocess, sys, threading, time, traceback, urllib.request, zipfile
from pathlib import Path

WIN = os.name == "nt"
W = Path(os.environ.get("JOBDIR", os.getcwd())).resolve(); ART = W / "art"; ART.mkdir(parents=True, exist_ok=True)
MODEL = os.environ.get("MODEL", "klein4b"); SMOKE = os.environ.get("SMOKE") == "1"; CYCLES = int(os.environ.get("CYCLES", "2"))
UP_SHA = "96eeca11791fd14f30ef355706e9f9221aa99b4d"; TAG = "master-982-0518b34-ub8ee94c"
ZIP, SHA = (("win-cpu-arm64", "832cfb92db0af52a4249f0ccb264165c3fce1e0af1eeb39a520b6e3289c63f07") if WIN else
            ("Linux-Ubuntu-24.04-aarch64", "a9c30d39d7ebd3719911814a8238b9a84b1a8c8d5a27402a61b992a76d5a0e75"))
T0 = time.time(); LIMIT = float(os.environ.get("LIMIT_MIN", "270")) * 60
PROMPTS = {42: "a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, 35mm photo",
           43: "a cozy reading nook with a green armchair, a tall bookshelf and a window with rain, warm lamp light"}
TE = ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf")   # Studio's encoder pick for both families
M = {"klein4b": dict(dit=("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf"), te=TE,
                     vae=("unsloth/FLUX.2-VAE", "split_files/vae/flux2-vae.safetensors"), steps=4),
     "zimage": dict(dit=("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"), te=TE,
                    vae=("unsloth/FLUX.1-schnell", "ae.safetensors"), steps=8)}[MODEL]
STEPS = 2 if SMOKE else int(os.environ.get("STEPS", M["steps"])); PX = 128 if SMOKE else int(os.environ.get("PX", "512")); SWEEP_PX = 128 if SMOKE else 256
THREADS = os.cpu_count()   # Studio: one thread per physical core; these VMs have no SMT


def log(*a): print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)


def rec(**r):
    with open(ART / "results.jsonl", "a") as fh: fh.write(json.dumps(r) + "\n")
    log("REC", json.dumps({k: v for k, v in r.items() if k != "argv"})[:900])


def run(cmd, logname, cwd=None):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", cwd=cwd)
    (ART / logname).write_text(p.stdout[-80000:], encoding="utf-8")
    if p.returncode: raise RuntimeError(f"rc={p.returncode}: {cmd}\n{p.stdout[-3000:]}")
    return p.stdout


def shipped():
    d = W / "S"
    if not d.exists():
        name = f"sd-{TAG}-bin-{ZIP}.zip"; z = W / name
        urllib.request.urlretrieve(f"https://github.com/unslothai/stable-diffusion.cpp/releases/download/{TAG}/{name}", z)
        assert hashlib.sha256(z.read_bytes()).hexdigest() == SHA, "sha mismatch"
        d.mkdir(); zipfile.ZipFile(z).extractall(d)
    b = next(p for p in d.rglob("sd-server*") if p.suffix in ("", ".exe"))
    if not WIN:
        for f in b.parent.iterdir(): f.chmod(0o755)
    return b


def build():
    out = {}; src = W / "up"
    if not src.exists():
        run(["git", "clone", "-q", "https://github.com/leejet/stable-diffusion.cpp", str(src)], "clone.log")
        run(["git", "checkout", "-q", UP_SHA], "checkout.log", src)
        run(["git", "submodule", "update", "--init", "--recursive", "--depth", "1", "ggml"], "submodule.log", src)
    base = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DSD_BUILD_EXAMPLES=ON", "-DSD_SERVER_BUILD_FRONTEND=OFF", "-DSD_WEBP=OFF", "-DSD_WEBM=OFF"]
    if WIN:   # upstream refuses per-CPU variants on Windows ARM and MSVC cannot build ggml there: clang, fixed at this CPU's level (Neoverse N2)
        arch = "armv8.6-a+dotprod+i8mm+bf16+fp16"
        base += ["-DCMAKE_C_COMPILER=clang", "-DCMAKE_CXX_COMPILER=clang++", "-DGGML_OPENMP=OFF", "-DGGML_NATIVE=OFF", f"-DGGML_CPU_ARM_ARCH={arch}", f"-DCMAKE_C_FLAGS=-march={arch}", f"-DCMAKE_CXX_FLAGS=-march={arch}"]
    else:
        base += ["-DGGML_NATIVE=ON", "-DCMAKE_C_FLAGS=-mcpu=native", "-DCMAKE_CXX_FLAGS=-mcpu=native"]
    var = {"U": [], "Uk": ["-DGGML_CPU_KLEIDIAI=ON"]}
    if not WIN: var["Ub"] = ["-DGGML_BLAS=ON", "-DGGML_BLAS_VENDOR=OpenBLAS"]
    LF = "-DGGML_LLAMAFILE=ON"; var = {"U": [], "Ul": [LF], **({} if WIN else {"Ulk": [LF, "-DGGML_CPU_KLEIDIAI=ON"]})}   # second round: the one build switch the first sweep missed
    for n, fl in var.items():
        t = time.time()
        try:
            run(["cmake", "-S", str(src), "-B", str(W / f"b_{n}"), *base, *fl], f"cfg_{n}.log", W)
            run(["cmake", "--build", str(W / f"b_{n}"), "-j", str(THREADS), "--target", "sd-server"], f"build_{n}.log", W)
            out[n] = next(p for p in (W / f"b_{n}").rglob("sd-server*") if p.is_file() and p.suffix in ("", ".exe"))
            rec(kind="build", arm=n, seconds=round(time.time() - t))
        except Exception as e:  # noqa: BLE001
            rec(kind="build", arm=n, error=str(e)[-2500:])
    assert out, "no upstream build"
    return out


class Srv:
    port = 18200

    def __init__(self, binp, files, args, name):
        import psutil
        Srv.port += 1; self.port = Srv.port; self.lines = []; self.name = name
        self.argv = [str(binp), "--diffusion-model", files["dit"], "--llm", files["te"], "--vae", files["vae"], "--listen-ip", "127.0.0.1",
                     "--listen-port", str(self.port), "-v", *args]
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
        if not WIN: env["LD_LIBRARY_PATH"] = str(Path(binp).parent)
        self.t0 = time.time(); self.peak = dict(rss=0, anon=0); self.on = True
        self.p = subprocess.Popen(self.argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=Path(binp).parent)
        self.ps = psutil.Process(self.p.pid)
        threading.Thread(target=self._read, daemon=True).start(); threading.Thread(target=self._rss, daemon=True).start()
        while True:
            if self.p.poll() is not None:
                time.sleep(.5); raise RuntimeError(f"server died rc={self.p.returncode}: " + "\n".join(x for _, x in self.lines[-25:]))
            try: urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/models", timeout=5).read(); break
            except Exception:  # noqa: BLE001
                if time.time() - self.t0 > 1200: raise
                time.sleep(.1)
        self.ready_s = round(time.time() - self.t0, 2)

    def _read(self):
        buf = b""
        while True:
            c = os.read(self.p.stdout.fileno(), 65536)
            if not c: break
            parts = re.split(rb"[\r\n]+", buf + c); buf = parts.pop(); now = time.time()
            self.lines += [(now, x.decode(errors="replace")) for x in parts if x.strip()]
        (ART / f"srv_{self.name}.log").write_text("\n".join(f"{t-self.t0:.2f} {x}" for t, x in self.lines)[-120000:], encoding="utf-8")

    def _rss(self):
        while self.on:
            try:
                m = self.ps.memory_info(); self.peak["rss"] = max(self.peak["rss"], getattr(m, "peak_wset", m.rss))
                if WIN: a = m.private
                else: a = int(re.search(r"RssAnon:\s+(\d+)", Path(f"/proc/{self.p.pid}/status").read_text())[1]) * 1024
                self.peak["anon"] = max(self.peak["anon"], a)
            except Exception: pass  # noqa: BLE001
            time.sleep(.2)

    def call(self, path, body=None):
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps(body).encode() if body else None, headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(r, timeout=300).read())

    def gen(self, px, steps, seed=42, save=None):
        n0 = len(self.lines); t = time.time()
        j = self.call("/sdcpp/v1/img_gen", {"prompt": PROMPTS[seed], "negative_prompt": "", "width": px, "height": px, "batch_count": 1, "seed": seed, "output_format": "png",
                                            "sample_params": {"sample_steps": steps, "sample_method": "euler", "guidance": {"txt_cfg": 1.0}}})
        while True:
            if self.p.poll() is not None: raise RuntimeError("died: " + "\n".join(x for _, x in self.lines[-25:]))
            s = self.call(j["poll_url"])
            if s["status"] in ("completed", "failed", "cancelled"): break
            time.sleep(.1)
        wall = time.time() - t
        if s["status"] != "completed": raise RuntimeError(json.dumps(s)[:600])
        time.sleep(.2); ln = self.lines[n0:]

        def tk(*pats):   # fork wording, then upstream's executor wording
            for pat in pats:
                v = [float(m[1]) / (1000 if m[2] == "ms" else 1) for _, x in ln for m in [re.search(pat, x)] if m]
                if v: return round(sum(v), 2)
        smp = tk(r"\] sampling completed, taking ([0-9.]+) ?(m?s)", r"\] sample completed in ([0-9.]+) ?(m?s)")
        raw = base64.b64decode(s["result"]["images"][0]["b64_json"])
        if save: (ART / f"{save}.png").write_bytes(raw)
        return dict(px=px, steps=steps, seed=seed, wall_s=round(wall, 2), sampling_s=smp, s_per_step=round(smp / steps, 3) if smp else None,
                    te_s=tk(r"get_learned_condition completed, taking ([0-9.]+) ?(m?s)", r"encode_prompt completed in ([0-9.]+) ?(m?s)"),
                    decode_s=tk(r"decode_first_stage completed, taking ([0-9.]+) ?(m?s)", r"vae_decode completed in ([0-9.]+) ?(m?s)"),
                    png=hashlib.sha256(raw).hexdigest()[:12])

    def stop(self):
        self.on = False; self.p.terminate()
        try: self.p.wait(30)
        except Exception: self.p.kill()  # noqa: BLE001
        time.sleep(1); return {k: round(v / 2**30, 2) for k, v in self.peak.items()}


def psnr(a, b):
    import numpy as np
    from PIL import Image
    x, y = (np.asarray(Image.open(ART / f"{n}.png").convert("RGB"), dtype=np.float64) for n in (a, b))
    m = ((x - y) ** 2).mean(); return dict(psnr=99.0 if m == 0 else round(10 * np.log10(255**2 / m), 2), max_abs=int(abs(x - y).max()), std=round(float(x.std()), 1))


def main():
    import psutil
    from huggingface_hub import hf_hub_download
    rec(kind="host", machine=platform.machine(), plat=platform.platform(), cpu=platform.processor(), cores=THREADS, ram_gb=round(psutil.virtual_memory().total / 2**30, 1), model=MODEL, smoke=SMOKE)
    S = shipped(); bins = {"S": S, "U": S} if SMOKE else {"S": S, **build()}
    files = {}
    for k in ("dit", "te", "vae"):
        t = time.time(); files[k] = hf_hub_download(*M[k]); log("got", M[k], round(time.time() - t), "s")
    st = ["--threads", str(THREADS), "--mmap"]; best = (1e9, "U", ["--threads", str(THREADS)])
    cand = [("U", None), ("Uk", None), ("Ub", None), (None, "--mmap"), (None, "--attn-type", "flash"), (None, "--attn-type", "off"), (None, "--conv-direct", "auto,vae=on"), (None, "--threads+", str(max(1, THREADS - 1)))]
    keep = [] if WIN else ["--attn-type", "off"]; best = (1e9, "U", ["--threads", str(THREADS), *keep]); cand = [("U", keep), ("Ul", keep), ("Ulk", keep), ("Ul", ["--attn-type", "off"] if WIN else [])]
    for c in cand:
        arm = c[0] or best[1]
        if arm not in bins: continue
        extra = ["--threads", str(THREADS), *c[1]]
        try:
            s = Srv(bins[arm], files, extra, "sweep_" + re.sub(r"[^\w=-]+", "_", arm + "_".join(extra)))
            w0 = s.gen(SWEEP_PX, 1); feat = next((x[:200] for _, x in s.lines if "NEON" in x), ""); rs = [s.gen(SWEEP_PX, 3) for _ in range(1 if SMOKE else 2)]; w = min(r["wall_s"] for r in rs) + w0["te_s"]; pk = s.stop()
            rec(kind="sweep", arm=arm, args=extra, te_s=w0["te_s"], features=feat, wall=[r["wall_s"] for r in rs], s_per_step=[r["s_per_step"] for r in rs], decode=rs[0]["decode_s"], peak=pk)
            if w < best[0]: best = (w, arm, extra)
        except Exception as e:  # noqa: BLE001
            rec(kind="sweep", arm=arm, args=extra, error=str(e)[-800:])
    rec(kind="best_upstream", arm=best[1], args=best[2], wall=best[0])
    A = {"S": (S, st), "U": (bins[best[1]], best[2])}
    t1 = time.time()
    for n, arm in enumerate("SUUS" if CYCLES == 1 or SMOKE else "SUUSUSSU"):
        if n == 4 and time.time() - T0 + (time.time() - t1) * 1.1 > LIMIT: rec(kind="note", text="second cycle skipped for time"); break
        tag = f"{arm}{n}"
        try:
            s = Srv(*A[arm][:1], files, A[arm][1], tag); rec(kind="warm", arm=arm, tag=tag, **s.gen(SWEEP_PX, 1))
            for seed in (42, 43): rec(kind="run", arm=arm, tag=tag, ready_s=s.ready_s, argv=s.argv[-5:], **s.gen(PX, STEPS, seed, save=f"{tag}_{seed}"))
            rec(kind="peak", arm=arm, tag=tag, **s.stop())
        except Exception:  # noqa: BLE001
            rec(kind="run", arm=arm, tag=tag, error=traceback.format_exc()[-1500:])
            try: s.stop()
            except Exception: pass  # noqa: BLE001
    R = [json.loads(x) for x in open(ART / "results.jsonl")]; ok = [r for r in R if r["kind"] == "run" and "error" not in r]; out = {}
    for key in ("wall_s", "s_per_step", "te_s", "decode_s"):
        for arm in "SU":
            v = [r[key] for r in ok if r["arm"] == arm and r.get(key) is not None]
            if v: out[f"{arm}_{key}"] = dict(median=round(statistics.median(v), 3), min=min(v), max=max(v), spread_pct=round(100 * (max(v) - min(v)) / statistics.median(v), 1), n=len(v))
        if f"S_{key}" in out and f"U_{key}" in out: out[f"U_over_S_{key}"] = round(out[f"U_{key}"]["median"] / max(1e-9, out[f"S_{key}"]["median"]), 3)
    out["peak_gib"] = {a: [(r["rss"], r["anon"]) for r in R if r["kind"] == "peak" and r["arm"] == a] for a in "SU"}
    try: out["images"] = {f"{a}_vs_{b}": psnr(a, b) for a, b in (("S0_42", "S3_42"), ("S0_42", "U1_42"), ("S0_43", "U1_43"), ("U1_42", "U2_42"))}
    except Exception as e: out["images"] = str(e)  # noqa: BLE001
    print("SUMMARY", json.dumps(out, indent=1)); (ART / "summary.json").write_text(json.dumps(out, indent=1))
    n = {a: sum(r["arm"] == a for r in ok) for a in "SU"}; assert min(n.values()) >= 4, f"incomplete: {n}"
    log("DONE")


if __name__ == "__main__":
    main()
