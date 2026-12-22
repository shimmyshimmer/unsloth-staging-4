"""Whole renders for the ARM64 BF16 kernel: fork master (base) against master + item (head), FLUX.2 klein 4B Q4_K_M + Qwen3-4B-BF16, 512 px, 4 steps.
env: KIND=speed (THREADS=4|3; new prompt then the same prompt again, 3 runs per arm, mirrored) | quality (8 prompts, modes 0 1 2 and 3 = F32 in another sum order)
     | other (SD 1.5 + Z-Image, base against head) | x86 (klein, base against head)  SMOKE=1 -> 128 px"""
import base64, hashlib, json, os, platform, re, shutil, statistics, subprocess, sys, threading, time, traceback, urllib.request
from pathlib import Path

WIN = os.name == "nt"; X86 = platform.machine().lower() in ("x86_64", "amd64")
W = Path.cwd().resolve(); H = W.parent / "h"; ART = W / "art"; ART.mkdir(parents=True, exist_ok=True)
KIND = os.environ["KIND"]; SMOKE = os.environ.get("SMOKE") == "1"; NCPU = os.cpu_count(); THREADS = int(os.environ.get("THREADS") or NCPU)
SHA = os.environ.get("BASE_SHA", "4fe4c76603cf3a4a80e1cc5975c0a5bc390152e1"); T0 = time.time()
P = ["a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, 35mm photo",
     "a cozy reading nook with a green armchair, a tall bookshelf and a window with rain, warm lamp light",
     "a wooden sign on a beach that says \"OPEN AT NINE\", palm trees and blue sky behind it",
     "an old fisherman with a grey beard mending a net in a harbour, close portrait, overcast light",
     "a watercolor painting of a mountain village in autumn with a stone bridge over a small river",
     "three glass bottles, one red, one blue and one yellow, on a white marble table, studio light",
     "an astronaut riding a white horse through a field of sunflowers, wide shot, cinematic",
     "a bowl of ramen with a soft egg, spring onions and steam, top view, dark wooden table"]
K = dict(dit=("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf"), llm=("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf"), vae=("unsloth/FLUX.2-VAE", "split_files/vae/flux2-vae.safetensors"))
Z = dict(dit=("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"), llm=K["llm"], vae=("unsloth/FLUX.1-schnell", "ae.safetensors"))
S15 = dict(model=("stable-diffusion-v1-5/stable-diffusion-v1-5", "v1-5-pruned-emaonly.safetensors"))
PX = 128 if SMOKE else 512


def log(*a): print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)


def rec(**r):
    with open(ART / "results.jsonl", "a") as fh: fh.write(json.dumps(r) + "\n")
    log("REC", json.dumps(r)[:700])


def run(cmd, logname, cwd=None):
    p = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", cwd=cwd)
    (ART / logname).write_text(p.stdout[-60000:], encoding="utf-8")
    if p.returncode:
        e = [x for x in p.stdout.splitlines() if "error" in x.lower()]; raise RuntimeError(f"rc={p.returncode}: {cmd}\n" + "\n".join(e[:20]) + "\n" + p.stdout[-1500:])
    return p.stdout


def build():
    s = W / "src"; out = {}
    run(["git", "clone", "-q", "--filter=blob:none", "https://github.com/unslothai/stable-diffusion.cpp", s], "clone.log"); run(["git", "checkout", "-q", SHA], "co.log", s)
    run(["git", "submodule", "update", "--init", "--depth", "1", "ggml"], "sub.log", s)
    for p in sorted((s / "scripts/unsloth/ggml-patches").glob("*.patch")): run(["git", "-C", "ggml", "apply", p], "p.log", s)
    fl = ["-DCMAKE_BUILD_TYPE=Release", "-DSD_BUILD_EXAMPLES=ON", "-DSD_SERVER_BUILD_FRONTEND=OFF", "-DSD_WEBP=OFF", "-DSD_WEBM=OFF", "-DGGML_NATIVE=OFF", "-DSD_BUILD_SHARED_LIBS=ON",
          "-DSD_BUILD_SHARED_GGML_LIB=ON", "-DBUILD_SHARED_LIBS=ON", "-DGGML_BACKEND_DL=ON", "-DGGML_CPU_ALL_VARIANTS=ON"]   # release flags of unsloth-sd-prebuilt.yml
    if WIN: fl += ["-G", "Ninja", "-DCMAKE_C_COMPILER=clang", "-DCMAKE_CXX_COMPILER=clang++", "-DGGML_OPENMP=OFF"]
    elif X86: fl += []
    else: fl += ["-DCMAKE_C_COMPILER=gcc-14", "-DCMAKE_CXX_COMPILER=g++-14"]
    if not WIN: fl += ["-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN"]

    def b(n):
        t = time.time(); run(["cmake", "-B", "build", *fl], f"cfg_{n}.log", s); run(["cmake", "--build", "build", "--config", "Release", "-j", NCPU, "--target", "sd-server"], f"build_{n}.log", s)
        d = W / "bins" / n; shutil.copytree(s / "build" / "bin", d); out[n] = d
        rec(kind="build", arm=n, seconds=round(time.time() - t), files={f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:10] for f in sorted(d.iterdir()) if "cpu" in f.name})
    b("base")
    run(["git", "apply", H / "mmla_item.patch"], "item.log", s); run(["git", "-C", "ggml", "apply", next((s / "scripts/unsloth/ggml-patches").glob("*bf16-mmla.patch"))], "p89.log", s)
    b("head")
    if KIND == "quality":
        shutil.copy(H / "mmla_dev.cpp", s / "ggml/src/ggml-cpu/bf16-mmla.cpp"); b("dev")
    return out


class Srv:
    port = 18200

    def __init__(self, d, files, mode, threads, name):
        Srv.port += 1; self.port = Srv.port; self.lines = []; self.name = name
        binp = d / ("sd-server.exe" if WIN else "sd-server")
        flag = dict(dit="--diffusion-model", llm="--llm", vae="--vae", model="--model")
        argv = [str(binp), *[x for k, v in files.items() for x in (flag[k], v)], "--listen-ip", "127.0.0.1", "--listen-port", str(self.port), "-v", "--threads", str(threads), "--mmap"]
        env = dict(os.environ); env.pop("GGML_CPU_ARM_BF16_MMLA", None)
        if mode is not None: env["GGML_CPU_ARM_BF16_MMLA"] = str(mode)
        self.t0 = time.time(); self.p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=d)
        threading.Thread(target=self._read, daemon=True).start()
        while True:
            if self.p.poll() is not None: time.sleep(.5); raise RuntimeError(f"server died rc={self.p.returncode}: " + "\n".join(x for _, x in self.lines[-25:]))
            try: urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/models", timeout=5).read(); break
            except Exception:  # noqa: BLE001
                if time.time() - self.t0 > 1200: raise
                time.sleep(.1)
        self.cpu = next((x for _, x in self.lines if "loaded CPU backend" in x), "")

    def _read(self):
        buf = b""
        while True:
            c = os.read(self.p.stdout.fileno(), 65536)
            if not c: break
            parts = re.split(rb"[\r\n]+", buf + c); buf = parts.pop(); now = time.time()
            self.lines += [(now, x.decode(errors="replace")) for x in parts if x.strip()]
        (ART / f"srv_{self.name}.log").write_text("\n".join(f"{t-self.t0:.2f} {x}" for t, x in self.lines)[-90000:], encoding="utf-8")

    def call(self, path, body=None):
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps(body).encode() if body else None, headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(r, timeout=300).read())

    def gen(self, prompt, seed, px=PX, steps=4, save=None, cfg=1.0):
        n0 = len(self.lines); t = time.time()
        j = self.call("/sdcpp/v1/img_gen", {"prompt": prompt, "negative_prompt": "", "width": px, "height": px, "batch_count": 1, "seed": seed, "output_format": "png",
                                            "sample_params": {"sample_steps": steps, "sample_method": "euler", "guidance": {"txt_cfg": cfg}}})
        while True:
            if self.p.poll() is not None: raise RuntimeError("died: " + "\n".join(x for _, x in self.lines[-25:]))
            s = self.call(j["poll_url"])
            if s["status"] in ("completed", "failed", "cancelled"): break
            time.sleep(.1)
        wall = time.time() - t
        if s["status"] != "completed": raise RuntimeError(json.dumps(s)[:600])
        time.sleep(.2); ln = self.lines[n0:]

        def tk(pat):
            v = [float(m[1]) / (1000 if m[2] == "ms" else 1) for _, x in ln for m in [re.search(pat, x)] if m]; return round(sum(v), 2) if v else None
        raw = base64.b64decode(s["result"]["images"][0]["b64_json"])
        if save: (ART / f"{save}.png").write_bytes(raw)
        return dict(px=px, seed=seed, wall_s=round(wall, 2), te_s=tk(r"get_learned_condition completed, taking ([0-9.]+) ?(m?s)"), sampling_s=tk(r"\] sampling completed, taking ([0-9.]+) ?(m?s)"),
                    decode_s=tk(r"decode_first_stage completed, taking ([0-9.]+) ?(m?s)"), png=hashlib.sha256(raw).hexdigest()[:12])

    def stop(self):
        self.p.terminate()
        try: self.p.wait(30)
        except Exception: self.p.kill()  # noqa: BLE001
        time.sleep(1)


def get(m):
    from huggingface_hub import hf_hub_download
    return {k: hf_hub_download(*v) for k, v in m.items()}


def summary():
    R = [json.loads(x) for x in open(ART / "results.jsonl")]; out = {}
    for ph in ("new", "again"):
        for arm in ("base", "head2", "head1"):
            v = [r for r in R if r["kind"] == "run" and r["phase"] == ph and r["arm"] == arm and "error" not in r]
            for k in ("wall_s", "te_s", "sampling_s", "decode_s"):
                x = [r[k] for r in v if r[k] is not None]
                if x: out[f"{ph} {arm} {k}"] = dict(median=round(statistics.median(x), 2), all=x)
    (ART / "summary.json").write_text(json.dumps(out, indent=1)); print("SUMMARY"); [print(k, v) for k, v in out.items()]


def profile(d, files):   # which code takes the time: encoder and denoise steps apart
    perf = os.environ.get("PERF", "perf")
    s = Srv(d, files, None, THREADS, "profile"); s.gen("a warm up picture of a tree", 1, 256, 1)
    n0 = len(s.lines); res = {}
    pr = {}
    def rcd(tag): return subprocess.Popen([perf, "record", "-q", "-F", "199", "-e", "cpu-clock", "--call-graph", "fp", "-p", str(s.p.pid), "-o", str(W / f"{tag}.data")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pr["te"] = rcd("te"); th = threading.Thread(target=lambda: res.update(s.gen(P[2], 9))); th.start()
    def seen(pat): return any(re.search(pat, x) for _, x in s.lines[n0:])
    while not seen(r"get_learned_condition completed") and th.is_alive(): time.sleep(.05)
    pr["te"].send_signal(2); pr["te"].wait(); pr["dit"] = rcd("dit")
    while not seen(r"\] sampling completed") and th.is_alive(): time.sleep(.05)
    pr["dit"].send_signal(2); pr["dit"].wait(); pr["vae"] = rcd("vae"); th.join(); pr["vae"].send_signal(2); pr["vae"].wait(); s.stop(); rec(kind="profile", **res)
    for tag in pr:
        for sort, extra in (("sym", ["--no-children"]), ("sym", ["--children"])):
            o = subprocess.run([perf, "report", "-i", str(W / f"{tag}.data"), "--stdio", "-g", "none", "--percent-limit", "0.4", "--sort", sort, *extra], text=True, capture_output=True).stdout
            o = "\n".join(x[:150] for x in o.splitlines() if x.strip() and not x.startswith("#"))[:6000]; print(f"== {tag} {extra[0]}\n{o}"); (ART / f"perf_{tag}{extra[0]}.txt").write_text(o)


def main():
    rec(kind="host", machine=platform.machine(), plat=platform.platform(), cores=NCPU, threads=THREADS, job=KIND, px=PX)
    B = build()
    if KIND == "speed":
        F = get(K); arms = {"base": (B["base"], None), "head2": (B["head"], None), "head1": (B["head"], 1)}   # head2: no variable set, the default
        for n, arm in enumerate(["base", "head2", "head1"] if SMOKE else ["base", "head2", "head1", "head1", "head2", "base", "base", "head2", "head1"]):
            c = n // 3
            try:
                s = Srv(arms[arm][0], F, arms[arm][1], THREADS, f"{arm}_{n}"); rec(kind="warm", arm=arm, cpu=s.cpu, **s.gen("a warm up picture of a tree", 1, 256, 1))
                for ph in ("new", "again"): rec(kind="run", arm=arm, n=n, phase=ph, **s.gen(P[c], 42 + c, save=f"{ph}_{arm}_{c}"))
                s.stop()
            except Exception: rec(kind="run", arm=arm, n=n, phase="new", error=traceback.format_exc()[-1500:])  # noqa: BLE001
        s = Srv(B["head"], F, 0, THREADS, "head0"); s.gen("a warm up picture of a tree", 1, 256, 1); rec(kind="switch_off", arm="head0", **s.gen(P[0], 42, save="new_head0_0")); s.stop()
        summary()
        if not WIN and THREADS == NCPU: profile(B["head"], F)
        if any("error" in json.loads(x) for x in open(ART / "results.jsonl")): sys.exit(1)
    elif KIND == "quality":
        F = get(K)
        for arm, d, m in (("m0", B["head"], 0), ("m2", B["head"], 2), ("m1", B["head"], 1), ("f32b", B["dev"], 3)):
            s = Srv(d, F, m, THREADS, arm)
            for i, p in enumerate(P[:2] if SMOKE else P): rec(kind="q", arm=arm, i=i, **s.gen(p, 100 + i, save=f"q{i}_{arm}"))
            s.stop()
    else:
        L = {"other": [("sd15", S15, 256, 6, 7.0), ("zimage", Z, 256, 3, 1.0)], "x86": [("klein", K, 256, 2, 1.0), ("sd15", S15, 256, 6, 7.0)]}[KIND]; bad = 0
        for name, m, px, st, cfg in L:
            F = get(m); r = {}
            for arm, d, md in (("base", "base", None), ("head", "head", None), ("head0", "head", 0), ("head_1", "head", 1)):
                s = Srv(B[d], F, md, THREADS, f"{name}_{arm}"); r[arm] = s.gen(P[0], 42, px, st, save=f"{name}_{arm}", cfg=cfg); s.stop(); rec(kind="same", model=name, arm=arm, cpu=s.cpu, **r[arm])
            print("SAME", name, {k: v["png"] == r["base"]["png"] for k, v in r.items()})
    log("DONE")


if __name__ == "__main__": main()
