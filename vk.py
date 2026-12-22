"""sd.cpp against sd.cpp on one machine, resident sd-server: N = our fork's release with the command line Studio uses, V = the same build with upstream's best switches, U = upstream's newest release at its best switches.
env: ACC=vulkan|cpu  NTAG=master-982-...-u...  UTAG=master-NNNN-sha  CELLS=zimage,klein3,h3img  NARGS_<cell>="..." (Studio's switches)  PX STEPS_<cell> ORDER BUDGET_MIN PLACE="switches both upstream arms must have (text encoder place)" """
import base64, hashlib, io, json, os, re, shutil, stat, subprocess, sys, threading, time, traceback, urllib.request, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent / "sdcpp_pin_dec22")]
W = Path(os.environ.get("W") or "vk_work").resolve(); ART = Path(os.environ.get("ART") or "artifacts").resolve(); ACC = os.environ.get("ACC", "vulkan"); WIN = os.name == "nt"; T0 = time.time()
PX = int(os.environ.get("PX", "1024")); BUDGET = float(os.environ.get("BUDGET_MIN", "150")) * 60; NTAG, UTAG = os.environ["NTAG"], os.environ["UTAG"]; BATCH = int(os.environ.get("BATCH", "4"))
P = {42: "a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, 35mm photo", 43: "a cozy reading nook with a green armchair, a tall bookshelf and a window with rain, warm lamp light",
     44: "a busy night market street in the rain, neon signs, reflections on wet pavement, people with umbrellas"}
M = {"zimage": dict(dit=("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"), te=("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf"), vae=("unsloth/FLUX.1-schnell", "ae.safetensors"), sp=dict(scheduler="simple"), steps=8),
     "klein3": dict(dit=("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf"), te=("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"), vae=("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors"), sp=dict(flow_shift=16.0), steps=16),
     "h3img": dict(dit=("unsloth/MiniMax-H3-Image-GGUF", "minimax_h3_image_pruned-Q4_K_M.gguf"), te=("unsloth/MiniMax-H3-GGUF", "qwen3vl_32b_minimax_h3-Q4_K_M.gguf"), vae=("MiniMaxAI/MiniMax-H3-Image", "vae/diffusion_pytorch_model.safetensors"), sp={}, steps=6)}
SWEEP = [[], ["--diffusion-fa"], ["--diffusion-fa", "--conv-direct", "auto,vae=on"], ["--diffusion-fa", "--vae-on-cpu"], ["--diffusion-fa", "--offload-to-cpu"]]   # on top of PLACE


def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)


def rec(**r):
    ART.mkdir(parents=True, exist_ok=True); open(ART / "results.jsonl", "a", encoding="utf-8").write(json.dumps(r) + "\n"); log("REC", json.dumps({k: v for k, v in r.items() if k not in ("argv", "dev")})[:700])


def get(tag):
    d = W / tag
    if not d.exists():
        sha = tag.split("-")[2]; fork = "-u" in tag; base = f"https://github.com/{'unslothai' if fork else 'leejet'}/stable-diffusion.cpp/releases/download/{tag}/"; v = "-vulkan" if ACC == "vulkan" else ""; pre = f"sd-{tag}" if fork else f"sd-master-{sha}"
        if WIN: names = [f"{pre}-bin-win-vulkan-x64.zip"] if v else [f"{pre}-bin-win-cpu-x64.zip", f"{pre}-bin-win-avx2-x64.zip"]
        else: names = [f"{pre}-bin-Linux-Ubuntu-{u}-x86_64{v}.zip" for u in ("22.04", "24.04")]
        z = W / f"{tag}.zip"; W.mkdir(parents=True, exist_ok=True)
        for n in names:
            try: urllib.request.urlretrieve(base + n, z); break
            except Exception as e: log(n, e)  # noqa: BLE001
        else: raise RuntimeError(f"no asset for {tag}")
        with zipfile.ZipFile(z) as f:
            for i in f.infolist():
                q = Path(d, i.filename)
                if stat.S_ISLNK(i.external_attr >> 16) and not WIN: q.parent.mkdir(parents=True, exist_ok=True); q.symlink_to(f.read(i).decode())
                else: f.extract(i, d)
        rec(kind="build", tag=tag, asset=n, sha256=hashlib.sha256(z.read_bytes()).hexdigest()); z.unlink()
    b = next(p for p in d.rglob("sd-server*") if p.suffix in ("", ".exe")); [q.chmod(0o755) for q in b.parent.iterdir() if q.is_file() and not WIN and not q.is_symlink()]; return b


class Srv:
    port = 18500

    def __init__(self, b, files, args, name):
        from pinab import Mem
        Srv.port += 1; self.port = Srv.port; self.lines = []; self.name = name; env = {k: v for k, v in os.environ.items() if "TOKEN" not in k}
        if not WIN: env["LD_LIBRARY_PATH"] = str(b.parent)
        self.argv = [str(b), "--diffusion-model", files["dit"], "--llm", files["te"], "--vae", files["vae"], "--listen-ip", "127.0.0.1", "--listen-port", str(self.port), "-v", *args]; self.mem = Mem(); self.mem.start(); self.t0 = time.time()
        self.p = subprocess.Popen(self.argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=b.parent); threading.Thread(target=self.read, daemon=True).start()
        while True:
            if self.p.poll() is not None: time.sleep(.5); raise RuntimeError(f"died rc={self.p.returncode}: " + "\n".join(self.lines[-25:]))
            try: urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/models", timeout=5).read(); break
            except Exception:  # noqa: BLE001
                if time.time() - self.t0 > 900: self.p.kill(); raise
                time.sleep(.1)
        self.ready = round(time.time() - self.t0, 2)

    def read(self):
        buf = b""
        while c := os.read(self.p.stdout.fileno(), 65536):
            x = re.split(rb"[\r\n]+", buf + c); buf = x.pop(); self.lines += [y.decode(errors="replace") for y in x if y.strip()]

    def call(self, path, body=None):
        return json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps(body).encode() if body else None, headers={"Content-Type": "application/json"}), timeout=300).read())

    def gen(self, m, steps, seed=42, batch=1, save=None):
        n = len(self.lines); t = time.time(); j = self.call("/sdcpp/v1/img_gen", dict(prompt=P[seed], negative_prompt="", width=PX, height=PX, batch_count=batch, seed=seed, output_format="png", sample_params=dict(sample_steps=steps, sample_method="euler", guidance=dict(txt_cfg=1.0), **m["sp"])))
        while True:
            if self.p.poll() is not None: raise RuntimeError("died: " + "\n".join(self.lines[-25:]))
            s = self.call(j["poll_url"])
            if s["status"] in ("completed", "failed", "cancelled"): break
            time.sleep(.05)
        w = time.time() - t
        if s["status"] != "completed": raise RuntimeError(json.dumps(s)[:500])
        time.sleep(.1); x = "\n".join(self.lines[n:]); im = [base64.b64decode(i["b64_json"]) for i in s["result"]["images"]]; assert len(im) == batch, len(im)

        def tk(*ps):
            for p in ps:
                v = [float(a) / (1000 if u == "ms" else 1) for a, u in re.findall(p, x)]
                if v: return round(sum(v), 2)
        if save:
            for i, b in enumerate(im): (ART / f"{save}_{i}.png").write_bytes(b)
        return dict(seed=seed, steps=steps, batch=batch, wall_s=round(w, 2), s_per_image=round(w / batch, 2), sampling_s=tk(r"\] sampling completed, taking ([0-9.]+) ?(m?s)", r"\] sample completed in ([0-9.]+) ?(m?s)"),
                    te_s=tk(r"get_learned_condition completed, taking ([0-9.]+) ?(m?s)", r"encode_prompt completed in ([0-9.]+) ?(m?s)"), decode_s=tk(r"decode_first_stage completed, taking ([0-9.]+) ?(m?s)", r"vae_decode completed in ([0-9.]+) ?(m?s)"), sha=hashlib.sha256(im[0]).hexdigest()[:10])

    def stop(self):
        self.mem.stop = True; self.p.terminate()
        try: self.p.wait(30)
        except Exception: self.p.kill()  # noqa: BLE001
        (ART / f"srv_{self.name}.log").write_text("\n".join(x for x in self.lines if "repack tensor" not in x)[-60000:], encoding="utf-8"); time.sleep(1); return self.mem.pk


def main():
    from huggingface_hub import hf_hub_download
    ART.mkdir(parents=True, exist_ok=True); B = {"N": get(NTAG), "U": get(UTAG)}; B["V"] = B["N"]; th = ["--threads", os.environ.get("THREADS", str(max(1, (os.cpu_count() or 2) // 2)))]
    help_u = subprocess.run([str(B["U"]), "--help"], capture_output=True, text=True, errors="replace", env=dict(os.environ, LD_LIBRARY_PATH=str(B["U"].parent))); hu = help_u.stdout + help_u.stderr; (ART / "help_upstream.txt").write_text(hu, encoding="utf-8")
    known = lambda a: all(f in hu for f in a if f.startswith("--"))  # noqa: E731
    place = os.environ.get("PLACE", "--clip-on-cpu").split(); rec(kind="host", ntag=NTAG, utag=UTAG, place=place, place_known=known(place), px=PX)
    for cell in os.environ.get("CELLS", "zimage,klein3").split(","):
        m = M[cell]; steps = int(os.environ.get(f"STEPS_{cell}", m["steps"])); files = {k: hf_hub_download(*m[k]) for k in ("dit", "te", "vae")}; best = None
        for i, extra in enumerate(SWEEP):
            a = [*th, *(x for x in place if known([x]) or not x.startswith("--")), *extra]
            if not known(a): rec(kind="sweep", cell=cell, args=a, skipped="switch unknown to upstream"); continue
            try: s = Srv(B["U"], files, a, f"{cell}_sweep{i}"); s.gen(m, 1); r = s.gen(m, min(3, steps), 43); pk = s.stop(); full = r["wall_s"] + (r["sampling_s"] or 0) / r["steps"] * (steps - r["steps"]); rec(kind="sweep", cell=cell, args=a, full_estimate=round(full, 2), peak=pk, **r)
            except Exception as e:  # noqa: BLE001
                rec(kind="sweep", cell=cell, args=a, error=str(e)[-600:]); s = locals().get("s"); s and s.p.poll() is None and s.p.kill(); continue
            if best is None or full < best[0]: best = (full, a)
        if not best: rec(kind="note", cell=cell, text="no upstream switch set ran"); continue
        A = {"N": os.environ.get(f"NARGS_{cell}", " ".join(best[1])).split(), "V": best[1], "U": best[1]}; rec(kind="arms", cell=cell, arms=A)
        for n, arm in enumerate(os.environ.get("ORDER", "NVUUVN")):
            if time.time() - T0 > BUDGET: rec(kind="note", cell=cell, text=f"time budget: not run from {n} on"); break
            try:
                s = Srv(B[arm], files, A[arm], f"{cell}_{arm}{n}"); g = [s.gen(m, steps, q, save=f"{cell}_{arm}{n}_{q}") for q in (42, 43, 44)]
                if n < 3 and BATCH > 1: g.append(s.gen(m, steps, 42, BATCH, save=f"{cell}_{arm}{n}_batch"))
                dev = [x[:200] for x in s.lines if re.search(r"ggml_vulkan: \d", x)][:2]; rec(kind="run", cell=cell, arm=arm, n=n, ready_s=s.ready, gens=g, peak=s.stop(), argv=s.argv[11:], dev=dev)
            except Exception: rec(kind="run", cell=cell, arm=arm, n=n, error=traceback.format_exc()[-1500:]); s = locals().get("s"); s and s.p.poll() is None and s.p.kill()  # noqa: BLE001
    log("ALLDONE")


if __name__ == "__main__": main()
