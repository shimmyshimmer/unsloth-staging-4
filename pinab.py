"""Old sd.cpp pin against new pin through Studio's own backend (router -> installer -> sd-server), one machine, A B B A.
A = BASE_SHA of unslothai/unsloth, B = the same tree + head.diff (empty = rehearsal, old against old).
usage: pinab.py setup|run|one ...     env: ACC=cpu|vulkan|cuda|mps  CELLS=a,b  ORDER=ABBA  BASE_SHA=...  BUDGET_MIN=n  W=workdir"""
import base64, hashlib, io, json, logging, os, platform, re, shutil, subprocess, sys, threading, time, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent; HERE = HERE if (HERE / "ref.png").exists() else Path(os.environ.get("SHIP") or os.getcwd()).resolve(); W = Path(os.environ.get("W") or "pinab_work").resolve(); ART = Path(os.environ.get("ART") or "artifacts").resolve()
if os.environ.get("BASE_ENV"): os.environ["PYTHONDONTWRITEBYTECODE"] = "1"; sys.dont_write_bytecode = True   # leave no cache files in the environment we only read
ACC = os.environ.get("ACC", "cpu"); WIN, MAC = os.name == "nt", sys.platform == "darwin"; T0 = time.time()
BASE_SHA = os.environ.get("BASE_SHA", "59eb20deae91b6ff5553c794c12adbee13abe068"); BUDGET = float(os.environ.get("BUDGET_MIN", "300")) * 60
FOX = "a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, 35mm photo"
NOOK = "a cozy reading nook with a green armchair, a tall bookshelf and a window with rain, warm lamp light"
MARKET = "a busy night market street in the rain, neon signs, reflections on wet pavement, people with umbrellas"
BR = r"a wooden shop sign that says OPEN \(24h\) and \[WELCOME\], photo"
REFKEEP = [dict(prompt="make it night, with a full moon", seed=42), dict(prompt="turn it into a watercolor painting", seed=43), dict(prompt="turn it into a watercolor painting", seed=43, ref="pixel"), dict(prompt="turn it into a watercolor painting", seed=43, ref="crop"),
           dict(prompt="turn it into a watercolor painting", seed=43, px=768), dict(prompt="add a red scarf", seed=44, px=768), dict(prompt="add a red scarf", seed=44), dict(prompt="put both animals side by side", seed=45, refs=["crop"]), dict(prompt="put both animals side by side", seed=46, refs=["pixel"]),
           dict(prompt="put both animals side by side", seed=46, ref="crop", refs=["pixel"]), dict(prompt="add a red scarf", seed=44, swap=True), dict(prompt="make it rain", seed=47)]
PLAIN = [dict(prompt=FOX, seed=42), dict(prompt=NOOK, seed=43), dict(prompt=MARKET, seed=44)]
C = {
    "zimage": dict(repo="unsloth/Z-Image-Turbo-GGUF", gguf="z-image-turbo-Q4_K_M.gguf", steps=8, guidance=0.0, px=512, gens=PLAIN),
    "zimage_m1": dict(repo="unsloth/Z-Image-Turbo-GGUF", gguf="z-image-turbo-Q3_K_M.gguf", steps=6, guidance=0.0, px=384, once=True, gens=PLAIN[:1]),   # GitHub's virtual M1 has 7 GB
    "brackets": dict(repo="unsloth/Z-Image-Turbo-GGUF", gguf="z-image-turbo-Q4_K_M.gguf", steps=4, guidance=0.0, px=512, once=True,
                     gens=[dict(prompt=BR, seed=42), dict(prompt="Poster title DAYBREAK in gold letters", seed=42)]),
    "klein3": dict(repo="unsloth/flux-3-image-klein-GGUF", gguf="flux-3-image-klein-Q4_K_M.gguf", steps=16, guidance=1.0, px=512, gens=PLAIN),
    "klein3_edit": dict(repo="unsloth/flux-3-image-klein-GGUF", gguf="flux-3-image-klein-Q4_K_M.gguf", steps=8, guidance=1.0, px=512, ref=True, once=True,
                        gens=[dict(prompt="make it night, with a full moon", seed=42), dict(prompt="turn it into a watercolor painting", seed=43)]),
    # CPU: the BF16 file as the yardstick for a Q4_K picture that changes, and Q8_0, which must not change
    "klein3_bf16": dict(repo="unsloth/flux-3-image-klein-GGUF", gguf="flux-3-image-klein-BF16.gguf", steps=16, guidance=1.0, px=512, once=True, gens=PLAIN),
    "klein3_q8": dict(repo="unsloth/flux-3-image-klein-GGUF", gguf="flux-3-image-klein-Q8_0.gguf", steps=16, guidance=1.0, px=512, once=True, gens=PLAIN[:1]),
    "zimage_bf16": dict(repo="unsloth/Z-Image-Turbo-GGUF", gguf="z-image-turbo-BF16.gguf", steps=8, guidance=0.0, px=512, once=True, gens=PLAIN),
    "klein3base": dict(repo="unsloth/flux-3-image-klein-base-GGUF", gguf="flux-3-image-klein-base-Q4_K_M.gguf", steps=8, guidance=4.0, px=512, gens=PLAIN),
    "klein3base_edit": dict(repo="unsloth/flux-3-image-klein-base-GGUF", gguf="flux-3-image-klein-base-Q4_K_M.gguf", steps=8, guidance=4.0, px=512, ref=True,
                            gens=[dict(prompt="make it night, with a full moon", seed=42), dict(prompt="turn it into a watercolor painting", seed=43)]),
    "klein3base_edit1024": dict(repo="unsloth/flux-3-image-klein-base-GGUF", gguf="flux-3-image-klein-base-Q4_K_M.gguf", steps=12, guidance=4.0, px=1024, ref=True, gens=[dict(prompt="make it night, with a full moon", seed=42)]),
    # sd.cpp#140 keeps the first FLUX.3 reference's latents: same reference again (hit), one pixel, a crop, another output size, back again, two references, then another model in between
    "refkeep": dict(repo="unsloth/flux-3-image-klein-GGUF", gguf="flux-3-image-klein-Q4_K_M.gguf", guidance=1.0, steps=4, px=512, ref=True, once=True, gens=REFKEEP, swap=("unsloth/flux-3-image-klein-base-GGUF", "flux-3-image-klein-base-Q4_K_M.gguf")),
    "refkeep1024": dict(repo="unsloth/flux-3-image-klein-GGUF", gguf="flux-3-image-klein-Q4_K_M.gguf", guidance=1.0, steps=4, px=1024, ref=True, gens=[dict(prompt=x, seed=42 + i, ref="1024") for i, x in enumerate(("make it night, with a full moon", "turn it into a watercolor painting", "add a red scarf"))]),
    "refbudget": dict(repo="unsloth/flux-3-image-klein-base-GGUF", gguf="flux-3-image-klein-base-Q4_K_M.gguf", guidance=4.0, steps=6, px=512, ref=True, once=True, memory_mode="low_vram", max_vram="2.5", gens=[dict(prompt="make it night, with a full moon", seed=42), dict(prompt="turn it into a watercolor painting", seed=43)]),
    "klein4b": dict(repo="unsloth/FLUX.2-klein-4B-GGUF", gguf="flux-2-klein-4b-Q4_K_M.gguf", steps=4, guidance=1.0, px=512, gens=PLAIN),
    "h3img": dict(repo="unsloth/MiniMax-H3-Image-GGUF", gguf="minimax_h3_image_pruned-Q4_K_M.gguf", steps=6, guidance=1.0, px=512, gens=PLAIN[:2]),
    "h3img_q8": dict(repo="unsloth/MiniMax-H3-Image-GGUF", gguf="minimax_h3_image_pruned-Q8_0.gguf", steps=6, guidance=1.0, px=1024, gens=PLAIN[:2]),
    "h3img_edit": dict(repo="unsloth/MiniMax-H3-Image-GGUF", gguf="minimax_h3_image_pruned-Q4_K_M.gguf", steps=6, guidance=1.0, px=512, ref=True,
                       gens=[dict(prompt="Keep the animal of <Picture 1> and make it night, with a full moon", seed=42), dict(prompt="Turn <Picture 1> into a watercolor painting", seed=43)]),
    "moss": dict(repo="unsloth/MOSS-Image-SFT-GGUF", gguf="MOSS-Image-SFT-Q4_K_M.gguf", steps=25, guidance=2.5, px=1024, gens=PLAIN),
    "krea2": dict(repo=os.environ.get("KREA_REPO", "vantagewithai/Krea-2-Turbo-GGUF"), gguf=os.environ.get("KREA_GGUF", "krea2_turbo-Q4_K_M.gguf"), steps=8, guidance=0.0, px=1024, gens=PLAIN[:2]),
    "krea2_lora": dict(repo=os.environ.get("KREA_REPO", "vantagewithai/Krea-2-Turbo-GGUF"), gguf=os.environ.get("KREA_GGUF", "krea2_turbo-Q4_K_M.gguf"), steps=8, guidance=0.0, px=1024, lora="krea/Krea-2-LoRA-softwatercolor", gens=PLAIN[:2]),
}
for kv in filter(None, os.environ.get("SET", "").split(";")):   # SET="klein3.steps=4;zimage.px=1024"
    k, v = kv.split("="); c, f = k.split("."); C[c][f] = type(C[c].get(f, 1))(float(v)) if f != "ngens" else int(v)
for c in C.values():
    if c.get("ngens"): c["gens"] = c["gens"][:c["ngens"]]
NOSECRET = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD", "API_KEY"))}


def log(*a): print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)


def sh(cmd, name=None, check=True, env=None, cwd=None):
    p = subprocess.run([str(x) for x in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", env=env, cwd=cwd)
    if name: ART.mkdir(parents=True, exist_ok=True); (ART / name).write_text(p.stdout[-40000:], encoding="utf-8")
    if check and p.returncode: raise RuntimeError(f"rc={p.returncode}: {cmd}\n{p.stdout[-3000:]}")
    return p.stdout


def vpy(): return W / "venv" / ("Scripts/python.exe" if WIN else "bin/python")


def bpy(): b = os.environ.get("BASE_ENV"); return Path(b) / ("Scripts/python.exe" if WIN else "bin/python") if b else None


def base_site():
    return sh([bpy(), "-c", "import sysconfig,torch,torchvision; print(sysconfig.get_paths()['purelib'])"]).strip().splitlines()[-1]


def setup():
    W.mkdir(parents=True, exist_ok=True); ART.mkdir(parents=True, exist_ok=True)
    for arm in "AB":
        r = W / f"tree_{arm}"
        if (r / "studio/backend").exists(): continue
        r.mkdir(parents=True); sh(["git", "init", "-q", r])
        sh(["git", "-C", r, "config", "core.autocrlf", "false"]); sh(["git", "-C", r, "sparse-checkout", "set", "--no-cone", "/studio/backend/", "/studio/*.py", "/scripts/", "!/studio/backend/tests/"])
        sh(["git", "-C", r, "fetch", "-q", "--depth", "1", "--filter=blob:none", "https://github.com/unslothai/unsloth", BASE_SHA]); sh(["git", "-C", r, "checkout", "-q", "FETCH_HEAD"])
        d = HERE / "head.diff"
        if arm == "B" and os.environ.get("LATE_TAG"):   # the card came before the release: wait for it, then make the same code change here
            import urllib.request
            tag = os.environ["LATE_TAG"]; u = f"https://github.com/unslothai/stable-diffusion.cpp/releases/download/{tag}/sd-prebuilt-sha256.json"
            for i in range(170):
                try: urllib.request.urlopen(u, timeout=60).read(); break
                except Exception as e: i % 10 or log("waiting for", tag, str(e)[:60]); time.sleep(60)  # noqa: BLE001
            log(sh([sys.executable, HERE / "bump.py", r, tag, "--code-only"]).strip()[-300:]); continue
        if arm == "B" and d.exists() and d.stat().st_size:   # the slim checkout holds no frontend; git on Windows may have given the file CRLF
            n = W / "head_lf.diff"; n.write_bytes(d.read_bytes().replace(b"\r\n", b"\n")); sh(["git", "-C", r, "apply", "--whitespace=nowarn", "--exclude=studio/backend/tests/*", "--exclude=studio/frontend/*", n])
            log("arm B", sh(["git", "-C", r, "diff", "--shortstat"]).strip(), re.findall(r'DEFAULT_TAG = "([^"]+)"', (r / "studio/install_sd_cpp_prebuilt.py").read_text(encoding="utf-8")))
    if not vpy().exists():
        uv = shutil.which("uv")
        if not uv: sh([sys.executable, "-m", "pip", "install", "-q", "uv"], check=False); uv = shutil.which("uv")
        if not uv and subprocess.run([sys.executable, "-m", "uv", "--version"], capture_output=True).returncode:   # a system python that refuses pip
            b = W / "uvenv"; sh([sys.executable, "-m", "venv", b], "uvenv.log"); sh([b / "bin/python", "-m", "pip", "install", "-q", "uv"], "uvenv_pip.log"); uv = b / "bin/uv"
        u = [uv] if uv else [sys.executable, "-m", "uv"]
        sys_site = os.environ.get("SYS_SITE") == "1"   # Kaggle / Colab GPU images: keep their torch, it matches the driver
        sh([*u, "venv", "-q", *(["--system-site-packages", "--python", sys.executable] if sys_site else ["--python", str(bpy()) if bpy() else os.environ.get("PY", "3.12")]), W / "venv"], "venv.log")
        pip = [*u, "pip", "install", "-q", "--python", vpy()]
        be = os.environ.get("BASE_ENV")   # an environment on this PC that has a CUDA torch: only read, never written; torch is not installed again
        if be: (W / "no_torch.txt").write_text("".join(f"{n} ; python_version < '3'\n" for n in ("torch", "torchvision", "torchaudio"))); os.environ["UV_OVERRIDE"] = str(W / "no_torch.txt"); log("torch from", base_site())
        if not sys_site and not be: sh([*pip, "torch==2.14.1", "torchvision", *([] if MAC else ["--index-url", f"https://download.pytorch.org/whl/{os.environ.get('TORCH_INDEX', 'cpu')}"])], "pip_torch.log")
        if sys_site and subprocess.run([str(vpy()), "-c", "import torch, torchvision; assert torch.cuda.is_available()"], capture_output=True).returncode: sh([*pip, "torch", "torchvision"], "pip_torch.log")
        r = W / "tree_A/studio/backend/requirements"
        for n, a in (("no-torch-runtime.txt", []), ("extras-no-deps.txt", ["--no-deps"]), ("studio.txt", []), ("diffusers-pin.txt", [])):
            try: sh([*pip, *a, "-r", r / n], f"pip_{n}.log")
            except RuntimeError as e:   # one package without a wheel here (pyarrow on Windows ARM64) must not cost the others
                log("line by line", n, str(e)[-300:]); miss = []
                for ln in (r / n).read_text(encoding="utf-8").splitlines():
                    if ln.strip() and not ln.strip().startswith(("#", "-")):
                        if subprocess.run([str(x) for x in (*pip, *a, ln.split(" #")[0].strip())], capture_output=True).returncode: miss.append(ln[:60])
                log("not installed", miss)
        if be: sh([*pip, "sympy", "networkx", "jinja2", "fsspec", "filelock", "typing_extensions", "setuptools"], "pip_torchdeps.log")
        sh([*pip, "pillow", "psutil", "numpy", "gguf", "tiktoken", "sentencepiece", "safetensors", "huggingface_hub", "hf_xet"], "pip_more.log", check=False)
    log("SETUP", sh([vpy(), "-c", f"import sys; sys.path += {[base_site()] if bpy() else []!r}; import torch,sys;print(sys.version.split()[0],torch.__version__,torch.cuda.is_available(),torch.backends.mps.is_available())"]).strip()[-200:])


def smi():
    try: return [int(x) for x in subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout.split()]
    except Exception: return []  # noqa: BLE001


def amd():
    import glob
    t = 0
    for d in glob.glob("/sys/class/drm/card*/device"):
        for n in ("mem_info_vram_used", "mem_info_gtt_used"):
            try: t += int(Path(d, n).read_text())
            except (OSError, ValueError): pass
    return t


def footprint(pid):
    import ctypes
    class RU(ctypes.Structure): _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(40)]
    r = RU(); return r.f28 if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(pid, 4, ctypes.byref(r)) == 0 else 0


class Mem(threading.Thread):
    """peaks of the sd-server process and of the card, sampled every 0.2 s"""
    def __init__(self):
        super().__init__(daemon=True); self.pk = {}; self.argv = {}; self.stop = False; self.gpu0, self.amd0 = smi() if ACC == "cuda" else [], amd()

    def up(self, k, v): self.pk[k] = max(self.pk.get(k, 0), v)

    def run(self):
        import psutil
        me = psutil.Process(); n = 0
        while not self.stop:
            n += 1
            for p in me.children(recursive=True):
                try:
                    if not p.name().startswith("sd-"): continue
                    if p.pid not in self.argv: self.argv[p.pid] = p.cmdline()
                    m = p.memory_info(); self.up("rss_mb", (getattr(m, "peak_wset", 0) or m.rss) >> 20)
                    if WIN: self.up("anon_mb", m.private >> 20)
                    elif MAC: self.up("anon_mb", footprint(p.pid) >> 20)
                    else:
                        s = Path(f"/proc/{p.pid}/status").read_text(); self.up("anon_mb", sum(int(x) for x in re.findall(r"(?:RssAnon|RssShmem):\s+(\d+)", s)) >> 10)
                except Exception: pass  # noqa: BLE001
            if ACC == "cuda" and n % 3 == 0:
                for i, (a, b) in enumerate(zip(smi(), self.gpu0)): self.up(f"gpu{i}_mb", a - b)
            if ACC == "vulkan" and not WIN: self.up("gpu_mb", (amd() - self.amd0) >> 20)
            time.sleep(.2)


def one(arm, cell, tag):
    c = C[cell]; out = ART / "runs"; out.mkdir(parents=True, exist_ok=True); rec = dict(arm=arm, cell=cell, tag=tag, gens=[]); tree = W / f"tree_{arm}"
    os.chdir(tree / "studio/backend"); sys.path.insert(0, os.getcwd()); lines = []
    if bpy(): sys.path.append(base_site()); import torch; rec["torch"] = f"{torch.__version__} {torch.cuda.is_available()} {torch.__file__}"

    class H(logging.Handler):
        def emit(self, r):
            try: m = r.getMessage()
            except Exception: return  # noqa: BLE001
            lines.append((time.time(), m))
    for n in ("core.inference.sd_cpp_server", "core.inference.sd_cpp_backend", "core.inference.sd_cpp_engine", "core.inference.diffusion_engine_router"):
        l = logging.getLogger(n); l.setLevel(logging.DEBUG); l.addHandler(H())
    mem = Mem(); mem.start()
    try:
        from core.inference import diffusion_engine_router as R, sd_cpp_args as SA
        from core.inference.diffusion_families import detect_family
        assert Path(R.__file__).is_relative_to(tree), R.__file__
        fam = detect_family(c["repo"]); t = time.time(); eng = R.select_and_activate_engine(fam, model_kind="gguf", gguf_filename=c["gguf"]); rec["select_s"] = round(time.time() - t, 2)
        rec.update(family=fam.name, engine=R.active_engine_name(), fallback=R._fallback_reason); assert rec["engine"] == "sd_cpp", rec["fallback"]
        kw = dict(loras=[(c["lora"], 1.0)]) if c.get("lora") else {}
        if c.get("lora") and fam.name == "krea-2":   # Studio refuses LoRAs for Krea-2 on sd.cpp today: lift that here, to see what both engines would do
            from core.inference import diffusion_lora as DL
            DL._NATIVE_LORA_FAMILY_TOKENS += ("krea-2",); rec["note"] = "Studio's Krea-2 LoRA refusal lifted by the test"
        if c.get("max_vram"):   # a hard VRAM budget on top of Studio's own switches
            from core.inference.sd_cpp_server import SdCppServer as SV
            real = SV.start; SV.start = lambda self, *a, extra_args=None, **k: real(self, *a, extra_args=[*(extra_args or []), "--max-vram", c["max_vram"]], **k)
        kinds = []

        def load(repo, gguf):
            t = time.time(); R.begin_load_on(eng, lambda: eng.begin_load(repo, gguf_filename=gguf, model_kind="gguf", local_files_only=tag != "warm", **({"memory_mode": c["memory_mode"]} if c.get("memory_mode") else {}), **kw)); time.sleep(.2)
            while True:
                st, pr = eng.status(), eng.load_progress()
                if pr.get("error") or (st.get("loaded") and str(getattr(eng._state, "gguf_filename", gguf)).endswith(gguf)): break
                if time.time() - t > 5400: raise TimeoutError("load")
                time.sleep(.1)
            if not st.get("loaded"): raise RuntimeError(f"load failed: {pr.get('error')}")
            return st
        t = time.time()
        if tag == "warm" and c.get("swap"): load(*c["swap"])
        st = load(c["repo"], c["gguf"])
        rec["load_s"] = round(time.time() - t, 2)
        b = eng._native_binary(eng._state); rec["tag_installed"] = SA._installed_sd_cpp_tag(str(b)); rec["status"] = {k: v for k, v in st.items() if isinstance(v, (str, int, float, bool))}
        k = {}
        if c.get("ref"):
            from PIL import Image

            def pic(kind):
                im = Image.open(HERE / "ref.png").convert("RGB")
                if kind == "pixel": p = im.getpixel((256, 200)); im.putpixel((256, 200), (255 - p[0], p[1], p[2]))
                elif kind == "crop": im = im.crop((64, 64, 448, 448))
                elif kind == "1024": im = im.resize((1024, 1024), Image.LANCZOS)
                b = io.BytesIO(); im.save(b, "PNG"); return base64.b64encode(b.getvalue()).decode()
            k = dict(workflow="edit" if getattr(fam, "reference_edit", False) else "reference", init_image=None)
        for i, g in enumerate(c["gens"][:1] if tag[0] in "wk" else c["gens"]):
            g = dict(g); px = g.pop("px", c["px"]); kind = g.pop("ref", "same"); more = g.pop("refs", [])
            if g.pop("swap", None):   # another model in between, then the first one again: nothing kept may survive
                for rp, gg in (c["swap"], (c["repo"], c["gguf"])): load(rp, gg)
            if c.get("ref"): k["init_image"] = pic(kind); k["reference_images"] = [pic(x) for x in more] or None
            kinds.append(kind + ("+" + "+".join(more) if more else ""))
            n0 = len(lines); t = time.time()
            r = eng.generate(width=px, height=px, steps=2 if tag == "warm" else c["steps"], guidance=c["guidance"], **k, **kw, **g); w = time.time() - t
            im = r["images"][0]
            if isinstance(im, str): im = base64.b64decode(im.split(",", 1)[-1])
            if isinstance(im, (bytes, bytearray)):
                from PIL import Image
                im = Image.open(io.BytesIO(im))
            im = im.convert("RGB"); im.save(out / f"{cell}_{tag}{arm}_{i}.png"); x = "\n".join(m for _, m in lines[n0:])

            def tk(p): v = [float(a) / (1000 if u == "ms" else 1) for a, u in re.findall(p, x)]; return round(sum(v), 2) if v else None
            rec["gens"].append(dict(i=i, ref=kinds[-1], px=px, hit=x.count("reference VAE cache hit"), seed=g["seed"], wall_s=round(w, 2), sampling_s=tk(r"sampling completed, taking ([0-9.]+) ?(m?s)"), te_s=tk(r"get_learned_condition completed, taking ([0-9.]+) ?(m?s)"),
                                    decode_s=tk(r"decode_first_stage completed, taking ([0-9.]+) ?(m?s)"), encode_s=tk(r"encode_first_stage completed, taking ([0-9.]+) ?(m?s)"), sha=hashlib.sha256(im.tobytes()).hexdigest()[:16]))
        import collections   # weights the build repacked, by kernel: no q4_K here means the tiled Q4_K kernel ran
        rec["repack"] = dict(collections.Counter(k for _, m in lines for k in re.findall(r"repack tensor \S+ with (\w+)", m)))
        ld = [(float(b), float(q)) for _, m in lines for b, q in re.findall(r"loading tensors completed, taking ([0-9.]+)s \(read: ([0-9.]+)s", m)]; rec["loads"] = [len(ld), sum(0.195 <= b < 0.225 for b, _ in ld), round(sum(b for b, _ in ld), 1)]   # all, those that slept out the 0.2 s, seconds
        rec["segments"] = max([int(n) for _, m in lines for n in re.findall(r"using (\d+) segments", m)] or [0])
        rec["lora_lines"] = [m[:200] for _, m in lines if re.search(r"lora", m, re.I)][-4:]
        rec["devs"] = [m[:200] for _, m in lines if re.search(r"libggml-cpu-|ggml-cpu-\w+\.dll|ggml_vulkan: \d|CUDA\d|MTL0|system_info|backend from", m)][:8]
        eng.unload()
    except Exception: rec["error"] = traceback.format_exc()[-2500:]  # noqa: BLE001
    mem.stop = True; time.sleep(.3); rec["peak"] = mem.pk; rec["argv"] = [" ".join(Path(a).name if ("/" in a or "\\" in a) else a for a in v) for v in mem.argv.values() if len(v) > 4][-2:]
    (out / f"{cell}_{tag}{arm}.log").write_text("\n".join(f"{t-T0:.2f} {m}" for t, m in lines if "repack tensor" not in m)[-60000:], encoding="utf-8")
    with open(ART / "results.jsonl", "a", encoding="utf-8") as f: f.write(json.dumps(rec) + "\n")
    print("REC", json.dumps(rec), flush=True); os._exit(1 if "error" in rec else 0)


def cuda_env(e):
    s = sh([vpy(), "-c", "import site,glob,torch,os\nd=set()\nfor p in site.getsitepackages()+[os.path.dirname(os.path.dirname(torch.__file__))]:\n  for q in ('nvidia/*/lib','nvidia/cu*/lib'):\n"
            "    for x in glob.glob(os.path.join(p,q)):\n      if glob.glob(x+'/libcudart.so*') or glob.glob(x+'/libcublas*.so*'): d.add(x)\nprint(':'.join(sorted(d)))"]).strip().splitlines()
    e["LD_LIBRARY_PATH"] = ":".join(filter(None, [s[-1] if s else "", "/usr/local/cuda/lib64", e.get("LD_LIBRARY_PATH", "")]))


def host():
    c = ["systeminfo"] if WIN else ["bash", "-c", "sysctl hw.model hw.memsize hw.ncpu machdep.cpu.brand_string; sw_vers"] if MAC else ["bash", "-c", "lscpu | head -30; free -g | head -2; nproc; df -h . | tail -1; nvidia-smi -L 2>/dev/null"]
    s = sh(c, "host.txt", check=False); log(s[:1500])


def run():
    host(); setup(); order = os.environ.get("ORDER", "ABBA"); cells = os.environ.get("CELLS", "zimage").split(","); bad = 0
    assert (HERE / "ref.png").exists(), f"no ref.png in {HERE}"
    for cell in cells:
        base = dict(NOSECRET, SHIP=str(HERE), PYTHONUTF8="1", UNSLOTH_IS_PRESENT="1", HF_HOME=str(W / "hf"), HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1", W=str(W), ART=str(ART), UNSLOTH_DISABLE_AUTO_UPDATES="1")
        if os.environ.get("SHARED_HF") == "1": base.pop("HF_HOME"); base.update({k: os.environ[k] for k in ("HF_HOME", "HF_HUB_CACHE") if os.environ.get(k)}, HF_HUB_DISABLE_IMPLICIT_TOKEN="1"); assert os.environ.get("FREE") != "1"   # a test PC: use the models it already has, delete none
        if os.environ.get("ENGINE"): base["UNSLOTH_DIFFUSION_ENGINE"] = os.environ["ENGINE"]
        if ACC == "cuda" and not WIN: cuda_env(base)
        if ACC == "mps": base["UNSLOTH_DIFFUSION_SD_CPP_MPS"] = "1"   # else Studio runs sd.cpp on the Mac's CPU
        if ACC == "cpu": base["GGML_VK_VISIBLE_DEVICES"] = ""   # an AMD host with a CPU torch would take the Vulkan build

        def go(arm, tag, extra={}):
            e = dict(base, UNSLOTH_STUDIO_HOME=str(W / f"home_{arm}"), **extra); t = time.time()
            p = subprocess.run([str(vpy()), "-u", str(Path(__file__).resolve()), "one", arm, cell, tag], env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
            m = re.findall(r"^REC (.*)$", p.stdout, re.M); r = json.loads(m[-1]) if m else {"error": p.stdout[-3000:]}
            log(cell, tag, arm, f"rc={p.returncode} {time.time()-t:.0f}s", json.dumps({k: r.get(k) for k in ("tag_installed", "load_s", "gens", "peak", "argv", "error")})[:1800])
            return p.returncode
        # warm runs: install the build, download, fill the page cache and any shader cache; never counted
        rcs = [go(a, "warm") for a in "AB"]; bad += sum(map(bool, rcs))
        if all(rcs): log("SKIP", cell, "both warm runs failed"); continue
        for i, a in enumerate(order[:2] if C[cell].get("once") else order):
            if time.time() - T0 > BUDGET: log("BUDGET reached: not run", cell, order[i:]); bad += 1; break
            bad += bool(go(a, f"r{i}"))
        if os.environ.get("KILL") and cell in os.environ.get("KILL_CELLS", "klein4b").split(","): bad += bool(go("B", "k0", dict(x.split("=", 1) for x in os.environ["KILL"].split(","))))   # the new build with a kernel switched off: old speed and old picture = the kernel ran in the B runs
        if os.environ.get("FREE") == "1":
            nxt = {C[x]["repo"] for x in cells[cells.index(cell) + 1:]}
            if C[cell]["repo"] not in nxt:
                d = W / "hf/hub" / ("models--" + C[cell]["repo"].replace("/", "--")); shutil.rmtree(d, ignore_errors=True)
    report(); log("ALLDONE bad =", bad); return 1 if bad else 0


def report():
    import statistics as st
    rows = [json.loads(x) for x in open(ART / "results.jsonl", encoding="utf-8")]
    try: (ART / "psnr.json").write_text(sh([vpy(), Path(__file__).resolve(), "psnr"]).strip().splitlines()[-1])
    except Exception as e: log("psnr failed", str(e)[-500:])  # noqa: BLE001
    for cell in dict.fromkeys(r["cell"] for r in rows):
        R = {a: [r for r in rows if r["cell"] == cell and r["arm"] == a and r["tag"][0] == "r" and "error" not in r] for a in "AB"}
        def f(a, g): v = [x for x in (g(r) for r in R[a]) if x is not None]; return v
        for name, g in (("load", lambda r: r["load_s"]), ("first", lambda r: r["gens"][0]["wall_s"]), ("later", lambda r: st.mean(x["wall_s"] for x in r["gens"][1:]) if r["gens"][1:] else None),
                        ("sampling", lambda r: sum(x["sampling_s"] or 0 for x in r["gens"])), ("decode", lambda r: sum(x["decode_s"] or 0 for x in r["gens"])), ("te", lambda r: sum(x["te_s"] or 0 for x in r["gens"])), ("encode", lambda r: sum(x["encode_s"] or 0 for x in r["gens"])),
                        *((k, (lambda r, k=k: r["peak"].get(k))) for k in ("anon_mb", "rss_mb", "gpu_mb", "gpu0_mb", "gpu1_mb"))):
            a, b = f("A", g), f("B", g)
            if a and b and (max(a) or max(b)): print(f"TABLE {cell:12s} {name:9s} A {a} B {b} B/A {st.mean(b)/st.mean(a) if st.mean(a) else 0:.3f}", flush=True)
    for cell in dict.fromkeys(r["cell"] for r in rows):   # the VAE's direct convolution on a Mac: both sides must say vae=on
        print("CONV", cell, {x: sorted({(re.findall(r"--conv-direct (\S+)", v) or ["none"])[0] for r in rows if r["cell"] == cell and r["arm"] == x for v in r.get("argv") or []}) for x in "AB"}, flush=True)
    for cell in dict.fromkeys(r["cell"] for r in rows):   # weight loads that took 0.20 to 0.22 s: the sleep that R17l removes
        print("LOADS", cell, {x: [dict(zip(("loads", "at_0.2s", "sum_s"), r["loads"]), segments=r.get("segments")) for r in rows if r["cell"] == cell and r["arm"] == x and r["tag"][0] == "r" and r.get("loads")] for x in "AB"}, flush=True)
    for r in rows:
        if r["tag"] == "k0" and "error" not in r:
            m = {x: [round(y["gens"][0]["te_s"] or 0, 2) for y in rows if y["cell"] == r["cell"] and y["arm"] == x and y["tag"][0] == "r" and "error" not in y] for x in "AB"}; h = {x: {y["gens"][0]["sha"] for y in rows if y["cell"] == r["cell"] and y["arm"] == x and y["tag"][0] == "r" and "error" not in y} for x in "AB"}
            D = lambda x: [round(y["gens"][0]["decode_s"] or 0, 2) for y in rows if y["cell"] == r["cell"] and y["arm"] == x and y["tag"][0] == "r" and "error" not in y]  # noqa: E731, B023
            print("KILL", r["cell"], os.environ.get("KILL"), "| text encoder s, new prompt: old", m["A"], "new", m["B"], "new switched off", r["gens"][0]["te_s"], "| decode s: old", D("A"), "new", D("B"), "new switched off", r["gens"][0]["decode_s"], "| picture switched off = old:", {r["gens"][0]["sha"]} == h["A"], "| new = old:", h["A"] == h["B"], flush=True)
    print("PSNR", (ART / "psnr.json").read_text() if (ART / "psnr.json").exists() else None, flush=True)


def bar(gpu, cpu):
    """old and new GPU pictures against the same picture made on the CPU (old build): the bar of sd.cpp #137. Dirs = two ART folders with the same cells and steps."""
    import numpy as np
    from PIL import Image
    im = lambda q: np.asarray(Image.open(q).convert("RGB")).astype(float); db = lambda a, b: 99.0 if not (m := ((a - b) ** 2).mean()) else round(float(10 * np.log10(65025 / m)), 2); d = []  # noqa: E731
    first = lambda f, c, x, i: next(iter(sorted((Path(f) / "runs").glob(f"{c}_r?{x}_{i}.png"))), None)  # noqa: E731
    for q in sorted((Path(cpu) / "runs").glob("*_r?A_*.png")):
        c, i = re.fullmatch(r"(.+)_r\dA_(\d+)", q.stem).groups(); o, n, cn = first(gpu, c, "A", i), first(gpu, c, "B", i), first(cpu, c, "B", i)
        if o is None or n is None: continue
        r = im(q); a, b = db(im(o), r), db(im(n), r); d.append(b - a); print("BAR", c, i, "old to CPU", a, "new to CPU", b, "difference", round(b - a, 2), "| new to old", db(im(n), im(o)), "| CPU pictures old = new:", cn is not None and db(im(cn), r) == 99.0, flush=True)
    print("BAR pictures", len(d), "mean difference", round(sum(d) / len(d), 2) if d else None, "largest loss", round(min(d), 2) if d else None, flush=True)


def psnr():
    import numpy as np
    from PIL import Image
    o = {}
    for q in sorted((ART / "runs").glob("*_[rk]*.png"), key=lambda q: (q.stem.rsplit("_", 2)[0], q.stem.rsplit("_", 2)[2], q.stem.rsplit("_", 2)[1].replace("k", "z"))):
        cell, t, i = re.fullmatch(r"(.+)_([rk]\d[AB])_(\d+)", q.stem).groups() if re.fullmatch(r"(.+)_([rk]\d[AB])_(\d+)", q.stem) else (None,) * 3
        if cell is None: continue
        k = f"{cell}_{i}"; a = np.asarray(Image.open(q)).astype(float)
        if k not in o: o[k] = {"ref": t}; o[k + "_"] = a; continue
        m = ((a - o[k + "_"]) ** 2).mean(); o[k][t] = 99.0 if m == 0 else round(float(10 * np.log10(65025 / m)), 2)
    print(json.dumps({k: v for k, v in o.items() if not k.endswith("_")}))


if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else "run"
    if m == "one": one(*sys.argv[2:5])
    if m == "bar": sys.exit(subprocess.run([str(vpy()), str(Path(__file__).resolve()), "bar_", *sys.argv[2:4]]).returncode)
    if m == "bar_": bar(*sys.argv[2:4]); sys.exit(0)
    elif m == "setup": setup()
    elif m == "psnr": psnr()
    else: sys.exit(run())
