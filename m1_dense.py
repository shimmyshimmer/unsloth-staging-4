"""R9v on a real (virtual M1) MPS device: a random-weight Wan 2.2 5B GGUF through Studio's own VideoBackend.
usage: m1_dense.py build SRC OUT | cell SRC OUT NAME | report OUT"""
import asyncio, ctypes, gc, hashlib, json, os, shutil, sys, threading, time, traceback
from pathlib import Path

GIB = 2**30; MODE, SRC = sys.argv[1], Path(sys.argv[2]).resolve(); OUT = Path(sys.argv[3] if len(sys.argv) > 3 else sys.argv[2]).resolve()
FAMN = "wan2.2-ti2v-5b"; GEN = dict(width=256, height=256, num_frames=5, steps=6, guidance=1.0)
DRY = os.environ.get("DRY_CPU") == "1"   # logic only on a Linux CPU: the video load is told the device is mps
CELLS = ["off", "on_keep", "guard_mid", "guard_idle", "second_image_fit", "second_chat_fit"] if DRY else ["off", "default", "on", "on_keep", "guard_mid", "guard_idle", "guard_host", "second_image", "second_image_fit", "second_chat", "second_chat_fit", "oom"]


def tiny(name, big=False):
    sys.path.insert(0, str(SRC / ".github/scripts/diffusion_mini"))
    from studio_regress.dmini import families, tiny as t  # noqa: F401
    if big: t.FAMILIES[name].components["transformer"].overrides.update(num_attention_heads=24, num_layers=3, ffn_dim=3072)
    from studio_regress.dmini import ci_shard
    assert ci_shard.fetch_configs([name]) == 0
    return Path(t.build(name))


def to_original(k):
    top = "blocks." not in k
    for a, b in ([("condition_embedder.time_embedder.linear_1", "time_embedding.0"), ("condition_embedder.time_embedder.linear_2", "time_embedding.2"), ("condition_embedder.text_embedder.linear_1", "text_embedding.0"),
                  ("condition_embedder.text_embedder.linear_2", "text_embedding.2"), ("condition_embedder.time_proj", "time_projection.1"), ("proj_out", "head.head"), ("scale_shift_table", "head.modulation")] if top else
                 [("attn1", "self_attn"), ("attn2", "cross_attn"), (".to_out.0.", ".o."), (".to_q.", ".q."), (".to_k.", ".k."), (".to_v.", ".v."), ("scale_shift_table", "modulation"), ("ffn.net.0.proj", "ffn.0"),
                  ("ffn.net.2", "ffn.2"), ("norm2", "norm3")]): k = k.replace(a, b)
    return k


def build():
    import gguf, numpy as np
    from safetensors.torch import load_file
    OUT.mkdir(parents=True, exist_ok=True); base = OUT / "base"; shutil.rmtree(base, ignore_errors=True); shutil.copytree(tiny(FAMN, True), base)
    shutil.rmtree(OUT / "zimage", ignore_errors=True); shutil.copytree(tiny("z-image"), OUT / "zimage")
    sd = {}
    for f in (base / "transformer").glob("*.safetensors"): sd.update(load_file(f))
    from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers as conv
    import torch as _t
    back = set(conv({to_original(k): _t.zeros(1) for k in sd})); assert back == set(sd), sorted(back ^ set(sd))[:10]
    d = OUT / "gguf"; d.mkdir(exist_ok=True); w = gguf.GGUFWriter(d / "Wan2.2-TI2V-5B-Q4_K_M.gguf", "wan"); w.add_quantization_version(2); w.add_file_type(15)
    T = gguf.GGMLQuantizationType; bs, sz = gguf.GGML_QUANT_SIZES[T.Q4_K]; rng = np.random.default_rng(0); nq = dense = 0
    for k, v in sorted(sd.items()):
        n = to_original(k)
        if "blocks." in k and k.endswith("weight") and v.ndim == 2 and v.shape[1] % bs == 0:
            raw = rng.integers(0, 256, (v.shape[0], v.shape[1] // bs, sz), dtype=np.uint8); s = float(v.float().std()) / 90
            for off in (0, 2):   # d and dmin: weights of about the tiny copy's own size, centred near zero
                b = np.float16(rng.uniform(.8, 1.2, raw.shape[:2]) * s * (1 if off == 0 else 7.5)).view(np.uint16); raw[..., off] = b & 255; raw[..., off + 1] = b >> 8
            w.add_tensor(n, raw.reshape(v.shape[0], -1), raw_dtype=T.Q4_K); nq += 1; dense += v.numel() * 2
        else: w.add_tensor(n, v.float().numpy())
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    print("built", nq, "Q4_K tensors, dense GiB", round(dense / GIB, 3), [round(p.stat().st_size / 2**20) for p in d.iterdir()], flush=True)


class RU(ctypes.Structure): _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(40)]


def footprint():
    try:
        r = RU(); ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 4, ctypes.byref(r)); return r.f7   # ri_phys_footprint
    except Exception: return 0  # noqa: BLE001


class Lab:
    def __init__(self, name):
        self.name = name; self.rec = dict(cell=name, checks={}, releases=[], clips=[]); self.ballast = []; self.host = []; self.on_step = None; self.frames = None
        os.chdir(SRC / "studio/backend"); sys.path.insert(0, os.getcwd())
        import torch, core.inference.video as V
        self.t, self.V = torch, V; assert Path(V.__file__).is_relative_to(SRC), V.__file__; assert DRY or torch.backends.mps.is_available(), "no MPS"
        self.rec.update(torch=torch.__version__, recommended_gib=0 if DRY else round(torch.mps.recommended_max_memory() / GIB, 2))
        orig = V.VideoBackend._encode_mp4

        def grab(frames, *a, **k): self.frames = frames; return orig(frames, *a, **k)
        V.VideoBackend._encode_mp4 = staticmethod(grab)
        self.dc = None
        try:
            from core.inference import diffusion_gguf_dense_cache as dc
            if hasattr(dc, "release_kept"): self.dc = dc
        except ImportError: pass
        if self.dc and name not in ("off", "default"):
            dc._RESERVE_MIN_BYTES, dc._RESERVE_FRACTION = int(.75 * GIB), 0.0   # a 7 GB VM is under the shipped 8 GiB reserve
            if name != "on": dc._DECODE_ROOM_BYTES = 0
        if self.dc:
            real = dc.release_kept

            def rel(reason, **k):
                b = self.mem(); n = real(reason, **k); a = self.mem()
                if n: self.rec["releases"].append(dict(reason=reason, kept_mib=round(n / 2**20, 1), driver_drop_mib=round(b["driver"] - a["driver"], 1), current_drop_mib=round(b["current"] - a["current"], 1), before=b, after=a, **k))
                return n
            dc.release_kept = rel
        if DRY and self.dc:
            inst = V._install_video_gguf_dense_cache; V._install_video_gguf_dense_cache = lambda views, device, **k: inst(views, "mps", **k)
        from utils.hardware import DeviceType, get_device, hardware as hw; get_device()
        if not DRY: hw.DEVICE = DeviceType.MLX   # what Studio detects on a Mac with its full MLX stack
        self.rec["studio_device"] = str(get_device())
        self.eng = V.get_video_backend()

    def mem(self):
        if DRY: return dict(current=0, driver=0, footprint=0)
        self.t.mps.synchronize(); m = self.t.mps
        return dict(current=round(m.current_allocated_memory() / 2**20, 1), driver=round(m.driver_allocated_memory() / 2**20, 1), footprint=round(footprint() / 2**20, 1))

    def check(self, k, ok, note=None): self.rec["checks"][k] = bool(ok); print("CHECK", self.name, k, bool(ok), note if note is not None else "", flush=True)

    def wait(self, eng):
        t0 = time.time()
        while True:
            p = eng.load_progress() or {}
            if p.get("phase") == "ready": return
            if p.get("phase") == "error": raise RuntimeError(p.get("error"))
            if time.time() - t0 > 600: raise TimeoutError(str(p))
            time.sleep(.1)

    def load(self):
        self.rec["mem_start"] = self.mem()
        self.eng.begin_load(str(OUT / "gguf"), gguf_filename="Wan2.2-TI2V-5B-Q4_K_M.gguf", base_repo=str(OUT / "base"), family_override=FAMN, model_kind="gguf", local_files_only=True, allow_oversized_load=True, memory_mode="fast")
        self.wait(self.eng); st = self.eng.status() or {}; self.pipe = self.eng._state.pipe; self.dit = self.pipe.transformer
        self.rec.update(mem_loaded=self.mem(), device=str(next(self.dit.parameters()).device), dit=type(self.dit).__name__, optims=list(st.get("speed_optims") or getattr(self.eng._state, "speed_optims", ()) or ()),
                        offload=st.get("offload_policy"), gguf_layers=sum(type(m).__name__ == "GGUFLinear" for m in self.dit.modules()))
        if self.dc: self.rec["free_gib"] = round(self.dc.free_bytes("mps") / GIB, 2)
        self.n = 0

        def pre(mod, args, kwargs=None): self.n += 1; self.on_step and self.on_step(self.n)
        self.dit.register_forward_pre_hook(pre)

    def kept(self, dit=None): return round(self.dc.kept_bytes(dit or self.dit) / 2**20, 1) if self.dc else 0.0

    def clip(self, seed=1, prompt="a red fox in the snow", on_step=None, **kw):
        import numpy as np
        ks = []; self.n = 0

        def st(i): ks.append(self.kept()); on_step and on_step(i)
        self.on_step = st; c0 = dict(self.dc.COUNTS) if self.dc else {}; t = time.time()
        self.eng.generate(prompt=prompt, seed=seed, **{**GEN, **kw}); self.on_step = None
        a = np.asarray(self.frames); a = a if a.dtype == np.uint8 else (np.clip(a, 0, 1) * 255).round().astype(np.uint8)
        r = dict(sha=hashlib.sha256(a.tobytes()).hexdigest()[:16], shape=list(a.shape), std=round(float(a.astype(float).std()), 2), seed=seed, wall_s=round(time.time() - t, 2), kept_at_step_mib=ks, kept_after_mib=self.kept(),
                 counts={k: v - c0.get(k, 0) for k, v in self.dc.COUNTS.items()} if self.dc else {}, mem=self.mem()); self.rec["clips"].append(r); print("CLIP", self.name, json.dumps(r), flush=True); return r

    def press(self, left_gib):
        if DRY: self.real_free = self.dc.free_bytes; self.dc.free_bytes = lambda *a, **k: int(left_gib * GIB); return 0
        # buffers above 1 GiB, so each gets a Metal heap of its own and does not pin the kept weights' heaps
        got = 0
        while (f := self.dc.free_bytes("mps", shared=False)) > left_gib * GIB and len(self.ballast) < 5:
            n = int(max(1.05 * GIB, f - left_gib * GIB)); self.ballast.append(self.t.ones(n // 4, dtype=self.t.float32, device="mps")); self.t.mps.synchronize(); got += n
        return round(got / GIB, 2)

    def press_host(self, left_gib):
        # another process with wired pages, as a second app
        import psutil, subprocess
        code = ("import ctypes,mmap,os,psutil,sys,time\nL=ctypes.CDLL(None);M=[];b=os.urandom(1<<26);w=0;said=0;T=float(sys.argv[1])*2**30\nwhile 1:\n"
                " while psutil.virtual_memory().available>T and len(M)<92:\n  m=mmap.mmap(-1,1<<26);m[:]=b;w+=L.mlock(ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(m))),ctypes.c_size_t(1<<26))==0;M.append(m)\n"
                " if not said: print(len(M)*64,w*64,flush=True);said=1\n time.sleep(.05)")
        self.app = subprocess.Popen([sys.executable, "-c", code, str(left_gib)], stdout=subprocess.PIPE, text=True); return self.app.stdout.readline().strip()

    def free(self):
        self.ballast.clear(); gc.collect()
        if getattr(self, "app", None): self.app.kill(); self.app.wait(); self.app = None; time.sleep(3)
        if DRY: self.dc.free_bytes = self.real_free
        else: self.t.mps.empty_cache()

    def unload(self):
        dit = self.dit; self.rec["mem_before_unload"] = self.mem(); self.rec["kept_before_unload"] = self.kept(); self.eng.unload(); gc.collect(); self.rec["mem_after_unload_ref_held"] = self.mem()
        self.check("unload_nothing_kept", self.kept(dit) == 0); del dit; self.pipe = self.dit = None; gc.collect(); DRY or self.t.mps.empty_cache(); self.rec["mem_after_unload"] = self.mem()


def cell(name):
    if name == "off": os.environ["UNSLOTH_VIDEO_GGUF_DENSE_CACHE"] = "0"
    L = Lab(name); r = L.rec
    try:
        body(L, name)
    except Exception as e:  # noqa: BLE001
        r["error"] = f"{type(e).__name__}: {e}"[:1500]; r["tb"] = traceback.format_exc()[-3500:]; print(r["tb"], flush=True)
    if not DRY and r["releases"]: L.check("memory_back_at_once", all(x["current_drop_mib"] >= .9 * x["kept_mib"] for x in r["releases"]), [(x["reason"], x["kept_mib"], x["current_drop_mib"], x["driver_drop_mib"], round(x["before"]["footprint"] - x["after"]["footprint"])) for x in r["releases"]])
    (OUT / f"cell_{SRC.name}_{name}.json").write_text(json.dumps(r, indent=1)); print("CELL", name, json.dumps({k: v for k, v in r.items() if k not in ("clips", "tb")}), flush=True)
    sys.stdout.flush(); os._exit(1 if r.get("error") or not all(r["checks"].values()) else 0)


def body(L, name):
    t = L.t; dc = L.dc; L.load(); r = L.rec
    L.check("on_mps", (DRY or r["device"].startswith("mps")) and r["gguf_layers"] >= 30, (r["device"], r["gguf_layers"]))
    if name in ("off", "default"):
        for s in (1, 1, 2): L.clip(s)
        L.check("nothing_kept", all(not any(c["kept_at_step_mib"]) for c in r["clips"])); L.check("repeatable", r["clips"][0]["sha"] == r["clips"][1]["sha"]); return L.unload()
    a = L.clip(1); L.check("filled", a["kept_at_step_mib"][-1] > 300, a["kept_at_step_mib"]); L.check("hits", a["counts"]["hits"] > 0)
    if name == "on":
        L.check("released_before_decode", a["kept_after_mib"] == 0 and any("decode" in x["reason"] for x in r["releases"])); b = L.clip(1); L.check("refilled_next_clip", b["kept_at_step_mib"][-1] == a["kept_at_step_mib"][-1])
        L.check("same_clip", a["sha"] == b["sha"]); L.clip(2)
    elif name == "on_keep":
        L.check("kept_through_decode", a["kept_after_mib"] == a["kept_at_step_mib"][-1]); b = L.clip(1); L.check("no_refill_needed", b["counts"]["cached"] == 0 and b["counts"]["hits"] > a["counts"]["hits"]); L.check("same_clip", a["sha"] == b["sha"]); L.clip(2)
    elif name == "guard_mid":
        c = L.clip(1, on_step=lambda i: i == 3 and (r.__setitem__("ballast_chunks", L.press(.2)), time.sleep(1.1)))
        L.check("metal_blocks_back_mid_clip", any(x["driver_drop_mib"] > 900 for x in r["releases"]), [x["driver_drop_mib"] for x in r["releases"]])
        L.check("released_mid_clip", c["kept_at_step_mib"][2] > 300 and c["kept_after_mib"] == 0 and any(x.get("refill") is False for x in r["releases"]), c["kept_at_step_mib"]); L.check("same_clip", a["sha"] == c["sha"])
        L.free(); d = L.clip(1); L.check("stays_off_until_reload", not any(d["kept_at_step_mib"])); L.check("same_clip_after", a["sha"] == d["sha"])
        L.eng.unload(); L.pipe = L.dit = None; gc.collect(); L.load(); e = L.clip(1); L.check("fills_after_reload", e["kept_at_step_mib"][-1] > 300); L.check("same_clip_reloaded", a["sha"] == e["sha"])
    elif name in ("guard_idle", "guard_host"):
        from core.inference import media_keepwarm as mk
        asyncio.run(mk.idle_unload_step()); L.check("stays_when_roomy", L.kept() > 300); r["ballast_chunks"] = L.press(.2) if name == "guard_idle" else L.press_host(.2); r["free_gib_pressed"] = round(dc.free_bytes("mps", shared=False) / GIB, 3)
        seen = []   # the server's loop looks again and again; free memory moves while another app presses
        for _ in range(40):
            seen.append(round(dc.free_bytes("mps", shared=False) / GIB, 3)); asyncio.run(mk.idle_unload_step())
            if L.kept() == 0: break
            time.sleep(.25)
        r["free_seen_gib"] = seen; L.check("released_idle", L.kept() == 0, seen); L.free(); b = L.clip(1); L.check("refilled", b["kept_at_step_mib"][-1] > 300, b["kept_at_step_mib"]); L.check("same_clip", a["sha"] == b["sha"])
    elif name.startswith("second_"):
        from core.inference import gpu_arbiter as arb, gpu_residency as gr
        from core.inference.diffusion import get_diffusion_backend
        fit = gr.can_load_alongside; r["fit"] = []   # _fit: the answer "it fits" is forced; without it Studio's own reading decides

        def fits(owner, need):
            x = fit(owner, need); r["fit"].append((owner, L.kept(), bool(x[0]), {k: v for k, v in (x[1] or {}).items() if isinstance(v, (int, float, str, bool))})); return (True, x[1]) if name.endswith("_fit") else x
        gr.can_load_alongside = fits
        arb.acquire_for(arb.VIDEO, lambda: None, need_mib={0: 900}, policy="fit"); L.check("registered", arb.VIDEO in arb.residents())
        if "image" in name:
            img = get_diffusion_backend(); m0 = L.mem()
            arb.acquire_for(arb.DIFFUSION, lambda: img.begin_load(str(OUT / "zimage"), local_files_only=True, allow_oversized_load=True), need_mib={0: 300}, policy="fit"); L.check("released_for_image_load", L.kept() == 0 and any("is loading" in x["reason"] for x in r["releases"]))
            L.wait(img); res = img.generate(prompt="a green bird", seed=3, width=256, height=256, steps=2, guidance=0.0); L.check("image_rendered", bool(res.get("images"))); r["video_kept"] = L.eng._state is not None and arb.VIDEO in arb.residents()
            r["mem_image_loaded"] = (m0, L.mem()); L.check("fit_check_saw_no_kept_weights", r["fit"] and all(x[1] == 0 for x in r["fit"]), r["fit"])
            if not r["video_kept"]:   # Studio judged that both do not fit and unloaded the video: allowed without _fit, and nothing may stay kept
                L.check("evicted_not_forced", not name.endswith("_fit")); L.check("nothing_left_kept", L.kept() == 0); img.unload(); return
            b = L.clip(1); L.check("refills_after_idle_release", b["kept_at_step_mib"][-1] > 300); L.check("same_clip", a["sha"] == b["sha"]); img.unload()
        else:
            box = {}

            def go(i):
                if i == 3: th = threading.Thread(target=lambda: box.update(x=arb.acquire_for(arb.CHAT, lambda: None, need_mib=gr.ChatNeed({0: 256}), policy="fit"))); th.start(); th.join(60); box["done"] = not th.is_alive()
            try: c = L.clip(1, on_step=go)
            except RuntimeError as e:   # no room: the running clip is cancelled for the chat model, as before this change
                r["clip_cancelled"] = str(e); L.check("cancel_not_forced", not name.endswith("_fit") and not all(x[2] for x in r["fit"])); L.check("nothing_left_kept", L.kept() == 0); return
            L.check("chat_acquired_during_render", box.get("done")); L.check("released_for_chat", any("chat is loading" in x["reason"] and x.get("refill") is False for x in r["releases"]), [x["reason"] for x in r["releases"]])
            L.check("rest_of_clip_without_cache", c["kept_after_mib"] == 0); L.check("same_clip", a["sha"] == c["sha"])
    elif name == "oom":
        import core.inference.diffusion_vae_oom as vo  # noqa: F401
        real = dc.make_room_for_decode; seen = {}

        def tight(vae, z):   # the decode starts with 60 MiB to grow into: a real Metal out-of-memory while weights are kept
            n = real(vae, z); L.t.mps.empty_cache(); d = t.mps.driver_allocated_memory(); seen.update(kept=L.kept(), driver=round(d / 2**20)); t.mps.set_per_process_memory_fraction((d + 60 * 2**20) / t.mps.recommended_max_memory()); return n
        dc.make_room_for_decode = tight
        try: b = L.clip(1)
        finally: t.mps.set_per_process_memory_fraction(1.7); dc.make_room_for_decode = real
        r["oom_seen"] = seen; L.check("oom_released_kept", any("ran out" in x["reason"] for x in r["releases"]), [x["reason"] for x in r["releases"]]); L.check("same_clip", a["sha"] == b["sha"])
    L.unload()


def report():
    C = {p.stem[5:]: json.loads(p.read_text()) for p in sorted(OUT.glob("cell_*.json"))}; bad = []
    ref = {}
    C = {k: c for k, c in C.items() if not k.startswith("prev")}
    for k, c in C.items():
        for x in c["clips"]: ref.setdefault(x["seed"], {}).setdefault(x["sha"], []).append(k)
        u = c.get("mem_after_unload", {}); print(f"{k:28s} {'ERROR ' + c['error'][:160] if c.get('error') else 'ok':6s} fails={[n for n, v in c['checks'].items() if not v]} peak_kept={max([max(x['kept_at_step_mib'], default=0) for x in c['clips']], default=0)} unload driver {c.get('mem_before_unload', {}).get('driver')} -> {u.get('driver')} footprint {c.get('mem_before_unload', {}).get('footprint')} -> {u.get('footprint')} rel={[(x['reason'], x['kept_mib'], x['driver_drop_mib']) for x in c['releases']]}")
        if c.get("error") or not all(c["checks"].values()): bad.append(k)
    for s, d in ref.items(): print("seed", s, "distinct outputs:", len(d), {h: len(v) for h, v in d.items()}); len(d) == 1 or bad.append(f"seed{s}")
    print("REPORT cells", len(C), "bad", bad); sys.exit(1 if bad else 0)


if MODE == "build": build()
elif MODE == "cell": cell(sys.argv[4])
else: report()
