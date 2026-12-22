"""R11e on macOS: Studio's own load + generate routes, a tiny random Z-Image GGUF, MLX for the base image and Diffusers (MPS) for the face crop.
Only SAM 3 is a stub (one face box; it does real MPS work). usage: detailer_mac.py build SRC OUT | run SRC OUT ARM COEXIST"""
import asyncio, functools, glob, json, os, shutil, sys, threading, time, traceback
from pathlib import Path

MODE, SRC, OUT = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve(); DRY = os.environ.get("DRY_CPU") == "1"
sys.path.insert(0, str(SRC / "studio/backend"))


def comfy(k):
    for a, b in ((r"all_x_embedder.2-1.", "x_embedder."), ("all_final_layer.2-1.", "final_layer."), (".attention.to_out.0.", ".attention.out."), (".attention.norm_q.", ".attention.q_norm."), (".attention.norm_k.", ".attention.k_norm.")): k = k.replace(a, b)
    return k


def build():
    import gguf, numpy as np, torch
    from gguf import quants
    from safetensors.torch import load_file
    sys.path.insert(0, str(SRC / ".github/scripts/diffusion_mini"))
    from studio_regress.dmini import ci_shard, families, tiny as t  # noqa: F401
    c = t.FAMILIES["z-image"].components
    c["transformer"].overrides.update(n_layers=2, n_refiner_layers=2); c["vae"] = t.Comp("diffusers")   # mflux's Z-Image VAE has one fixed size
    assert ci_shard.fetch_configs(["z-image"]) == 0
    base = OUT / "Z-Image-Turbo"; shutil.rmtree(base, ignore_errors=True); shutil.copytree(t.build("z-image"), base)
    sd = {}
    for f in (base / "transformer").glob("*.safetensors"): sd.update(load_file(f))
    new = {}
    for k, v in sd.items():
        if ".attention.to_q." in k: new[k.replace("to_q", "qkv")] = torch.cat([sd[k], sd[k.replace("to_q", "to_k")], sd[k.replace("to_q", "to_v")]])
        elif ".attention.to_k." not in k and ".attention.to_v." not in k: new[comfy(k)] = v
    for q in ("Q4_0", "Q8_0"):
        d = OUT / "gguf"; d.mkdir(parents=True, exist_ok=True); w = gguf.GGUFWriter(d / f"z-image-turbo-{q}.gguf", "lumina2"); w.add_quantization_version(2); T = getattr(gguf.GGMLQuantizationType, q); n = 0
        for k, v in sorted(new.items()):
            a = v.float().numpy()
            if k.endswith(".weight") and a.ndim == 2 and "refiner" in k + "refiner" * ("layers." in k) and a.shape[1] % 32 == 0 and min(a.shape) >= 32: w.add_tensor(k, quants.quantize(a, T), raw_dtype=T); n += 1
            else: w.add_tensor(k, a)
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close(); print("built", q, n, "quantised of", len(new), flush=True)
    print("TE", {k: v for k, v in json.loads((base / "text_encoder/config.json").read_text()).items() if isinstance(v, int)})


def shrink_mflux():
    """mflux hard-codes the full Z-Image sizes: give its classes the tiny copy's."""
    import mflux.models.z_image.z_image_initializer as zi
    import mflux.models.z_image.model.z_image_text_encoder.text_encoder as te
    from mflux.models.z_image.weights import z_image_weight_definition as wd
    te_c = json.loads((OUT / "Z-Image-Turbo/text_encoder/config.json").read_text()); tr = json.loads((OUT / "Z-Image-Turbo/transformer/config.json").read_text())
    kw = {k: te_c[k] for k in ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "intermediate_size", "head_dim")}
    T = te.TextEncoder
    class Tiny(T):  # noqa: E306
        def __init__(self): super().__init__(**kw)
    zi.TextEncoder = te.TextEncoder = Tiny; T._get_causal_mask = staticmethod(T._get_causal_mask)
    Z = zi.ZImageTransformer
    class TinyZ(Z):  # noqa: E306
        def __init__(self): super().__init__(dim=tr["dim"], n_layers=tr["n_layers"], n_refiner_layers=tr["n_refiner_layers"], n_heads=tr["n_heads"], cap_feat_dim=tr["cap_feat_dim"])
    zi.ZImageTransformer = TinyZ
    get = wd.ZImageWeightDefinition.get_components

    def comps():
        out = get()
        for c in out:
            n = {"transformer": tr["n_layers"], "text_encoder": te_c["num_hidden_layers"]}.get(c.name)
            if n: object.__setattr__(c, "num_layers", n)
        return out
    wd.ZImageWeightDefinition.get_components = staticmethod(comps)


def run(arm, coexist):
    import io, base64
    import torch
    from PIL import Image
    os.environ["UNSLOTH_DIFFUSION_MLX_COEXIST"] = coexist; os.environ["UNSLOTH_STUDIO_HOME"] = str(OUT / f"home_{arm}_{coexist}")
    os.chdir(SRC / "studio/backend"); shrink_mflux()
    from core.inference import diffusion_detailer as det, diffusion_engine_router as router, diffusion_segment as seg, mlx_diffusion_routing as routing
    assert Path(det.__file__).is_relative_to(SRC)
    if DRY: router._mlx_host_refusal = lambda: None
    else: assert torch.backends.mps.is_available()
    import mlx.core as mx
    from models.inference import DiffusionDetailerSpec, DiffusionGenerateRequest, DiffusionLoadRequest
    from routes import inference as routes
    R = dict(arm=arm, coexist=coexist, checks={}, mlx_device=str(mx.default_device()), torch=torch.__version__); served = []; seg_log = []; hook = [None]; rendering = [0]; linger = [0]; finding = threading.Event()

    def check(k, ok, note=""): R["checks"][k] = bool(ok); print("CHECK", arm, coexist, k, bool(ok), str(note)[:700], flush=True)

    class Stub:   # SAM 3's place: one face, real GPU work, and a note of whether a render ran beside it
        def segment(self, image, prompt, **k):
            x = torch.rand(512, 512, device="cpu" if DRY else "mps"); beside = rendering[0]
            for _ in range(20): x = torch.tanh(x @ x)
            if linger[0]:   # keep the GPU busy, as a slow detection would, until another render has finished beside it or 8 s passed
                finding.set(); n, t0 = len(served), time.time()
                while len(served) == n and time.time() - t0 < 8: x = torch.tanh(x @ x); x.sum().item(); beside = max(beside, rendering[0])
                seg_log.append(dict(finished_beside=[s[:3] for s in served[n:]], beside=beside, find_s=round(time.time() - t0, 2)))
            x.sum().item(); w, h = image.size; plane = torch.full((h, w), -5.0); plane[h // 4:3 * h // 4, w // 4:3 * w // 4] = 5.0
            seg_log.append(dict(beside=max(beside, rendering[0]), device=str(x.device)))
            if hook[0]: f, hook[0] = hook[0], None; f()
            return seg.SegmentResult(mask_png=b"x", width=w, height=h, instances=[seg.Instance("face", .95, (w / 4, h / 4, 3 * w / 4, 3 * h / 4))], instance_logits=[plane], device=str(x.device), precision="fp32")
    stub = Stub(); seg.get_segmenter = lambda: stub; seg.release_segmenter = lambda *a, **k: None; seg.transformers_supports_sam3 = lambda: True; seg.model_dir = lambda: str(OUT)

    def load(gg="z-image-turbo-Q4_0.gguf", **k):
        asyncio.run(routes.load_diffusion_model_gated(DiffusionLoadRequest(model_path=str(OUT / "gguf"), gguf_filename=gg, model_kind="gguf", base_repo=str(OUT / "Z-Image-Turbo"), family_override="z-image", **k), "unsloth", user_initiated=True)); t0 = time.time()
        while True:
            p = router.get_active_diffusion_engine().load_progress() or {}
            if p.get("phase") == "ready": break
            if p.get("phase") == "error" or time.time() - t0 > 400: raise RuntimeError(f"load: {p}")
            time.sleep(.1)
        E = router.get_active_diffusion_engine()
        for name, b in (("mlx", getattr(E, "_mlx", lambda: None)()), ("diffusers", getattr(E, "_diffusers", lambda: None)())):
            if b is None or getattr(b, "_ci", 0): continue
            g = b.generate; b._ci = 1

            def wrap(*a, __g=g, __n=name, **kw):
                rendering[0] += 1; dev = str(mx.default_device()) if __n == "mlx" else str(getattr(__g.__self__._state.pipe.transformer, "device", "?"))
                try: out = __g(*a, **kw)
                finally: rendering[0] -= 1
                served.append((__n, "inpaint" if kw.get("mask_image") else "txt2img", dev, out.get("transformer_quant"), out.get("text_encoder_quant"))); return out
            wrap.__signature__ = __import__("inspect").signature(g); b.generate = wrap
        return E

    def gen(detailer=True, seed=7, steps=2):
        served.clear(); r = asyncio.run(routes._generate_diffusion_image_core(DiffusionGenerateRequest(prompt="portrait of a person", seed=seed, steps=steps, width=256, height=256, guidance=0.0, detailer=DiffusionDetailerSpec(guide_size=256, max_size=256) if detailer else None)))
        im = r.images[0]; ident = getattr(im, "id", None); meta = ""
        for f in glob.glob(os.environ["UNSLOTH_STUDIO_HOME"] + f"/**/{ident}*.png", recursive=True): i = Image.open(f); i.load(); meta = " ".join(str(v) for v in i.info.values()); png = i.convert("RGB")
        return dict(detailer=im.detailer, served=list(served), meta=meta, png=png)
    HEAD = arm == "head"
    try:
        E = load(); R["engine"] = type(E).__name__; check("routed_engine", isinstance(E, routing.RoutedMlxEngine), router.active_engine_name())
        plain = gen(False); check("plain_on_mlx", plain["served"] and plain["served"][0][0] == "mlx" and (DRY or "gpu" in plain["served"][0][2]), plain["served"])
        a = gen(); R["served"] = a["served"]; d = a["detailer"] or {}
        check("mlx_then_diffusers", [s[:2] for s in a["served"]] == [("mlx", "txt2img"), ("diffusers", "inpaint")] and (DRY or "mps" in a["served"][1][2]), a["served"])
        R["detailer"] = {k: v for k, v in d.items() if k in ("error", "detections", "model", "detect_device")}
        diff = lambda x, y: int(abs(__import__("numpy").asarray(x["png"], dtype=int) - __import__("numpy").asarray(y["png"], dtype=int)).max())  # noqa: E731
        kept = "error" not in d and len(d.get("detections") or []) == 1; R["kept"], R["meta_adetailer"], R["max_pixel_change"] = kept, "ADetailer model" in a["meta"], diff(plain, a)
        check("fix_kept" if HEAD else "base_throws_the_fix_away", (kept and R["meta_adetailer"] and R["max_pixel_change"] > 0) if HEAD else (d.get("error") == "the model changed" and not R["meta_adetailer"] and R["max_pixel_change"] == 0), (R["detailer"], R["meta_adetailer"], R["max_pixel_change"]))
        check("sam3_never_beside_a_render_in_detect", not any(s["beside"] for s in seg_log), seg_log)
        R["resident"] = E.routing_status()["resident"]
        if coexist == "1":   # both engines resident: a mask request while MLX renders
            check("both_resident", len(R["resident"]) == 2, R["resident"]); b = io.BytesIO(); Image.new("RGB", (256, 256), "gray").save(b, "PNG"); url = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
            box = {}; th = threading.Thread(target=lambda: box.update(r=gen(False, 9, 8 if DRY else 40))); seg_log.clear(); th.start(); t0 = time.time()
            while not rendering[0] and time.time() - t0 < 60: time.sleep(.01)
            time.sleep(.3); live = rendering[0]
            try: seg.segment_image(url, "face"); ans = "ran"
            except seg.SegmenterBusyError as e: ans = f"busy: {e}"
            still = rendering[0]; th.join(900); R["segment_during_render"] = dict(answer=ans, rendering=(live, still), log=list(seg_log), served=box["r"]["served"])
            ok = live and box["r"]["served"][0][0] == "mlx"
            check("segmenter_busy_during_mlx_render", ok and ans.startswith("busy") and not seg_log, R["segment_during_render"])
            seg.segment_image(url, "face"); check("segmenter_works_when_idle", len(seg_log) == 1)
            # Two Images-page runs in one event loop, as the server has them: the second is sent while the first one's Detailer looks for faces.
            seg_log.clear(); served.clear(); finding.clear(); linger[0] = 1

            async def two():
                req = lambda seed, d: routes._generate_diffusion_image_core(DiffusionGenerateRequest(prompt="portrait of a person", seed=seed, steps=2, width=256, height=256, guidance=0.0, detailer=d), coalesce=True)  # noqa: E731
                a = asyncio.create_task(req(21, DiffusionDetailerSpec(guide_size=256, max_size=256)))
                while not finding.is_set() and not a.done(): await asyncio.sleep(.02)
                return await asyncio.gather(a, req(22, None))
            two_r = asyncio.run(two()); linger[0] = 0; f = seg_log[0]; R["second_render_during_detect"] = dict(find=f, order=[s[:3] for s in served], first=(two_r[0].images[0].detailer or {}).get("error"))
            check("second_render_waits_for_sam3" if HEAD else "base_second_render_ran_beside_sam3", (not f["finished_beside"] and not f["beside"] and len(served) == 3) if HEAD else len(f["finished_beside"]) == 1 and f["finished_beside"][0][0] == "mlx", R["second_render_during_detect"])
        for name, k in (("other_gguf", dict(gg="z-image-turbo-Q8_0.gguf")), ("picked_precision", dict(text_encoder_quant="none"))):
            load(); swapped = []

            def other(k=k):
                try: load(**k); swapped.append("loaded")
                except Exception as e: swapped.append(f"{type(e).__name__}: {e}"[:200])  # noqa: BLE001
            found = det.detect

            def then_swap(*a, **kw):   # the whole swap happens between the detection and the crop
                out = found(*a, **kw); det.detect = found; th = threading.Thread(target=other); th.start(); th.join(400); return out
            det.detect = then_swap; s = gen(seed=11); d = s["detailer"] or {}
            check(f"swap_refused_{name}", swapped == ["loaded"] and bool(d.get("error")) and "ADetailer model" not in s["meta"], (d.get("error"), swapped, s["served"], type(router.get_active_diffusion_engine()).__name__))
        load(); during = []; ths = []

        def load_during():   # a load sent while SAM 3 is on the GPU must wait for it
            def go():
                load(gg="z-image-turbo-Q8_0.gguf"); during.append("loaded")
            ths.append(threading.Thread(target=go)); ths[0].start(); ths[0].join(12); during.append("sam3 done")
        hook[0] = load_during; s = gen(seed=12); ths[0].join(400); d = s["detailer"] or {}
        check("a_load_waits_for_sam3", during == ["sam3 done", "loaded"] and bool(d.get("error")), (during, d.get("error")))
        z = gen(seed=13); check("renders_after_the_swap", z["served"][0][0] == "mlx" and bool((z["detailer"] or {}).get("detections")) == HEAD, (z["served"], z["detailer"]))
    except Exception as e:  # noqa: BLE001
        R["error"] = f"{type(e).__name__}: {e}"[:900]; print(traceback.format_exc()[-3500:], flush=True)
    print("CELL", json.dumps(R, default=str), flush=True); (OUT / f"det_{arm}_{coexist}.json").write_text(json.dumps(R, indent=1, default=str)); sys.stdout.flush(); os._exit(1 if R.get("error") or not all(R["checks"].values()) else 0)


build() if MODE == "build" else run(sys.argv[4], sys.argv[5])
