"""Runs studio/backend/run.py and answers what is loaded: writes DUMP.json when DUMP.ask appears; notes who first imported each big package."""
import importlib.abc, json, os, runpy, sys, threading, time, traceback
D = os.environ["RAM_DUMP"]; BIG = {"torch", "transformers", "diffusers", "datasets", "pandas", "pyarrow", "numpy", "scipy", "sklearn", "PIL", "cv2", "peft", "trl", "unsloth", "torchao", "torchvision", "torchaudio", "bitsandbytes", "xformers", "sentence_transformers", "av", "soundfile", "librosa", "onnxruntime", "pymupdf", "lxml", "openai", "anthropic", "mcp", "matplotlib", "sympy", "tokenizers", "sqlalchemy", "duckdb", "polars"}; WHO = {}
class F(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name in BIG and name not in WHO and not any(f.name == 'find_spec' and 'importlib' in f.filename and 'util' in f.filename for f in traceback.extract_stack()): WHO[name] = [f"{os.path.relpath(f.filename, os.getcwd()) if 0 else '/'.join(f.filename.replace(os.sep, '/').split('/')[-3:])}:{f.lineno} {f.name}" for f in traceback.extract_stack() if "importlib" not in f.filename and "ram_wrap" not in f.filename and "/torch/" not in f.filename.replace(os.sep, "/")][-14:]
        return None
sys.meta_path.insert(0, F())
def loop():
    while True:
        time.sleep(0.3)
        if os.path.exists(D + ".ask"):
            try: os.remove(D + ".ask")
            except OSError: continue
            top = {}
            for m in list(sys.modules): top[m.split(".")[0]] = top.get(m.split(".")[0], 0) + 1
            open(D + ".tmp", "w").write(json.dumps({"modules": len(sys.modules), "big": sorted(BIG & set(sys.modules)), "top": sorted(top.items(), key=lambda q: -q[1])[:40], "who": WHO})); os.replace(D + ".tmp", D + ".json")
threading.Thread(target=loop, daemon=True).start()
sys.argv = sys.argv[1:]; sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0]))); runpy.run_path(sys.argv[0], run_name="__main__")
