"""Records every model request: messages once by hash, the reply, usage, server timings."""
import hashlib, json, threading, time
class Rec:
    def __init__(s): s.t0 = time.time(); s.blobs = {}; s.reqs = []; s.lock = threading.Lock()
    def _put(s, x):
        t = json.dumps(x, ensure_ascii=False, sort_keys=True); h = hashlib.sha1(t.encode("utf-8", "replace")).hexdigest()[:12]; s.blobs.setdefault(h, json.loads(t)); return h
    def begin(s, body):
        with s.lock:
            r = dict(n=len(s.reqs), t=round(time.time() - s.t0, 2), params={k: v for k, v in body.items() if k not in ("messages", "tools")}, msgs=[s._put(m) for m in body.get("messages") or []], tools=s._put(body.get("tools") or []), first=None, end=None, think="", text="", calls={}, finish=None, usage=None, timings=None, error=None)
            s.reqs.append(r); return r
    def feed(s, r, line):
        if not line.startswith("data: {"):
            if '"error"' in line: r["error"] = line[:1000]
            return
        try: e = json.loads(line[6:])
        except ValueError: return
        r["end"] = round(time.time() - s.t0, 2)
        if e.get("usage"): r["usage"] = {q: e["usage"].get(q) for q in ("prompt_tokens", "completion_tokens")}
        if e.get("timings"): r["timings"] = e["timings"]
        if e.get("error"): r["error"] = json.dumps(e["error"])[:1000]
        for c in e.get("choices") or []:
            d = c.get("delta") or {}
            if r["first"] is None and (d.get("reasoning_content") or d.get("content") or d.get("tool_calls")): r["first"] = r["end"]
            r["think"] += d.get("reasoning_content") or ""; r["text"] += d.get("content") or ""; r["finish"] = c.get("finish_reason") or r["finish"]
            for t in d.get("tool_calls") or []:
                f = t.get("function") or {}; q = r["calls"].setdefault(str(t.get("index", 0)), ["", ""]); q[0] += f.get("name") or ""; q[1] += f.get("arguments") or ""
    def whole(s, r, body):
        """A reply that was not streamed."""
        r["end"] = r["first"] = round(time.time() - s.t0, 2)
        try: e = json.loads(body)
        except ValueError: r["error"] = body[:1000]; return
        if e.get("usage"): r["usage"] = {q: e["usage"].get(q) for q in ("prompt_tokens", "completion_tokens")}
        r["timings"] = e.get("timings")
        if e.get("error"): r["error"] = json.dumps(e["error"])[:1000]
        for c in e.get("choices") or []:
            m = c.get("message") or {}; r["think"] = m.get("reasoning_content") or ""; r["text"] = m.get("content") or ""; r["finish"] = c.get("finish_reason")
            r["calls"] = {str(i): [t["function"]["name"], t["function"]["arguments"]] for i, t in enumerate(m.get("tool_calls") or [])}
    def save(s, path, **more):
        with s.lock: json.dump(dict(more, reqs=s.reqs, blobs=s.blobs), open(path, "w"), ensure_ascii=False)
    def totals(s):
        g = lambda r, a, b: ((r.get(a) or {}).get(b) or 0)
        return dict(requests=len(s.reqs), out_tokens=sum(g(r, "timings", "predicted_n") or g(r, "usage", "completion_tokens") for r in s.reqs), new_prompt_tokens=sum(g(r, "timings", "prompt_n") for r in s.reqs), cached_tokens=sum(g(r, "timings", "cache_n") for r in s.reqs), gen_s=round(sum(g(r, "timings", "predicted_ms") for r in s.reqs) / 1000, 1),
                    read_s=round(sum(g(r, "timings", "prompt_ms") for r in s.reqs) / 1000, 1), largest_prompt=max([g(r, "usage", "prompt_tokens") for r in s.reqs] or [0]), finishes={str(k): sum(1 for r in s.reqs if r["finish"] == k) for k in {r["finish"] for r in s.reqs}}, errors=sum(1 for r in s.reqs if r["error"]))
