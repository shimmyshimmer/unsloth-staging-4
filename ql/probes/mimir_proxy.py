"""Sits between the agent and llama-server: records each request, passes it on unchanged (or with Studio's thinking switch)."""
import http.client, http.server, json, threading, time


class Proxy:
    def __init__(s, port, studio=True):
        s.up, s.studio, s.log, s.keep = port, studio, [], None
        H = type("H", (http.server.BaseHTTPRequestHandler,), dict(protocol_version="HTTP/1.0", m=s, log_message=lambda *a: None, do_GET=lambda h: h.m.go(h, "GET"), do_POST=lambda h: h.m.go(h, "POST")))
        s.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); s.port = s.srv.server_port; threading.Thread(target=s.srv.serve_forever, daemon=True).start()

    def go(s, h, verb):
        body = h.rfile.read(int(h.headers.get("Content-Length") or 0)); q = {}
        rec = None
        if verb == "POST" and body:
            q = json.loads(body); sysm = str(q["messages"][0].get("content"))
            if s.studio and "enable_thinking" in q: q["chat_template_kwargs"] = {"enable_thinking": q.pop("enable_thinking")}
            body = json.dumps(q).encode()
            rec = dict(kind="main" if q.get("tools") else "roll" if "CONVERSATION SUMMARY" in sysm else "tool_sum", t=time.time(), max_tokens=q.get("max_tokens"), temp=q.get("temperature"), on=(q.get("chat_template_kwargs") or {}).get("enable_thinking"), n_msgs=len(q["messages"]), chars=len(body), text="", think=0, calls=[], fin=None); s.log.append(rec)
            if s.keep: open(f"{s.keep}/{len(s.log):04d}.json", "wb").write(body)
        c = http.client.HTTPConnection("127.0.0.1", s.up, timeout=1800)
        try:
            c.request(verb, h.path, body or None, {"Content-Type": "application/json"}); r = c.getresponse()
            h.send_response(r.status); h.send_header("Content-Type", r.getheader("Content-Type") or "application/json"); h.end_headers()
            if rec is not None: rec["http"] = r.status
            if r.status != 200:
                e = r.read(); h.wfile.write(e)
                if rec is not None: rec["error"] = e.decode("utf-8", "replace")[:300]
                return
            for line in r:
                h.wfile.write(line); h.wfile.flush()
                if rec is None or not line.startswith(b"data: {"): continue
                d = json.loads(line[6:]); t = d.get("timings")
                if t: rec.update(cache=t.get("cache_n"), read=t.get("prompt_n"), wrote=t.get("predicted_n"), read_ms=round(t.get("prompt_ms") or 0), write_ms=round(t.get("predicted_ms") or 0))
                for ch in d.get("choices") or []:
                    x = ch.get("delta") or {}; rec["text"] += x.get("content") or ""; rec["think"] += len(x.get("reasoning_content") or ""); rec["fin"] = ch.get("finish_reason") or rec["fin"]
                    for k in x.get("tool_calls") or []:
                        f = k.get("function") or {}
                        if f.get("name"): rec["calls"].append([f["name"], ""])
                        if rec["calls"]: rec["calls"][-1][1] += f.get("arguments") or ""
        except (BrokenPipeError, ConnectionError, TimeoutError) as e:
            if rec is not None: rec["broken"] = repr(e)[:120]
        finally:
            c.close()
            if rec is not None: rec["s"] = round(time.time() - rec["t"], 2)
