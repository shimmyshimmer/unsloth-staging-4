"""srv.py: scripted OpenAI style server. The last user text holds words that pick the reply; TOOLS follow in order."""
import http.server, json, threading, time, re
class S:
    def __init__(s, ctx=32768, key=None, model="m", loading=0, delay=0.0, limit=None, think=False):
        s.ctx, s.key, s.model, s.until, s.delay, s.log, s.gets, s.limit = ctx, key, model, time.time() + loading, delay, [], [], limit; me = s
        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(q, *a): pass
            def js(q, o, c=200):
                b = json.dumps(o).encode(); q.send_response(c); q.send_header("Content-Type", "application/json"); q.send_header("Content-Length", str(len(b))); q._headers_buffer.append(b"\r\n" + b); q.flush_headers()  # one write: a real server does not wait for a delayed ACK
            def bad(q):
                if me.key and q.headers.get("Authorization") != "Bearer " + me.key: q.js({"error": {"code": 401, "message": "Invalid API Key", "type": "authentication_error"}}, 401); return True
                if time.time() < me.until: q.js({"error": {"code": 503, "message": "Loading model", "type": "unavailable_error"}}, 503); return True
            def do_GET(q):
                me.gets.append((q.path, dict(q.headers)))
                if q.bad(): return
                if q.path == "/props": return q.js({"default_generation_settings": {"n_ctx": me.ctx}, "total_slots": 1, **({"chat_template": "{% if enable_thinking %}"} if think else {})})
                if q.path in ("/v1/models", "/models"): return q.js({"object": "list", "data": [{"id": me.model, "object": "model", "owned_by": "llamacpp", "meta": {"n_ctx": me.ctx, "n_ctx_train": 262144}}]})
                q.js({"error": {"code": 404, "message": "File Not Found", "type": "not_found_error"}}, 404)
            def do_POST(q):
                q.path not in ("/v1/chat/completions", "/chat/completions") and me.gets.append(("POST " + q.path, {})); b = json.loads(q.rfile.read(int(q.headers["Content-Length"]))); me.log.append(b)
                if q.bad(): return
                n = len(json.dumps(b)) // 4
                if me.limit and n > me.limit: return q.js({"error": {"code": 400, "message": f"request ({n} tokens) exceeds the available context size ({me.limit} tokens), try increasing it", "type": "exceed_context_size_error", "n_prompt_tokens": n, "n_ctx": me.limit}}, 400)
                q.send_response(200); q.send_header("Content-Type", "text/event-stream"); q.send_header("Connection", "close"); q.end_headers(); q.close_connection = True
                def ev(d, f=None, u=None): q.wfile.write(b"data: " + json.dumps({"choices": [{"index": 0, "delta": d, "finish_reason": f}], **({"usage": u} if u else {})}).encode() + b"\n\n"); q.wfile.flush()
                try:
                    f = me.reply(b, ev) or "stop"; ev({}, f, {"prompt_tokens": n, "completion_tokens": 9, "total_tokens": n + 9}); q.wfile.write(b"data: [DONE]\n\n")
                except (BrokenPipeError, ConnectionResetError): pass
        v = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); v.daemon_threads = True; s.port = v.server_port; s.v = v; threading.Thread(target=v.serve_forever, daemon=True).start()
    def say(s, ev, t, d=None):
        for w in re.findall(r"\s*\S+\s*?|\s+", t): ev({"content": w}); time.sleep(s.delay if d is None else d)
    def call(s, ev, *c):
        for i, (n, a) in enumerate(c): ev({"tool_calls": [{"index": i, "id": f"c{len(s.log)}_{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}]})
        return "tool_calls"
    def reply(s, b, ev):
        ms = b["messages"]; us = [i for i, m in enumerate(ms) if m["role"] == "user"]; txt = lambda m: m["content"] if isinstance(m["content"], str) else " ".join(p.get("text", "") for p in m["content"])
        if not b.get("tools"): return s.say(ev, "Summary: the user works on calc.py. " * 5)
        i = us[-1]; q = txt(ms[i]); done = sum(m["role"] == "tool" for m in ms[i:]); time.sleep(s.delay)
        def seq(*steps):
            if done < len(steps): return s.call(ev, *steps[done])
            s.say(ev, "All done. The function adds now and the test passes.")
        if "FIX" in q: return seq([("read_file", {"path": "calc.py"})], [("edit_file", {"path": "calc.py", "old_string": "a - b", "new_string": "a + b"})], [("shell", {"command": "python3 -c 'from calc import add; assert add(1,2)==3; print(\"1 passed\")'"})])
        if "BIGOUT" in q: return seq([("shell", {"command": "seq 1 200000"})])
        if "SLEEP" in q: return seq([("shell", {"command": "sleep 25; echo woke"})])
        if "TODO" in q: return seq([("update_status", {"items": [{"step": "Read it", "active_form": "Reading it", "status": "in_progress"}, {"step": "Write it", "active_form": "Writing it", "status": "pending"}]})])
        if "THINK" in q:
            for k in range(60): ev({"reasoning_content": f"I consider step {k} of it. "}); time.sleep(0.05)
        if "LONG" in q: return s.say(ev, "".join(f"Line {k}: the quick brown fox jumps over the lazy dog again.\n" for k in range(int((re.search(r"LONG(\d+)", q) or [0, 400])[1]))), 0.002)
        if "SLOW" in q: return s.say(ev, "word " * 200, 0.1)
        if "WAIT" in q: time.sleep(20)
        if "UNI" in q: return s.say(ev, "日本語のテキスト、emoji 👩‍💻 🇩🇪, עברית שלום עולם, العربية مرحبا, combining é ñ, and\n\n| a | 値 |\n|---|---|\n| שלום | 1 |\n")
        s.say(ev, "Hello, this is a short answer.")
