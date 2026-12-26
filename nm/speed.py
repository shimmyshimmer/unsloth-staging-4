"""speed.py OLD NEW [ROUNDS]: what a person feels, alternating between programs. start = program start to the input box; first = Enter to the first word; key = a key press to its echo while a long answer streams; answer = 400 lines sent as fast as they go; mem = memory after 12 long answers."""
import sys, statistics as st, subprocess; from tt import *; from srv import S
bins = {"old": sys.argv[1], "old2": sys.argv[1], "new": sys.argv[2], **({"pushed": sys.argv[4]} if len(sys.argv) > 4 else {})}; n = int(sys.argv[3]) if len(sys.argv) > 3 else 15
def rss(pid): return int(re.search(r"VmRSS:\s+(\d+)", open(f"/proc/{pid}/status").read())[1]) / 1024
def tick(t, p, sec=60):  # finer than wait()
    end = time.time() + sec; a = time.time()
    while time.time() < end:
        if t.has(p): return time.time() - a
        t.pump(0.001)
    raise SystemExit(f"timeout {p}\n{t.text()}")
R = {b: {k: [] for k in ("start", "first", "first2", "key", "answer", "run", "mem")} for b in bins}
for i in range(n):
    for b in (list(bins) if i % 2 else list(bins)[::-1]):
        s = S(ctx=32768); p, sx = local(s.port); r, d, ag, env = home(p, sx); a = time.time(); t = T([bins[b], "--no-approve"], d, env, rows=40, cols=120); tick(t, "Ask anything"); R[b]["start"].append(time.time() - a); t.pump(.5)
        for w in ("first", "first2"): t.key("Hello", gap=.05); os.write(t.fd, b"\r"); R[b][w].append(tick(t, "short answer" if w == "first" else r"(?s)short answer.*short answer")); t.pump(.4)
        t.key("SLOW", gap=.05); os.write(t.fd, b"\r"); tick(t, "word word word")
        for c in "abcdefgh": os.write(t.fd, c.encode()); R[b]["key"].append(tick(t, "> " + "abcdefgh"[:"abcdefgh".index(c) + 1])); t.pump(.11)
        t.key("esc"); t.pump(.6); t.key("c-u"); t.pump(.2); t.key("LONG400 x", gap=.05); os.write(t.fd, b"\r"); R[b]["answer"].append(tick(t, "Line 399")); t.close()
        a = time.time(); q = subprocess.run([bins[b], "run", "--no-approve", "FIX it"], cwd=d, env=env, stdin=subprocess.DEVNULL, capture_output=True); assert q.returncode == 0, q.stderr; R[b]["run"].append(time.time() - a)
        if i < 3:
            s = S(ctx=32768); p, sx = local(s.port); r, d, ag, env = home(p, sx); t = T([bins[b], "--no-approve"], d, env, rows=40, cols=120); tick(t, "Ask anything")
            for k in range(12): t.key(f"LONG{400 + k} x", gap=.05); os.write(t.fd, b"\r"); tick(t, f"Line {399 + k}"); t.wait("Enter: send", 20); t.pump(.3)
            R[b]["mem"].append(rss(t.pid)); t.close()
print("median (spread of the middle half); old2 is the old program a second time")
for k in R["old"]: print(f"{k:7}", *(f"{b} {st.median(v[k]) * (1 if k == 'mem' else 1000):8.1f} ({(lambda q: q[2] - q[0])(st.quantiles(v[k], n=4)) * (1 if k == 'mem' else 1000):5.1f})" for b, v in R.items()), "MB" if k == "mem" else "ms", len(R["old"][k]))
