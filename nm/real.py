"""real.py: a day with a real llama-server, as a person does it: first start, /model, question while the model loads, edit + test, stop, go on, quit, -c, compaction, thinking off and on, mimir run."""
import os, subprocess, sys, time
def day(B, LS, M, OUT, ctx=16384, extra=()):
    from tt import T, home, re
    os.makedirs(OUT, exist_ok=True); n, rows = [0], []; B, LS, M = map(os.path.abspath, (B, LS, M))
    log = open(OUT + "/screens.txt", "w")
    def shot(t, name):
        n[0] += 1; txt = f"\n##### {n[0]:02} {name}\n" + "\n".join(l for l in t.text().split("\n") if l); print(txt, flush=True); log.write(txt); log.flush()
        try: t.png(f"{OUT}/{n[0]:02}_{re.sub('[^a-z0-9]+', '_', name.lower())}.png")
        except Exception as e: print("no picture", e)
    def server(): return subprocess.Popen([LS, "-m", M, "--host", "127.0.0.1", "--port", "18080", "-c", str(ctx), "-np", "1", "--jinja", *extra], stdout=open(OUT + "/server.log", "a"), stderr=subprocess.STDOUT)
    def turn(t, text, name, sec=900, mid=(4, 25)):
        a = time.time()
        if text: t.key(text, gap=.3)
        t.key("enter"); t.pump(1.5); left = list(mid)
        while time.time() - a < sec and t.has("Esc: interrupt"):
            t.pump(.2)
            if left and time.time() - a > left[0]: shot(t, f"{name}, {left.pop(0)} s in")
        t.pump(.8); ok = not t.has("Esc: interrupt"); rows.append(dict(step=name, s=round(time.time() - a, 1), ended=ok)); shot(t, f"{name}: {rows[-1]['s']} s"); return ok
    def quit(t): t.key("/quit", "enter"); t.pump(4); print("quit rc", t.rc, repr(t.raw[-160:]))
    r, d, ag, env = home(); sv = server(); a = time.time(); t = T([B], d, env, rows=36, cols=110); t.wait("Ask anything", 60)
    t.key("What does calc.py do?", gap=.3); t.key("enter"); t.pump(1.5); shot(t, "asked without a model")
    if not t.has("Models"): t.key("/model", "enter"); t.pump(1)
    t.key("custom"); t.pump(.5); t.key("enter"); t.pump(.5); t.key("Local", "tab", "http://127.0.0.1:18080", "enter"); t.pump(3); shot(t, "address typed while the model loads")
    while not t.has("Choose a model") and time.time() - a < 900: t.key("enter"); t.pump(3)
    shot(t, "models listed"); t.key("enter"); t.pump(3); shot(t, "model chosen")
    turn(t, "" if t.has("> What does") else "What does calc.py do?", "first answer")
    turn(t, "test_calc.py fails. Fix calc.py so that add works, then check it with: python3 -c \"import calc; print(calc.add(1,2))\"", "fix"); print(open(d + "/calc.py").read())
    t.key("Write a story of 800 words about a llama.", gap=.3); t.key("enter"); t.pump(12); shot(t, "story, 12 s in"); t.key("esc"); t.pump(3); shot(t, "stopped"); turn(t, "Go on, but only two more sentences.", "went on")
    t.key("/effort off", gap=.3); t.key("enter"); t.pump(4); shot(t, "effort off"); turn(t, "How many files are here?", "asked with thinking off"); t.key("/effort high", gap=.3); t.key("enter"); t.pump(4); turn(t, "And how many lines have they in total?", "asked with thinking on"); quit(t)
    t = T([B, "-c"], d, env, rows=36, cols=110); t.wait("Ask anything", 60); t.pump(2); shot(t, "next day -c")
    for i in range(4): turn(t, f"Write a tutorial of about 1500 words on topic {i + 1} of: hash maps, sorting, parsers, sockets.", f"long text {i + 1}", mid=(8, 60))
    turn(t, "Which file did we repair at the start, and what was wrong in it?", "after compaction"); quit(t)
    a = time.time(); q = subprocess.run([B, "run", "--no-approve", "What does calc.py do? One sentence."], cwd=d, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL); rows.append(dict(step="mimir run", s=round(time.time() - a, 1), ended=q.returncode == 0)); print("run rc", q.returncode, q.stdout[-600:], "| stderr:", q.stderr[-400:])
    sv.kill(); sv.wait(); sv = server(); time.sleep(.5); t = T([B], d, env, rows=36, cols=110); t.wait("Ask anything", 60); turn(t, "Say hello in one word.", "asked while the model loads", mid=(3, 12)); quit(t); sv.kill(); log.close(); return rows
if __name__ == "__main__": day(*sys.argv[1:5], int(sys.argv[5]), sys.argv[6:])
