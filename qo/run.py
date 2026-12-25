"""run.py ARM N PORT OUT: the first request after a compaction, asked N times; does the model repeat a call it has already made?"""
import json, os, re, sys, urllib.request
arm, N, port, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]; S = json.load(open(os.path.dirname(os.path.abspath(__file__)) + "/keep.json")); rows = []
NOTE = "\n## DONE SO FAR\nCalls already made for this task whose results are no longer shown, oldest first, with lines quoted from them. A file can be read again and a command run again.\n"
for o in S:
    b = o["body"]; u = b["messages"][1]["content"]; ev = o["ev"]; lines = ev[ev.index("\n- ") + 1:]
    assert ev in u; bare = u.replace(ev, "\n" if arm != "A" else ev, 1); new = NOTE + lines
    if arm == "A": t = u
    elif arm == "D": t = u.replace(ev, new, 1)
    else:
        i = bare.index("\n## CURRENT TASK\n"); k = bare.find("\n\n", i + 18); k = len(bare) if k < 0 else k
        t = bare[:k].rstrip("\n") + "\n" + (ev if arm == "B" else new) + bare[k:]
    b["messages"][1]["content"] = t; b.update(stream=False, max_tokens=700, cache_prompt=True); b.pop("stream_options", None)
    for s in range(N):
        b["seed"] = s
        r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1200))
        m = r["choices"][0]["message"]; calls = [(c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls") or []]; now = json.dumps(o["args"])
        def old(n, a):
            try: a = json.loads(a)
            except ValueError: return False
            what = a.get("paths") or [" ".join(str(a.get("command") or "").split())]; what = [w for w in what if w]
            return bool(what) and all(any(w == d.split(" (lines")[0] or (len(w) > 40 and d[:100] == w[:100]) for d in o["done"]) or w in now for w in what)
        rows.append(dict(state=o["name"], arm=arm, seed=s, repeat=any(old(*c) for c in calls), calls=calls, text=(m.get("content") or "")[:300], fin=r["choices"][0]["finish_reason"]))
    print(o["name"], sum(x["repeat"] for x in rows if x["state"] == o["name"]), "of", N, rows[-1]["calls"][:1], flush=True); json.dump(rows, open(out, "w"))
print("TOTAL", arm, sum(x["repeat"] for x in rows), "of", len(rows))
