"""run.py ARM FROM TO PORT OUT: the first request after a compaction with three texts of the list; does the next call repeat an earlier one?"""
import json, os, re, sys, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); arm, a, z, port, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]; S = json.load(open(H + "/keep.json")); rows = []
HEAD = {"today": ("DONE SO FAR", "Calls already made, oldest first, with lines quoted from results that are no longer shown. A file can be read again and a command run again."),
        "older": ("CALLS MADE SO FAR", "Oldest first, with lines quoted from results that are no longer shown. Read the file or run the command again for the rest."),
        "new": ("DONE SO FAR", "Calls already made, oldest first. Of a result that is no longer shown, only the lines quoted here are left. A file can be read again and a command run again.")}
def whole(label):  # lines of one result in these tasks
    if label.startswith("shell"): return 91
    return sum(73 if "inbox/" in p else 46 for p in label.split(": ", 1)[1].split(", "))
def text(o, arm):
    ev = o["ev"]; window = int(re.search(r"_(8192|16384)_", o["name"])[1]); parts = re.split(r"\n(?=- )", ev[ev.index("\n- ") + 1:].rstrip("\n")); last = o["args"]
    kept = ["- read_file: " + p + " (result shown below)" for p in last.get("paths") or []] or ["- shell: " + " ".join(str(last.get("command")).split())[:150] + " (result shown below)"]
    room = window // 4 - sum(len(p) + 1 for p in parts + kept); shown = []
    for p in reversed(parts):  # newest first
        n = whole(p.split("\n")[0][2:]) - p.count("\n  > "); line = f"\n  [{n} more lines, no longer shown]"
        if arm != "today" and n >= 5 and len(line) <= room: room -= len(line); p += line
        shown.insert(0, p)
    h, note = HEAD[arm]; return f"\n## {h}\n{note}\n" + "\n".join(shown + kept) + "\n", sum("more lines, no longer" in p for p in shown), len(shown)
def body(o, arm):
    b = json.loads(json.dumps(o["body"])); u = b["messages"][1]["content"]; ev = o["ev"]; assert ev in u
    new, n, m = text(o, arm); bare = u.replace(ev, "\n", 1); i = bare.index("\n## CURRENT TASK\n"); k = bare.find("\n\n", i + 18); k = len(bare) if k < 0 else k
    b["messages"][1]["content"] = bare[:k].rstrip("\n") + "\n" + new + bare[k:]; b.update(stream=False, max_tokens=700, cache_prompt=True); b.pop("stream_options", None); return b, n, m
if __name__ == "__main__":
    for o in S:
        b, n, m = body(o, arm)
        for s in range(a, z):
            b["seed"] = s; r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1200))
            msg = r["choices"][0]["message"]; calls = [(c["function"]["name"], c["function"]["arguments"]) for c in msg.get("tool_calls") or []]; now = json.dumps(o["args"])
            def old(n, a):
                try: a = json.loads(a)
                except ValueError: return False
                what = [w for w in (a.get("paths") or [" ".join(str(a.get("command") or "").split())]) if w]
                return bool(what) and all(any(w in d.split(", ") or w == d.split(" (lines")[0] or (len(w) > 40 and d[:100] == w[:100]) for d in o["done"]) or w in now for w in what)
            rows.append(dict(state=o["name"], arm=arm, seed=s, repeat=any(old(*c) for c in calls), calls=calls, text=(msg.get("content") or "")[:300], fin=r["choices"][0]["finish_reason"], counted=n, listed=m)); json.dump(rows, open(out, "w"))
        print(o["name"], sum(x["repeat"] for x in rows if x["state"] == o["name"]), "of", z - a, flush=True)
