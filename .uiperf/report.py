import json, sys, glob, os, collections
def bounces(rows):
    """a move of the last user row that the next move, at most 120 ms later, takes back the other way (3 px or more each, and at least half of it)"""
    mv = []; prev = None
    for r in rows:
        if r[6] is not None and prev is not None and prev[6] is not None and abs(r[6] - prev[6]) >= 3: mv.append((r[0], r[6] - prev[6]))
        prev = r
    b = [(mv[i][0], min(abs(mv[i][1]), abs(mv[i-1][1]))) for i in range(1, len(mv)) if mv[i][1] * mv[i-1][1] < 0 and mv[i][0] - mv[i-1][0] <= 120 and min(abs(mv[i][1]), abs(mv[i-1][1])) >= .5 * max(abs(mv[i][1]), abs(mv[i-1][1]))]
    cl = []
    for t, a in b:
        if cl and t - cl[-1][1] <= 150: cl[-1][1] = t; cl[-1][2] += 1; cl[-1][3] = max(cl[-1][3], a)
        else: cl.append([t, t, 1, a])
    return b, cl
print(f"{'run':34} {'sec':>5} {'fps':>4} | {'bounces':>7} {'clusters>=3':>11} {'max px':>6} {'longest ms':>10} {'total ms':>8} | {'spacer/var':>10} | {'lost':>4} {'park':>4} {'other':>5} | {'s below>24 while following':>10}")
for f in sorted(sum((glob.glob(a) for a in sys.argv[1:]), [])):
    j = json.load(open(f)); n = os.path.basename(f)[:-5]; r = j.get("rows") or []
    if j.get("error") or len(r) < 10: print(f"{n:34} !! {j.get('error')} {j.get('errors')} {j.get('body','')[:200]!r}"); continue
    b, cl = bounces(r); big = [c for c in cl if c[2] >= 3]; ev = j["ev"]; why = collections.Counter(e["why"] for e in ev if not e["was"]); sec = (r[-1][0] - r[0][0]) / 1000
    ratio = sorted(x[4] / x[5] for x in r if x[5] > 2); ratio = f"{ratio[len(ratio)//2]:.2f}" if ratio else "-"
    below = sum(r[i+1][0] - r[i][0] for i in range(len(r) - 1) if r[i][7] and r[i][2] - r[i][1] - r[i][3] > 24) / 1000
    print(f"{n:34} {sec:5.0f} {len(r)/sec:4.0f} | {len(b):7} {len(big):11} {max([c[3] for c in cl], default=0):6.0f} {max([c[1]-c[0] for c in big], default=0):10.0f} {sum(c[1]-c[0] for c in big):8.0f} | {ratio:>10} | {why['scroll']:4} {why['park']:4} {sum(why.values())-why['scroll']-why['park']:5} | {below:10.1f}  {'errors '+str(j['errors'][:2]) if j['errors'] else ''}")
if os.environ.get("EV"):
    for f in sorted(sum((glob.glob(a) for a in sys.argv[1:]), [])):
        for e in json.load(open(f)).get("ev", []):
            if not e["was"] and e["why"] != "park": print(os.path.basename(f)[:-5], json.dumps(e))
if os.environ.get("SIB"):
    for f in sorted(sum((glob.glob(a) for a in sys.argv[1:]), [])):
        s = json.load(open(f)).get("siblings"); print(os.path.basename(f)[:-5]); [print("   ", k, json.dumps(v)) for k, v in (s or {}).items()]

for f in sorted(sum((glob.glob(a) for a in sys.argv[1:]), [])):
    if "_wheel_" in f or "_drag_" in f:
        j = json.load(open(f)); r = j["rows"]; print(os.path.basename(f)[:-5], "reader left the bottom:", [e["why"] for e in j["ev"] if not e["was"]], "| last 3 s following", sum(x[7] for x in r if x[0] > r[-1][0] - 3000), "frames, final distance", r[-1][2] - r[-1][1] - r[-1][3])
