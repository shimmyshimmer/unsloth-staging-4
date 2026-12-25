"""Small coding and look-up tasks. Each: files(dir), prompt, check(dir, answer) -> (ok, note)."""
import json, os, random, re, subprocess, sys, textwrap
def w(d, name, text, newline="\n"):
    p = os.path.join(d, name); os.makedirs(os.path.dirname(p) or d, exist_ok=True)
    with open(p, "w", newline="") as f: f.write(text.replace("\n", newline))
def ex(d, name, text): open(d.rstrip("/") + name, "w").write(text)  # beside the project, not in it
def rx(d, name): return open(d.rstrip("/") + name).read()
def rd(d, name):
    try: return open(os.path.join(d, name), newline="").read()
    except OSError: return ""
def py(d, code, t=60):
    try: r = subprocess.run([sys.executable, "-B", "-c", code], cwd=d, capture_output=True, text=True, timeout=t)
    except subprocess.TimeoutExpired: return 9, "timeout"
    return r.returncode, (r.stdout + r.stderr)[-400:]
D = textwrap.dedent
def has(answer, *words): m = [x for x in words if x.lower() not in answer.lower().replace(",", "")]; return not m, ("missing " + ", ".join(m) if m else "")
def fix_files(d, R):
    w(d, "shop/__init__.py", ""); w(d, "shop/cart.py", D('''
        """Shopping cart."""

        class Cart:
            def __init__(self):
                self.items = {}

            def add(self, name, price, count=1):
                self.items[name] = (price, count)

            def remove(self, name, count=1):
                price, have = self.items[name]
                self.items[name] = (price, have - count)

            def total(self, discount=0):
                """Sum of all items, less discount percent."""
                s = 0
                for price, count in self.items.values():
                    s += price * count
                return round(s - discount, 2)
        ''').lstrip())
    w(d, "test_cart.py", D('''
        import unittest
        from shop.cart import Cart

        class T(unittest.TestCase):
            def test_add_twice(self):
                c = Cart(); c.add("tea", 2.5); c.add("tea", 2.5, 2)
                self.assertEqual(c.total(), 7.5)
            def test_remove_all(self):
                c = Cart(); c.add("tea", 2.5, 2); c.remove("tea", 2)
                self.assertNotIn("tea", c.items)
            def test_discount(self):
                c = Cart(); c.add("pot", 40)
                self.assertEqual(c.total(discount=10), 36.0)

        if __name__ == "__main__":
            unittest.main()
        ''').lstrip())
def fix_check(d, a):
    rc, o = py(d, 'from shop.cart import Cart\nc=Cart(); c.add("a",2,3); c.add("a",2,1); assert c.total()==8; assert c.total(discount=25)==6; c.remove("a",4); assert "a" not in c.items; c.add("b",1,2); c.remove("b"); assert c.total()==1'); return rc == 0, o
def flag_files(d, R):
    w(d, "report/__init__.py", ""); w(d, "report/load.py", 'def load(path):\n    rows = []\n    for line in open(path):\n        name, hours = line.strip().split(";")\n        rows.append((name, float(hours)))\n    return rows\n')
    w(d, "report/stats.py", 'def summary(rows):\n    total = sum(h for _, h in rows)\n    top = max(rows, key=lambda r: r[1])[0]\n    return total, top\n')
    w(d, "report/cli.py", 'import sys\nfrom report.load import load\nfrom report.stats import summary\n\ndef main(argv=None):\n    argv = sys.argv[1:] if argv is None else argv\n    total, top = summary(load(argv[0]))\n    print(f"total {total:.1f} hours, most by {top}")\n\nif __name__ == "__main__":\n    main()\n')
    w(d, "hours.txt", "ann;3.5\nbob;7\ncyd;1.25\n")
def flag_check(d, a):
    try:
        r = subprocess.run([sys.executable, "-B", "-m", "report.cli", "hours.txt", "--json"], cwd=d, capture_output=True, text=True, timeout=30); j = json.loads(r.stdout); p = subprocess.run([sys.executable, "-B", "-m", "report.cli", "hours.txt"], cwd=d, capture_output=True, text=True, timeout=30).stdout.strip()
        return j.get("total") == 11.75 and j.get("top") == "bob" and j.get("average") is not None and abs(j["average"] - 11.75 / 3) < .01 and p == "total 11.8 hours, most by bob", (r.stdout + r.stderr + p)[-300:]
    except Exception as e: return False, repr(e)[:300]
def ren_files(d, R):
    names = "orders invoices parts clients routes stock returns prices".split()
    w(d, "core/__init__.py", ""); w(d, "core/util.py", "def fetch_rows(table, limit=10):\n    \"\"\"First rows of a table.\"\"\"\n    return [f\"{table}-{i}\" for i in range(limit)]\n")
    for i, n in enumerate(names): w(d, f"jobs/{n}.py", f"from core import util\nfrom core.util import fetch_rows\n\nLABEL = \"{n}\"\n\ndef run():\n    rows = {'util.' if i % 3 == 0 else ''}fetch_rows(LABEL, {i + 2})\n    return len(rows)\n")
    w(d, "jobs/__init__.py", ""); w(d, "README.md", "Use `fetch_rows(table, limit)` to read rows.\n")
def ren_check(d, a):
    left = subprocess.run(["grep", "-rlw", "fetch_rows", ".", "--include=*.py", "--include=*.md"], cwd=d, capture_output=True, text=True).stdout.split()
    rc, o = py(d, 'import importlib\nfrom core.util import read_rows\nassert len(read_rows("a", max_rows=3))==3\nfor i,n in enumerate("orders invoices parts clients routes stock returns prices".split()): assert importlib.import_module("jobs."+n).run()==i+2'); return rc == 0 and not left, o + " left: " + " ".join(left)
def log_files(d, R):
    bad = R.randrange(1200, 1800); code = f"E{R.randrange(1000, 9999)}"
    w(d, "build.py", D(f'''
        """Prints a long build log. Takes a while; run it once."""
        import random
        r = random.Random({R.randrange(9999)})
        for i in range(3000):
            if i == {bad}: print(f"[{{i:05d}}] step pack-{{i % 97}} FAILED with code " + "".join(map(chr, {[ord(c) for c in code]})))
            else: print(f"[{{i:05d}}] step pack-{{i % 97}} ok in {{r.randrange(5, 90)}} ms, {{r.randrange(100, 999)}} files")
        print("build finished with 1 failed step")
        ''').lstrip()); ex(d, ".expect", code)
def crlf_files(d, R):
    s = "".join(f"[service{i}]\nport = {8000 + i}\ntimeout = 30\nretries = 3\n\n" for i in range(12)); w(d, "app.ini", s, "\r\n")
def crlf_check(d, a):
    s = rd(d, "app.ini"); want = "".join(f"[service{i}]\nport = {8000 + i}\ntimeout = {45 if i == 7 else 30}\nretries = {5 if i == 7 else 3}\n\n" for i in range(12)); lines = s.replace("\r\n", "\n") == want; return lines and s.count("\r\n") == s.count("\n"), f"text right {lines}, CRLF {s.count(chr(13))} of {s.count(chr(10))}"
FN = ["clamp(x, lo, hi): x limited to the range lo..hi", "digits(n): list of the decimal digits of a non-negative int", "is_palin(s): True when s reads the same backwards, ignoring case and spaces", "gcd(a, b): greatest common divisor", "flatten(xs): one flat list from lists nested to any depth", "chunks(xs, n): list of lists of n items, the last may be shorter", "roman(n): Roman numeral of 1..3999", "vowels(s): number of the letters aeiou in s, any case", "median(xs): median of a non-empty list of numbers", "caesar(s, k): letters a-z and A-Z shifted by k, others unchanged", "uniq(xs): items without repeats in first-seen order", "transpose(m): transposed list of rows", "is_prime(n)", "fib(n): first n Fibonacci numbers starting 0, 1", "wrap(s, w): list of lines of at most w characters, broken at spaces", "to_base(n, b): digits of non-negative n in base b (2..16) as a lower-case string"]
def lib_files(d, R): w(d, "SPEC.md", "# funcs.py\n" + "".join(f"- `{x}`\n" for x in FN))
def lib_check(d, a):
    T = ['clamp(9,1,5)==5 and clamp(3,1,5)==3', 'digits(305)==[3,0,5] and digits(0)==[0]', 'is_palin("Never odd or even") and not is_palin("ab")', 'gcd(48,36)==12', 'list(flatten([1,[2,[3,[]]],4]))==[1,2,3,4]', '[list(x) for x in chunks([1,2,3,4,5],2)]==[[1,2],[3,4],[5]]', 'roman(1994)=="MCMXCIV"', 'vowels("AbEcu")==3', 'median([3,1,2])==2 and median([1,2,3,4])==2.5', 'caesar("xyZ!",3)=="abC!"', 'list(uniq([3,1,3,2,1]))==[3,1,2]', '[list(x) for x in transpose([[1,2],[3,4],[5,6]])]==[[1,3,5],[2,4,6]]', 'is_prime(97) and not is_prime(1) and not is_prime(91)', 'list(fib(6))==[0,1,1,2,3,5]', 'wrap("the quick brown fox",9)==["the quick","brown fox"]', 'to_base(255,16)=="ff" and to_base(0,2)=="0"']
    rc, o = py(d, "import funcs\nfrom funcs import *\nn=0\nfor t in " + repr(T) + ":\n    try: n+=bool(eval(t))\n    except Exception as e: print(t,repr(e))\nprint('N',n)"); n = int(o.rsplit("N ", 1)[1]) if "N " in o else 0; tests = "test_funcs.py" in os.listdir(d); return n == len(T) and tests, f"{n} of {len(T)}, tests {tests} {o[:150]}"
def cfg_files(d, R):
    k = R.randrange(40); ex(d, ".expect", f"site{k:02d}")
    for i in range(40): w(d, f"sites/site{i:02d}/config.toml", f"name = \"site{i:02d}\"\nregion = \"{R.choice(['north', 'south', 'east'])}\"\n[cache]\nttl = {60 * (i % 7 + 1)}\npolicy = \"{'write-back' if i == k else 'write-through'}\"\n" + "".join(f"host{j} = \"10.{i}.{j}.{R.randrange(255)}\"\n" for j in range(30)))
def hop_files(d, R):
    N = "Adler Baum Clark Dietz Evans Frost Gupta Hahn Ivers Jonas Klein Lopez Moser Novak Olsen Price".split(); R.shuffle(N); offices = [f"{c}{R.randrange(100, 999)}" for c in "KLMNPQRSTUVWXYZA"]
    boss = {n: N[(i + 5) % 16] for i, n in enumerate(N)}; proj = [f"PR-{R.randrange(1000, 9999)}" for _ in N]
    for i, n in enumerate(N): w(d, f"people/{n.lower()}.txt", f"Name: {n}\nJoined: {R.randrange(1999, 2024)}\nReports to: {boss[n]}\nOffice: {offices[i]}\nNotes: " + " ".join(R.choice("likes tea runs the archive trains juniors writes reports".split()) for _ in range(60)) + "\n")
    w(d, "projects.csv", "project,lead\n" + "".join(f"{p},{n}\n" for p, n in zip(proj, N))); i = R.randrange(16); b2 = boss[boss[N[i]]]; ex(d, ".expect", offices[N.index(b2)]); ex(d, ".proj", proj[i])
def csv_files(d, R):
    s, q = "date,store,item,units,price\n", {}
    for i in range(900):
        st, u, p, m = R.choice(["Riga", "Oslo", "Bern", "Kyiv"]), R.randrange(1, 9), R.randrange(100, 900) / 100, R.randrange(1, 13); s += f"2025-{m:02d}-{R.randrange(1, 28):02d},{st},{R.choice(['cup', 'lamp', 'rug'])},{u},{p:.2f}\n"
        if 4 <= m <= 6: q[st] = q.get(st, 0) + round(u * p * 100)
    b = max(q, key=q.get); w(d, "sales.csv", s); ex(d, ".expect", b); ex(d, ".sum", f"{q[b] / 100:.2f}")
exp = lambda d, a: has(re.sub(r"(?i)site (?=\d)", "site", a), rx(d, ".expect")); sum_ck = lambda d, a: has(a, rx(d, ".expect"), rx(d, ".sum"))
TASKS = {
    "fix": (fix_files, "The tests in test_cart.py fail. Fix the code in shop/ so they pass. Do not change the tests.", fix_check),
    "flag": (flag_files, "Add a --json flag to report/cli.py: `python3 -m report.cli hours.txt --json` prints one JSON object with the keys total, top and average (average hours per person, computed in report/stats.py). Without the flag the output must stay exactly as it is.", flag_check),
    "rename": (ren_files, "Rename the function fetch_rows in core/util.py to read_rows and its parameter limit to max_rows, everywhere in this project, the README included. Check that every module in jobs/ still runs.", ren_check),
    "log": (log_files, "Run `python3 build.py`. One step fails. Which error code does it fail with? The code is only in the output.", exp),
    "ini": (crlf_files, "In app.ini set timeout to 45 and retries to 5 for service7 only.", crlf_check),
    "lib": (lib_files, "Write funcs.py with every function of SPEC.md, and test_funcs.py with a test for each. Run the tests until they pass.", lib_check),
    "find": (cfg_files, "One site under sites/ uses another cache policy than all the others. Which site is it?", exp),
    "hop": (hop_files, lambda d: f"In which office does the manager of the manager of the lead of project {rx(d, '.proj')} sit? The people are in people/, the projects in projects.csv.", exp),
    "sum": (csv_files, "Which store had the highest revenue (units times price) from April to June 2025 in sales.csv, and how much was it? Give the amount with two decimals.", sum_ck)}
STORY = {"story": (lambda d, R: w(d, "notes.txt", "The lighthouse keeper is called Ada.\n"), "Write a story of about 400 words about a lighthouse keeper. Do not use tools or files: answer with the story itself.", lambda d, a: (len(a.split()) > 0, f"{len(a.split())} words in the last reply"))}
def make(name, d, seed):
    f, p, c = {**TASKS, **STORY}[name]; f(d, random.Random(seed * 1000 + len(name))); return p(d) if callable(p) else p
if __name__ == "__main__":
    import tempfile
    for n in TASKS: d = tempfile.mkdtemp(); print(n, len(make(n, d, 1)), TASKS[n][2](d, ""), [f for f in os.listdir(d)][:6])
