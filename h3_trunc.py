"""Cut a public GGUF down to its first N blocks with HTTP range reads (real weights, nothing else downloaded).
usage: python h3_trunc.py REPO FILE KEEP_BLOCKS OUT [--list]"""
import re, struct, sys, urllib.request

SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def rng(url, a, b):
    for i in range(5):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={a}-{b-1}"}), timeout=300).read()
        except Exception as e:  # noqa: BLE001
            err = e
    raise err


def parse(buf):
    o = 4; ver, nt, nkv = struct.unpack_from("<IQQ", buf, o); o += 20

    def s(o):
        n, = struct.unpack_from("<Q", buf, o); return buf[o + 8:o + 8 + n], o + 8 + n

    def val(t, o):
        if t == 8: return s(o)
        if t == 9:
            et, n = struct.unpack_from("<IQ", buf, o); o += 12
            if et in SZ: return None, o + n * SZ[et]
            for _ in range(n): _, o = val(et, o)
            return None, o
        return (struct.unpack_from("<I", buf, o)[0] if t == 4 else None), o + SZ[t]
    align = 32; k0 = o
    for _ in range(nkv):
        k, o = s(o); t, = struct.unpack_from("<I", buf, o); v, o = val(t, o + 4)
        if k == b"general.alignment": align = v
    kv = buf[k0:o]; ts = []
    for _ in range(nt):
        n, o = s(o); nd, = struct.unpack_from("<I", buf, o); o += 4
        ne = struct.unpack_from(f"<{nd}Q", buf, o); o += 8 * nd
        ty, off = struct.unpack_from("<IQ", buf, o); o += 12
        ts.append((n.decode(), ne, ty, off))
    return ver, nkv, kv, ts, align, (o + align - 1) // align * align


def main():
    repo, fn, keep, out = sys.argv[1:5]; keep = int(keep)
    url = f"https://huggingface.co/{repo}/resolve/main/{fn}"
    size = int(urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=60).headers["Content-Range"].split("/")[1])
    ver, nkv, kv, ts, align, data = parse(rng(url, 0, 24 << 20))
    order = sorted(ts, key=lambda t: t[3]); end = {a[0]: b[3] for a, b in zip(order, order[1:])}; end[order[-1][0]] = size - data
    pick = []
    for n, ne, ty, off in order:
        m = None if "refiner" in n else re.search(r"(?:^|\.)(?:blk|layers|blocks)\.(\d+)\.", n)
        if "visual" in n or n.startswith(("v.", "mm.")) or (m and int(m[1]) >= keep): continue
        pick.append((n, ne, ty, off, end[n] - off))
    tot = sum(p[4] for p in pick)
    print(f"{fn}: {len(ts)} tensors -> {len(pick)}, {size/1e9:.2f} -> {tot/1e9:.2f} GB", flush=True)
    if "--list" in sys.argv:
        for p in pick: print(p)
        return
    with open(out, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", ver, len(pick), nkv) + kv)
        pos = 0
        for n, ne, ty, off, nb in pick:
            b = n.encode(); f.write(struct.pack("<Q", len(b)) + b + struct.pack(f"<I{len(ne)}QIQ", len(ne), *ne, ty, pos)); pos += nb
        f.write(b"\0" * (-f.tell() % align))
        run = []  # merge neighbours, 128 MB a request

        def flush():
            if run:
                a, b = run[0][0], run[-1][1]
                while a < b:
                    c = min(b, a + (128 << 20)); f.write(rng(url, data + a, data + c)); a = c
                run.clear()
        for _, _, _, off, nb in pick:
            if run and run[-1][1] != off: flush()
            run.append((off, off + nb))
        flush()
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
