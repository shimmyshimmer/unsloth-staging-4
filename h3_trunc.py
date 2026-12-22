"""Cut a public GGUF down to its first N blocks with HTTP range reads (real weights, nothing else downloaded).
usage: python h3_trunc.py REPO FILE KEEP_BLOCKS OUT [--list]"""
import math, re, struct, sys, urllib.request

import numpy as np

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
    # BF16 (30) has no kernels on the virtual GPU: small tensors to F32 (exact), large ones to F16
    new = lambda ne, ty: ty if ty != 30 else (0 if math.prod(ne) < 4 << 20 else 1)  # noqa: E731
    size2 = lambda ne, ty, nb: nb * 2 if ty == 30 and new(ne, ty) == 0 else nb  # noqa: E731
    pad = lambda n: -n % align  # noqa: E731
    with open(out, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", ver, len(pick), nkv) + kv)
        pos = 0
        for n, ne, ty, off, nb in pick:
            b = n.encode(); f.write(struct.pack("<Q", len(b)) + b + struct.pack(f"<I{len(ne)}QIQ", len(ne), *ne, new(ne, ty), pos)); z = size2(ne, ty, nb); pos += z + pad(z)
        f.write(b"\0" * pad(f.tell()))
        i = 0
        while i < len(pick):
            j = i + 1   # neighbours in one request, up to 256 MB
            while j < len(pick) and pick[j][3] == pick[j - 1][3] + pick[j - 1][4] and pick[j][3] + pick[j][4] - pick[i][3] < 256 << 20: j += 1
            a = pick[i][3]; e = pick[j - 1][3] + pick[j - 1][4]; buf = b"".join(rng(url, data + x, data + min(e, x + (512 << 20))) for x in range(a, e, 512 << 20))
            for n, ne, ty, off, nb in pick[i:j]:
                raw = buf[off - a:off - a + nb]
                if ty == 30:
                    v = (np.frombuffer(raw[:math.prod(ne) * 2], "<u2").astype("<u4") << 16).view("<f4"); raw = (v if new(ne, ty) == 0 else v.astype("<f2")).tobytes(); assert np.isfinite(np.frombuffer(raw, "<f4" if new(ne, ty) == 0 else "<f2")).all(), n
                    raw += b"\0" * (size2(ne, ty, nb) - len(raw))
                f.write(raw + b"\0" * pad(len(raw)))
            i = j
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
