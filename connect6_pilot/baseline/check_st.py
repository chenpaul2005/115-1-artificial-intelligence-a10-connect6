import json, struct, sys, os
d = sys.argv[1]
idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
need = set(idx["weight_map"].values())
ok = True
total_t = 0
for f in sorted(need):
    p = os.path.join(d, f)
    if not os.path.exists(p):
        print("MISSING", f); ok = False; continue
    size = os.path.getsize(p)
    with open(p, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(n))
    hdr.pop("__metadata__", None)
    end = max(v["data_offsets"][1] for v in hdr.values())
    expect = 8 + n + end
    total_t += len(hdr)
    status = "OK" if expect == size else f"SIZE MISMATCH expect {expect}"
    if expect != size: ok = False
    # every tensor the index maps to this file must be in the header
    missing = [k for k, v in idx["weight_map"].items() if v == f and k not in hdr]
    if missing: ok = False; status += f" missing {len(missing)} tensors"
    print(f, size, status)
print("tensors:", total_t, "index:", len(idx["weight_map"]), "ALL OK" if ok else "PROBLEM")
