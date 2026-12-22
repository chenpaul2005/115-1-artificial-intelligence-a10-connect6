import hashlib, json, os, sys
from concurrent.futures import ThreadPoolExecutor

JOBS = [
    ("hf_lmstudio-community_Qwen3.8-27B-MLX-4bit.json", "~/.lmstudio/models/lmstudio-community/Qwen3.8-27B-MLX-4bit"),
    ("hf_lmstudio-community_Qwen3.8-27B-MLX-8bit.json", "~/.lmstudio/models/lmstudio-community/Qwen3.8-27B-MLX-8bit"),
    ("hf_unsloth_Qwen3.8-27B-GGUF.json", "~/.lmstudio/models/unsloth/Qwen3.8-27B-GGUF"),
]

def digest(path, lfs):
    if lfs:
        h = hashlib.sha256()
    else:  # git blob sha1
        h = hashlib.sha1(); h.update(b"blob %d\0" % os.path.getsize(path))
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()

tasks = []
for listing, d in JOBS:
    d = os.path.expanduser(d)
    for e in json.load(open(listing)):
        if e["type"] != "file":
            continue
        p = os.path.join(d, e["path"])
        if not os.path.exists(p):
            continue  # only check files that were downloaded
        lfs = e.get("lfs")
        tasks.append((d, e["path"], p, e["size"], lfs["oid"] if lfs else e["oid"], bool(lfs)))

def run(t):
    d, name, p, size, oid, lfs = t
    if os.path.getsize(p) != size:
        return (d, name, "SIZE MISMATCH")
    return (d, name, "OK" if digest(p, lfs) == oid else "HASH MISMATCH")

with ThreadPoolExecutor(6) as ex:
    for d, name, status in ex.map(run, tasks):
        print(f"{os.path.basename(d)}/{name}: {status}", flush=True)
