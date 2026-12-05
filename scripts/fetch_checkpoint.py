#!/usr/bin/env python3
"""Download Kim's Mel-Band RoFormer vocals checkpoint at a pinned revision and check its SHA-256.

    python3 scripts/fetch_checkpoint.py [OUTPUT]     (default: MelBandRoformer.ckpt)

Standard library only. An existing file with the right hash is kept; a wrong one is replaced.
Source: https://huggingface.co/KimberleyJSN/melbandroformer (MIT), 913 MB.
"""
import hashlib
import os
import shutil
import sys
import urllib.request

REVISION = "ac9b0614ab3cd7f77219e18ba494dfd93956c348"
URL = f"https://huggingface.co/KimberleyJSN/melbandroformer/resolve/{REVISION}/MelBandRoformer.ckpt"
SHA256 = "87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e"


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(out: str) -> str:
    if os.path.exists(out):
        if sha256(out) == SHA256:
            return out
        print(f"{out}: wrong SHA-256, downloading again", file=sys.stderr)
    part = out + ".part"
    with urllib.request.urlopen(URL, timeout=60) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    got = sha256(part)
    if got != SHA256:
        os.remove(part)
        raise SystemExit(f"downloaded checkpoint has SHA-256 {got}, expected {SHA256}")
    os.replace(part, out)
    return out


if __name__ == "__main__":
    print(fetch(sys.argv[1] if len(sys.argv) > 1 else "MelBandRoformer.ckpt"))
