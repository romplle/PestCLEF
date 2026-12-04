"""Download a HuggingFace model with parallel HTTP range requests (single-stream downloads are slow here).

  python scripts/fetch_model.py microsoft/deberta-v3-large config.json spm.model tokenizer_config.json pytorch_model.bin
"""

import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N_PARTS = 8


def url(repo: str, name: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/main/{name}"


def size_of(u: str) -> int:
    req = urllib.request.Request(u, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def fetch_range(u: str, a: int, b: int, retries: int = 10) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(u, headers={"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) == b - a + 1:
                return data
        except Exception as e:  # network hiccups: retry
            print(f"  range {a}-{b} attempt {attempt}: {e}", flush=True)
    raise RuntimeError(f"failed range {a}-{b}")


def main():
    repo, names = sys.argv[1], sys.argv[2:]
    out_dir = ROOT / "models" / "hf" / repo.split("/")[-1]
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        dst = out_dir / name
        u = url(repo, name)
        total = size_of(u)
        if dst.exists() and dst.stat().st_size == total:
            print(f"{name}: already complete")
            continue
        chunk = -(-total // N_PARTS)
        ranges = [(i, min(i + chunk, total) - 1) for i in range(0, total, chunk)]
        with ThreadPoolExecutor(len(ranges)) as ex:
            parts = list(ex.map(lambda r: fetch_range(u, *r), ranges))
        dst.write_bytes(b"".join(parts))
        print(f"{name}: {total} bytes")


if __name__ == "__main__":
    main()
