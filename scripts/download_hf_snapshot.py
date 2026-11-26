#!/usr/bin/env python3
"""Download a pinned public HF snapshot with resumable curl and hash checks."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time


def curl(url, target, resume=False):
    command = ["curl", "-fLsS", "--retry", "3", "--retry-delay", "3",
               "--connect-timeout", "20", "--max-time", "1800"]
    if resume:
        command += ["-C", "-"]
    subprocess.run(command + ["-o", str(target), url], check=True)


def valid(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    lfs = entry.get("lfs")
    digest = hashlib.sha256() if lfs else hashlib.sha1()
    if not lfs:
        digest.update(f"blob {entry['size']}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == (lfs["sha256"] if lfs else entry["blobId"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--repo-type", choices=["model", "dataset"], default="model")
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--tokenizer-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--range-workers", type=int, default=1,
                        help="Parallel 64 MiB ranges per large file")
    args = parser.parse_args()
    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / "download_manifest.json"
    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
    api_collection = "datasets" if args.repo_type == "dataset" else "models"
    repo_url = f"{endpoint}/{'datasets/' if args.repo_type == 'dataset' else ''}{args.repo}"
    if manifest.exists():
        metadata = json.loads(manifest.read_text())
        if metadata["id"] != args.repo:
            raise ValueError("Destination belongs to a different repository")
        if args.revision != "main" and metadata["sha"] != args.revision:
            raise ValueError("Destination is pinned to a different revision")
    elif args.verify_only:
        raise FileNotFoundError(manifest)
    else:
        curl(f"{endpoint}/api/{api_collection}/{args.repo}/revision/{args.revision}?blobs=true", manifest)
        metadata = json.loads(manifest.read_text())
    revision = metadata["sha"]
    print(f"{args.repo}@{revision} -> {destination}", flush=True)
    entries = metadata["siblings"]
    if args.tokenizer_only:
        names = {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                 "added_tokens.json", "vocab.json", "merges.txt", "tokenization_llada.py"}
        entries = [entry for entry in entries if entry["rfilename"] in names]

    def download(entry):
        path = destination / entry["rfilename"]
        if not path.is_relative_to(destination):
            raise ValueError(f"Invalid remote path: {path}")
        if valid(path, entry):
            print(f"Verified {path.name}", flush=True)
            return
        if args.verify_only:
            raise ValueError(f"Missing or invalid: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        print(f"Downloading {path.name} ({entry['size']:,} bytes)", flush=True)
        if args.range_workers > 1 and entry["size"] > 256 * 1024 * 1024:
            base = partial.stat().st_size if partial.exists() else 0
            if base > entry["size"]:
                raise ValueError(f"Oversized partial file: {partial}")
            chunk_dir = destination / ".ranges" / path.name
            chunk_dir.mkdir(parents=True, exist_ok=True)
            ranges = [(start, min(start + 64 * 1024 * 1024, entry["size"]) - 1)
                      for start in range(base, entry["size"], 64 * 1024 * 1024)]

            def fetch_range(bounds):
                start, end = bounds
                chunk = chunk_dir / f"{start}-{end}"
                headers = chunk.with_suffix(".headers")
                expected = f"bytes {start}-{end}/{entry['size']}"
                def complete():
                    if not chunk.exists() or chunk.stat().st_size != end - start + 1 or not headers.exists():
                        return False
                    found = re.findall(r"^content-range:\s*(.+)$", headers.read_text(), re.I | re.M)
                    return bool(found) and found[-1].strip() == expected
                if not complete():
                    subprocess.run([
                        "curl", "-fLsS", "--retry", "4", "--retry-delay", "3",
                        "--connect-timeout", "20", "--max-time", "300",
                        "--range", f"{start}-{end}", "--dump-header", str(headers),
                        "-o", str(chunk),
                        f"{repo_url}/resolve/{revision}/{entry['rfilename']}",
                    ], check=True)
                if not complete():
                    raise ValueError(f"Invalid range response: {chunk}")
                print(f"Range complete: {path.name} {start}-{end}", flush=True)
                return chunk

            with concurrent.futures.ThreadPoolExecutor(max_workers=args.range_workers) as pool:
                chunks = list(pool.map(fetch_range, ranges))
            assembled = path.with_name(path.name + ".assembled")
            with assembled.open("wb") as output:
                if partial.exists():
                    with partial.open("rb") as prefix:
                        shutil.copyfileobj(prefix, output, 8 * 1024 * 1024)
                for chunk in chunks:
                    with chunk.open("rb") as source:
                        shutil.copyfileobj(source, output, 8 * 1024 * 1024)
            if not valid(assembled, entry):
                raise ValueError(f"Hash mismatch: {assembled}")
            assembled.replace(path)
            partial.unlink(missing_ok=True)
            for chunk in chunks:
                chunk.unlink()
                chunk.with_suffix(".headers").unlink()
            print(f"Verified {path.name}", flush=True)
            return
        for attempt in range(3):
            try:
                if partial.exists() and partial.stat().st_size >= entry["size"]:
                    if valid(partial, entry):
                        partial.replace(path)
                        return
                    raise ValueError(f"Invalid complete partial file: {partial}")
                curl(f"{repo_url}/resolve/{revision}/{entry['rfilename']}", partial, True)
                if not valid(partial, entry):
                    raise ValueError(f"Hash mismatch: {partial}")
                partial.replace(path)
                print(f"Verified {path.name}", flush=True)
                return
            except subprocess.CalledProcessError:
                if attempt == 2:
                    raise
                time.sleep(3)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(download, entries))
    print("Snapshot complete; all selected files verified.", flush=True)


if __name__ == "__main__":
    main()
