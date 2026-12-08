"""Download the raw Transfermarkt tables into data/raw/.

The source is the official, frozen snapshot of the open-source
transfermarkt-datasets project (CC0 1.0). Files already present are skipped.
A checksum file (data/checksums.txt) is written the first time and verified
on every later run, so everyone can confirm they have the same data.
"""
import hashlib
import sys
import urllib.request

from config import BASE_URL, RAW_DIR, ROOT, TABLES

CHECKSUM_FILE = ROOT / "data" / "checksums.txt"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name):
    dest = RAW_DIR / f"{name}.csv.gz"
    if dest.exists():
        print(f"  {dest.name} already present, skipping")
        return dest
    url = f"{BASE_URL}/{name}.csv.gz"
    print(f"  downloading {url}")
    tmp = RAW_DIR / f"{name}.csv.gz.part"
    # The file host refuses Python's default "Python-urllib" user agent (HTTP 403),
    # so identify as a regular client.
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0 (transfermarkt-datasets download)"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while chunk := resp.read(1 << 20):
                out.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r    {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
            print()
    except Exception as e:
        tmp.unlink(missing_ok=True)
        sys.exit(f"\nCould not download {url} ({e}).\n"
                 f"Download it in your browser and save it as {dest}, then re-run.")
    tmp.replace(dest)
    return dest


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    files = [download(t) for t in TABLES]
    actual = {p.name: sha256(p) for p in files}

    if CHECKSUM_FILE.exists():
        expected = dict(line.split()[::-1] for line in CHECKSUM_FILE.read_text().splitlines() if line.strip())
        bad = [n for n, h in actual.items() if expected.get(n) != h]
        if bad:
            sys.exit(f"Checksum mismatch for {bad}. Delete data/raw/ and re-run, "
                     "or the upstream snapshot has changed.")
        print("  checksums OK")
    else:
        CHECKSUM_FILE.write_text("".join(f"{h}  {n}\n" for n, h in sorted(actual.items())))
        print(f"  wrote {CHECKSUM_FILE.relative_to(ROOT)} (commit this file)")


if __name__ == "__main__":
    main()
