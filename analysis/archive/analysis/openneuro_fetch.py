"""Downloads some folders of an OpenNeuro dataset from its public bucket, and nothing else. EXPLORATORY.

    python analysis/archive/analysis/openneuro_fetch.py ds003838 --dest D:/PAVLOV --kinds eeg ecg beh

Used for the external dataset of Pavlov et al. 2022 (Scientific Data, doi:10.1038/s41597-022-01414-2,
CC0; OpenNeuro ds003838), which has the EEG and the ECG of the same people. Only the folders named in
`--kinds` are fetched (the pupil traces, 158 GB, are not). A file already there with the right size is
skipped, so a stopped run restarts where it stopped. The files are data of a third party: they stay
outside the repository and are deleted with the other data at the end of the project, and the dataset
is cited at every use.
"""
import argparse
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

BASE = "https://s3.amazonaws.com/openneuro.org"


def listing(dataset: str) -> list[tuple[str, int]]:
    """(key, size) of every object of the dataset."""
    items, token = [], None
    while True:
        q = {"list-type": "2", "prefix": dataset + "/"}
        if token:
            q["continuation-token"] = token
        xml = urllib.request.urlopen(f"{BASE}?{urllib.parse.urlencode(q)}", timeout=60).read().decode()
        items += [(k, int(s)) for k, s in re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>", xml)]
        m = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", xml)
        if not m:
            return items
        token = m.group(1)


def wanted(key: str, kinds: Sequence[str]) -> bool:
    """A file of the top of the dataset (descriptions, participants) or of one of the folders `kinds` of a subject."""
    parts = key.split("/")[1:]
    return len(parts) < 3 or parts[1] in kinds


def fetch(key: str, size: int, dest: Path, tries: int = 4) -> None:
    out = dest / key
    if out.exists() and out.stat().st_size == size:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(f"{BASE}/{urllib.parse.quote(key)}", timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if tmp.stat().st_size != size:
                raise OSError(f"{key}: {tmp.stat().st_size} bytes read, {size} expected")
            tmp.replace(out)
            return
        except Exception as err:
            if attempt == tries - 1:
                raise
            print(f"{key}: {type(err).__name__}, trying again", flush=True)
            time.sleep(5 * (attempt + 1))


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("dataset")
    p.add_argument("--dest", required=True)
    p.add_argument("--kinds", nargs="+", required=True, help="folders of each subject to fetch, e.g. eeg ecg")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    dest = Path(a.dest)
    todo = [(k, s) for k, s in listing(a.dataset) if wanted(k, a.kinds)]
    print(f"{len(todo)} files, {sum(s for _, s in todo) / 1e9:.1f} GB", flush=True)
    done = failed = 0
    with ThreadPoolExecutor(a.workers) as pool:
        futures = {pool.submit(fetch, k, s, dest): k for k, s in todo}
        for f, k in futures.items():
            try:
                f.result()
                done += 1
            except Exception as err:
                failed += 1
                print(f"FAILED {k}: {type(err).__name__}: {err}", flush=True)
            if (done + failed) % 50 == 0:
                print(f"{done + failed}/{len(todo)}", flush=True)
    print(f"done, {failed} file(s) failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
