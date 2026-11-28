"""Reproduce the hypotheses H1 to H3 and the replication of H1 on FACED, in one command.

    python analysis/reproduce/hypotheses.py              # about half an hour on a laptop CPU
    python analysis/reproduce/figures.py                 # draws analysis/reproduce/figures/hypotheses.png among others

It needs the per-trial tables of the confirmation participants (out/confirmation, see the main README,
"Reproduce") and, for the replication, those of FACED (`python analysis/hypotheses/faced.py extract --data <BIDS
copy of FACED> --out out/faced`; FACED: Chen et al. 2023, Scientific Data 10, 740, CC-BY-4.0). It
writes, in out/reproduce/ (git-ignored):

  hypotheses.json   H1, H1b, H2 and H3 with the "same video, other person" null (analysis/hypotheses/confirm.py,
                    the confirmatory models frozen on 11 November 2026, 200 permutations, seed 0)
  faced.json        H1 on FACED, in raw and standardised units, and its combination with HABS
                    (analysis/hypotheses/faced.py)

hypotheses.json lists the participants a model had to drop, as confirm.py always does; the figure and
the printed summary hold aggregate values only.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analysis_paths  # noqa: E402,F401  every analysis/ subfolder
sys.path.insert(0, str(ROOT))

import confirm  # noqa: E402
import faced  # noqa: E402

O = ROOT / "out"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sessions", default=str(O / "confirmation"), help="folder holding sessions/ and sessions_clean/")
    p.add_argument("--split", default=str(ROOT / "analysis" / "config" / "split_v1.json"))
    p.add_argument("--faced", default=str(O / "faced"), help="output folder of analysis/hypotheses/faced.py extract")
    p.add_argument("--participants", default=str(ROOT / "data" / "participants_train.csv"))
    p.add_argument("--out", default=str(O / "reproduce"))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hyp = out / "hypotheses.json"

    print("[1/2] H1 to H3 on the confirmation participants", flush=True)
    confirm.main(["--sessions", a.sessions, "--split", a.split, "--out", str(hyp), "--participants", a.participants])

    print("[2/2] H1 on FACED", flush=True)
    tables = sorted((Path(a.faced) / "sessions").glob("sub-*.csv.gz"))
    if not tables:
        print(f"no FACED table in {a.faced}/sessions: replication skipped")
    else:
        trials = pd.concat([pd.read_csv(t) for t in tables], ignore_index=True)
        habs = faced.habs_h1(Path(a.sessions), Path(a.split), Path(a.participants), results=hyp)
        res = {"status": "complete", "n_tables": len(tables), **faced.fit(trials, habs)}
        (out / "faced.json").write_text(json.dumps(confirm._json_safe(res), indent=1, allow_nan=False),
                                        encoding="utf-8")

    r = json.loads(hyp.read_text(encoding="utf-8"))
    h1, h3, null = r["h1"], r["h3"], r["cross_pair_null"]
    print(f"\nH1 beta = {h1['beta']['arousal_w']:+.4f} {h1['ci']['arousal_w']} (supported: {h1['supported']}); "
          f"H2 supported: {r['h2']['supported']}; H3 beta = {h3['beta']:+.4f} {h3['ci']}, "
          f"null p = {null['p']:.3f} (supported: {h3['supported']})")
    if (out / "faced.json").exists():
        f = json.loads((out / "faced.json").read_text(encoding="utf-8"))
        print(f"FACED, standardised: {f['primary']['standardised']['beta']:+.4f} "
              f"{f['primary']['standardised']['ci']} (decision: {f['decision']})")


if __name__ == "__main__":
    main()
