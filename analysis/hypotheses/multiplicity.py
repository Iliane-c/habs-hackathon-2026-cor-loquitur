"""Inventory of every test run on the confirmation set, and how much to trust a small effect.

Reads the result files only; fits nothing. The rules below were written before the output was
looked at.

1. `table`: one row per stored test (every coefficient with a p-value in the result files).
   - results.json holds the confirmatory tests (H1 to H3, planned and frozen before the data
     were opened): they are listed as they are, without correction.
   - every other file is exploratory: the files of FILES must exist; those of OPTIONAL (written
     by later analyses) and the FACED replication (--faced; Chen et al. 2023, Scientific Data 10,
     740, doi:10.1038/s41597-023-02650-w) are added when they exist, and listed as missing
     otherwise. A permutation p-value (`p_perm`, analysis/measures/decode.py) counts as a test.
     Two Holm corrections are given side by side:
       p_holm_family  within the family, i.e. the tests answering one question (file/section;
                      file/rating/section for the multimodal models);
       p_holm_all     across all exploratory tests at once (the most severe reading).
     Refits of one model (with and without a covariate) and the valence coefficients count as
     tests, which makes both corrections conservative.
2. `design`: type S (wrong sign) and type M (exaggeration) errors of Gelman and Carlin (2014),
   for H1 and H3, from the standard error of the estimate and a plausible true effect. No
   published estimate exists for our model (person level, video fixed effect), so the true effect
   is taken as the estimate, half of it and a quarter of it; for H1 the between-video estimate of
   Borah et al. 2025 (+0.016 per rating point) is added.

    python analysis/hypotheses/multiplicity.py --folder out/confirmation --out out/confirmation/multiplicity.json
        --faced out/faced/faced.json
"""
import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

CONFIRMATORY = "results"
FILES = (CONFIRMATORY, "respiration", "multimodal", "levels", "checks", "counter")
OPTIONAL = ("extras", "decode", "learning", "coupling", "hep", "sdg", "exponents")
FACED = "faced"
FAMILY_DEPTH = {"multimodal": 3}
FRACTIONS = {"estimate": 1.0, "half the estimate": 0.5, "a quarter of the estimate": 0.25}
BORAH = 0.016


def holm(pvalues: Sequence[float]) -> list:
    """Holm-adjusted p-values, in the order given."""
    p = np.asarray(pvalues, float)
    if not len(p):
        return []
    order = np.argsort(p)
    adjusted = np.minimum(np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]), 1.0)
    out = np.empty(len(p))
    out[order] = adjusted
    return out.tolist()


def type_sm(se: float, true_effect: float, alpha: float = 0.05) -> dict:
    """Power, type S error and exaggeration ratio of a normal estimate (Gelman & Carlin 2014)."""
    z, d = norm.ppf(1 - alpha / 2), abs(true_effect) / se
    hi, lo = norm.sf(z - d), norm.cdf(-z - d)
    power = hi + lo
    mean_abs = abs(true_effect) * (hi - lo) + se * (norm.pdf(z - d) + norm.pdf(z + d))
    return {"true_effect": float(true_effect), "power": float(power), "type_s": float(lo / power),
            "exaggeration": float(mean_abs / power / abs(true_effect))}


def design(beta: float, ci: Sequence[float], external: dict | None = None) -> dict:
    """Type S and M errors for an estimate, under the planned true effects."""
    se = (ci[1] - ci[0]) / (2 * norm.ppf(0.975))
    effects = {**{name: f * beta for name, f in FRACTIONS.items()}, **(external or {})}
    return {"beta": float(beta), "se": float(se), "scenarios": {n: type_sm(se, e) for n, e in effects.items()}}


def collect(results: dict, source: str) -> list:
    """One row per stored test: every node holding a `p`, one row per coefficient."""
    rows = []

    def walk(node, path):
        if not isinstance(node, dict):
            return
        if "p" in node:
            p, beta, ci = node["p"], node.get("beta"), node.get("ci")
            for e in (p if isinstance(p, dict) else [""]):
                pick = (lambda x: x[e] if isinstance(x, dict) else x) if e else (lambda x: x)
                interval = pick(ci) if ci is not None else None
                rows.append({"path": "/".join(path), "effect": e, "beta": pick(beta) if beta is not None else None,
                             "ci": tuple(interval) if interval is not None else None, "p": pick(p),
                             "n_trials": node.get("n_trials")})
        if "p_perm" in node:
            rows.append({"path": "/".join(path), "effect": "auc", "beta": node.get("auc"), "ci": None,
                         "p": node["p_perm"], "n_trials": node.get("n_trials")})
        for k, v in node.items():
            walk(v, [*path, k])

    walk(results, [source])
    return rows


def table(files: dict) -> pd.DataFrame:
    """Every test of every file, with the two Holm corrections for the exploratory ones."""
    t = pd.DataFrame([r for source, content in files.items() for r in collect(content, source)])
    parts = t.path.str.split("/")
    t["kind"] = np.where(parts.str[0] == CONFIRMATORY, "confirmatory", "exploratory")
    t["family"] = [("/".join(p[:FAMILY_DEPTH.get(p[0], 2)])) for p in parts]
    expl = t.kind == "exploratory"
    t["p_holm_family"], t["p_holm_all"] = np.nan, np.nan
    for _, ix in t[expl].groupby("family").groups.items():
        t.loc[ix, "p_holm_family"] = holm(t.loc[ix, "p"])
    t.loc[expl, "p_holm_all"] = holm(t.loc[expl, "p"])
    return t


def summary(t: pd.DataFrame, alpha: float = 0.05) -> dict:
    out = {}
    for kind, g in t.groupby("kind"):
        out[kind] = {"n_tests": int(len(g)), "n_raw": int((g.p < alpha).sum())}
        if kind == "exploratory":
            out[kind].update(n_families=int(g.family.nunique()), n_holm_family=int((g.p_holm_family < alpha).sum()),
                             n_holm_all=int((g.p_holm_all < alpha).sum()),
                             families={f: {"n_tests": int(len(x)), "n_raw": int((x.p < alpha).sum()),
                                           "n_holm_family": int((x.p_holm_family < alpha).sum()),
                                           "n_holm_all": int((x.p_holm_all < alpha).sum())}
                                       for f, x in g.groupby("family")})
    return out


def load(folder: Path, faced: Path | None = None) -> tuple[dict, list]:
    """The result files by name, and the names of the optional ones that do not exist.

    A file of FILES that is missing raises FileNotFoundError; any file that is not complete raises."""
    paths = {f: Path(folder) / f"{f}.json" for f in (*FILES, *OPTIONAL)}
    if faced is not None:
        paths[FACED] = Path(faced)
    missing = [f for f, path in paths.items() if f not in FILES and not path.exists()]
    files = {f: json.loads(path.read_text(encoding="utf-8")) for f, path in paths.items() if f not in missing}
    incomplete = [f for f, c in files.items() if c.get("status") != "complete"]
    if incomplete:
        raise RuntimeError(f"result files not complete: {incomplete}")
    return files, missing


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--folder", required=True, help="folder holding the result files")
    p.add_argument("--out", required=True)
    p.add_argument("--faced", help="result file of the FACED replication (analysis/hypotheses/faced.py fit)")
    a = p.parse_args(argv)
    files, missing = load(Path(a.folder), a.faced and Path(a.faced))
    t = table(files)
    h1, h3 = files[CONFIRMATORY]["h1"], files[CONFIRMATORY]["h3"]
    results = {"exploratory": True, "code_versions": {f: c.get("code_version") for f, c in files.items()},
               "missing": missing, "citations": {FACED: files[FACED]["citation"]} if FACED in files else {},
               "summary": summary(t),
               "design": {"h1": design(h1["beta"]["arousal_w"], h1["ci"]["arousal_w"], {"Borah et al. 2025": BORAH}),
                          "h3": design(h3["beta"], h3["ci"])},
               "tests": json.loads(t.to_json(orient="records"))}
    out = Path(a.out)
    out.write_text(json.dumps(results, indent=1, allow_nan=False), encoding="utf-8")
    t.to_csv(out.with_suffix(".csv"), index=False)
    print(f"wrote {out} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
