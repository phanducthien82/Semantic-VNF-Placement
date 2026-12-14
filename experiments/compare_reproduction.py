"""Compare an independent re-run of the experiments with the archived (reported) runs.

    SEMVNF_RESULTS=<dir> bash run_reproduction.sh       # re-run E2/E3, E1, E4b and E4 into <dir>
    python compare_reproduction.py --repro <dir>         # this script

For every job that exists in both result sets (matched by topology, seed, algorithm and
configuration), all outcome fields are compared: run-level metrics (acceptance, energy, carbon,
latency, exposure, pruning statistics, ...), the per-decision logs (E1, seeds 0-4) and the
per-epoch shadow records (E2/E3: every solver's solution value, gap and validity). Wall-clock
times are excluded because they depend on the machine load. The summary is written to
<dir>/reproduction_summary.json and printed as a table.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from common import ARCHIVE, ROOT

EXPERIMENTS = ("e2_shadow", "e1_online", "e4b_policy_shares", "e4_policies")
# wall-clock measurements and diagnostics that do not exist in the archived runs
SKIP_TOP = {"wall_s", "id", "status", "job", "decisions", "records", "driver"}
SKIP_REC = {"t", "hist", "n_path_keys", "coloc_share", "t_build", "t_solve_only"}


def is_time(key: str) -> bool:
    return key.startswith("t_") or key.startswith("rdf_t_") or key.endswith("_ms") or key == "wall_s"


def key_of(job: dict) -> tuple:
    return tuple(sorted((k, str(v)) for k, v in job.items() if k not in ("agent_path", "log")))


def load(path: Path) -> dict:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("status") == "ok":
            out.setdefault(key_of(r["job"]), r)
    return out


def same(a, b, rtol=1e-9) -> bool:
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) and math.isnan(b):
            return True
        return abs(a - b) <= rtol * max(1.0, abs(a), abs(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], rtol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y, rtol) for x, y in zip(a, b))
    return a == b


def compare_run(a: dict, b: dict) -> list:
    """Return the names of the outcome fields that differ between two runs of the same job."""
    diff = []
    for k in a:
        if k in SKIP_TOP or is_time(k) or k not in b:
            continue
        if not same(a[k], b[k]):
            diff.append(k)
    if "decisions" in a and "decisions" in b:
        da, db = a["decisions"], b["decisions"]
        if len(da) != len(db):
            diff.append("decisions(len)")
        else:
            for x, y in zip(da, db):
                bad = [k for k in x if not is_time(k) and k in y and not same(x[k], y[k])]
                if bad:
                    diff.append(f"decision {x.get('sfc')}: {','.join(bad)}")
                    break
    if "records" in a and "records" in b:
        ra, rb = a["records"], b["records"]
        if len(ra) != len(rb):
            diff.append("records(len)")
        else:
            nbad = 0
            for x, y in zip(ra, rb):
                bad = [k for k in x if k not in SKIP_REC and k in y and not same(x[k], y[k])]
                if bad:
                    nbad += 1
                    if nbad == 1:
                        diff.append(f"record sfc={x.get('sfc')} solver={x.get('solver')}: {','.join(bad)}")
            if nbad > 1:
                diff.append(f"... {nbad} differing shadow records in total")
    return diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repro", default=str(ROOT / "results_repro"))
    a = ap.parse_args()
    repro = Path(a.repro)
    summary = {}
    print(f"{'experiment':<20}{'archived':>9}{'re-run':>8}{'matched':>9}{'identical':>11}")
    for exp in EXPERIMENTS:
        A, B = load(ARCHIVE / exp / "runs.jsonl"), load(repro / exp / "runs.jsonl")
        keys = sorted(set(A) & set(B))
        details = {}
        for k in keys:
            d = compare_run(A[k], B[k])
            if d:
                details[" ".join(f"{x}={y}" for x, y in k)] = d
        n_rec = sum(len(A[k].get("records", [])) for k in keys)
        n_dec = sum(len(A[k].get("decisions", [])) for k in keys)
        summary[exp] = dict(archived=len(A), rerun=len(B), matched=len(keys), identical=len(keys) - len(details),
                            shadow_records=n_rec, logged_decisions=n_dec, differences=details)
        print(f"{exp:<20}{len(A):>9}{len(B):>8}{len(keys):>9}{len(keys) - len(details):>11}")
        for job, d in list(details.items())[:10]:
            print(f"   {job}: {d[:4]}")
    (repro / "reproduction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"written {repro / 'reproduction_summary.json'}")


if __name__ == "__main__":
    main()
