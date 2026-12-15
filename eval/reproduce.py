"""Run the fixed submission benchmark in a fresh output directory."""
import argparse
from pathlib import Path
import subprocess
import sys

from common import ROOT, EVAL_DIR, read_jsonl
from run_eval import CONFIGS, TEAM_CONFIGS


def run(script, *args):
    subprocess.run([sys.executable, EVAL_DIR / script, *args], cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["offline", "main", "cost", "smoke"])
    ap.add_argument("--out-dir", type=Path)
    args = ap.parse_args()
    out = (args.out_dir or ROOT / "results" / args.mode).resolve()
    if out.exists() and any(out.iterdir()):
        ap.error(f"choose an empty --out-dir to avoid mixing runs: {out}")
    out.mkdir(parents=True, exist_ok=True)

    configs = TEAM_CONFIGS + ["Optimized_Cascade_Wide"]
    flags = ["--parser", "llm", "--parser-strategy", "hybrid"]
    results = out / "llm_hybrid"
    expected = 156
    if args.mode == "offline":
        configs = CONFIGS
        flags = ["--mock", "--parser", "rule", "--sample", "30"]
        results = out / "rule" / "mock"
        expected = 22
    elif args.mode == "cost":
        configs = ["Baseline2_Unoptimized", "Optimized_Pushdown"]
        flags += ["--sample", "30"]
        expected = 22
    elif args.mode == "smoke":
        import pandas as pd
        queries = pd.read_csv(EVAL_DIR / "queries.csv")
        sample = out / "sample.csv"
        queries[queries.qid.isin(["q022A", "q022B", "q033A", "q052A"])].to_csv(sample, index=False)
        flags += ["--queries", sample]
        expected = 4

    run("run_eval.py", "--configs", ",".join(configs), "--out-dir", out, *flags)
    ids = None
    for cfg in configs:
        rows = read_jsonl(results / f"{cfg}.jsonl")
        current = {r["qid"] for r in rows}
        if len(rows) != expected or len(current) != expected or (ids is not None and ids != current):
            raise SystemExit(f"{cfg}: incomplete or inconsistent query set")
        ids = current
        errors = [r["qid"] for r in rows if r["error"] or r["failures"]]
        if errors:
            raise SystemExit(f"{cfg}: check failed queries {errors}")
    ref = "Optimized_Pushdown" if args.mode == "cost" else "Optimized_Cascade"
    run("analyze_eval.py", "--results-dir", results, "--ref", ref)
    print(f"Verified {expected} queries x {len(configs)} configurations. See {results / 'summary.md'}")


if __name__ == "__main__":
    main()
