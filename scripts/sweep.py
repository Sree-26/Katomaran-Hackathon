"""Speed-versus-fidelity sweep: run the pipeline over a grid of config values and compare with a baseline.

    python scripts/sweep.py --source data/x.mp4 --baseline baseline.json \
        --grid detection_frame_skip=1,2,3,4 reembed_interval_s=0,0.5,1

Each combination is run through the same machinery as eval.py (separate process, measured from
outside). The table shows fps, speedup over the baseline, and how many baseline events are still
reproduced (type, order and time within eval.py's tolerance). Use it to pick the point on the curve
where speed stops being worth the lost fidelity. Results are also written to --csv.
"""
import argparse
import csv
import itertools
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import eval as scorecard  # noqa: E402


def parse_grid(items):
    grid = {}
    for item in items:
        key, values = item.split("=", 1)
        grid[key] = [json.loads(v) for v in values.split(",")]
    return grid


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True)
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--baseline", help="baseline.json saved by eval.py --save-baseline")
    ap.add_argument("--grid", nargs="+", required=True, metavar="KEY=V1,V2")
    ap.add_argument("--csv", default="sweep.csv")
    args = ap.parse_args()

    base_cfg = json.loads(Path(args.config).read_text())
    base = json.loads(Path(args.baseline).read_text()) if args.baseline else None
    grid = parse_grid(args.grid)
    rows = []
    work = Path(tempfile.mkdtemp(prefix="sweep_"))
    try:
        for combo in itertools.product(*grid.values()):
            overrides = dict(zip(grid.keys(), combo))
            cfg = {**base_cfg, **overrides}
            # models are resolved relative to the config file, so write the temp config next to the real one
            cfg_path = Path(args.config).resolve().with_name(".sweep_config.json")
            cfg_path.write_text(json.dumps(cfg))
            out = work / "out"
            out.mkdir(exist_ok=True)
            scorecard.clear_outputs(out)
            r = scorecard.run_pipeline(Path(args.source).resolve(), cfg_path, out)
            cfg_path.unlink(missing_ok=True)
            m = json.loads((out / "metrics.json").read_text())
            events, _ = scorecard.read_events(out)
            problems, summary = scorecard.check_output(out)
            row = {**overrides, "fps": m["fps"], "cpu_s": round(r["cpu_s"], 1), "peak_mb": round(r["peak_rss_mb"]),
                   "events": len(events), "visitors": summary["visitors"], "output_ok": not problems}
            if base:
                matched, n_base, _ = scorecard.compare_events(events, base["events"])
                row["speedup"] = round(m["fps"] / base["scorecard"]["speed"]["fps"], 2)
                row["matched"] = f"{matched}/{n_base}"
                row["same_visitors"] = summary["visitors"] == base["scorecard"]["output_check"]["visitors"]
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten to {args.csv}")


if __name__ == "__main__":
    main()
