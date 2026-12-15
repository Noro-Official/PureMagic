#!/usr/bin/env python3
"""Throughput cost of merge holds (--hold-rate), measured as paired runs.

Each circuit is scheduled once per seed without holds and then once per
(rate, hold length) with the same --rseed, so the cost of holding is the
difference between two runs that share every scheduler choice up to the first
burst. After that the schedules diverge, so a cell still needs many seeds.

    python3 hold_sweep.py run PUREMAGIC out.csv qft_n16.trans --rates 1e-6 1e-5 --lens 3 51
    python3 hold_sweep.py summary out.csv

run writes one row per run. summary prints, per circuit and cell, the mean
increase in logical cycles over the run without holds with a 95% t interval,
the share of seeds in which a burst held at least one merge, and the extra
lcycles per lcycle held (close to 1 when every hold delays the whole circuit).
"""

import argparse
import csv
import math
import os
import re
import statistics
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

SCHEDULED = re.compile(r"Scheduled (\d+) in (\d+) logical cycles")
HOLDS = re.compile(
    r"(\d+) bursts, (\d+) on busy patches, (\d+) merges held, (\d+) restarts, (\d+) lcycles held"
)
FIELDS = ["circuit", "seed", "rate", "hold_len", "radius", "rc", "lcycles",
          "bursts", "bursts_busy", "merges_held", "restarts", "lcycles_held"]
# Two-sided 95% Student t quantiles by degrees of freedom; 1.96 beyond the table.
T975 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31,
        9: 2.26, 10: 2.23, 12: 2.18, 15: 2.13, 19: 2.09, 24: 2.06, 29: 2.05}


def t975(df):
    if df > max(T975):
        return 1.96
    return T975[max(k for k in T975 if k <= df)]


def run_one(binary, trans, seed, rate, length, radius, timeout):
    """Runs puremagic in a scratch directory, so its output files go nowhere."""
    row = dict(circuit=os.path.basename(trans).split(".")[0], seed=seed, rate=rate,
               hold_len=length if rate else 0, radius=radius if rate else 0)
    cmd = [binary, "-c", os.path.basename(trans), "-u", "-r", str(seed)]
    if rate:
        cmd += ["--hold-rate", repr(rate), "--hold-len", str(length), "--hold-radius", repr(radius)]
    with tempfile.TemporaryDirectory() as d:
        os.symlink(os.path.abspath(trans), os.path.join(d, os.path.basename(trans)))
        try:
            out = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=timeout)
            row["rc"] = out.returncode
            text = out.stdout
        except subprocess.TimeoutExpired:
            row["rc"], text = "timeout", ""
    if m := SCHEDULED.search(text):
        row["lcycles"] = int(m[2])
    if m := HOLDS.search(text):
        keys = ["bursts", "bursts_busy", "merges_held", "restarts", "lcycles_held"]
        row.update({k: int(v) for k, v in zip(keys, m.groups())})
    return row


def run(args):
    jobs = [(c, s, 0.0, 0) for c in args.circuits for s in range(1, args.seeds + 1)]
    jobs += [(c, s, r, n) for c in args.circuits for r in args.rates for n in args.lens
             for s in range(1, args.seeds + 1)]
    with open(args.out, "w", newline="") as f, ProcessPoolExecutor(args.workers) as pool:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        futures = [pool.submit(run_one, args.binary, c, s, r, n, args.radius, args.timeout)
                   for c, s, r, n in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            writer.writerow(future.result())
            f.flush()
            if done % 100 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} runs", flush=True)


def summary(args):
    base, cells = {}, defaultdict(list)
    for path in args.csv:
        for r in csv.DictReader(open(path)):
            key = (r["circuit"], float(r.get("radius") or 0), int(r["hold_len"]), float(r["rate"]))
            if float(r["rate"]) == 0:
                if r["rc"] == "0":
                    base[(r["circuit"], r["seed"])] = int(r["lcycles"])
            else:
                cells[key].append(r)
    print("circuit,radius,hold_len,rate,runs,timeouts,seeds_held,"
          "overhead_pct,ci95_pct,extra_per_held")
    for (circuit, radius, length, rate), rows in sorted(cells.items()):
        overhead, extra, held, hit = [], 0, 0, 0
        for r in rows:
            b = base.get((circuit, r["seed"]))
            if r["rc"] != "0" or b is None:
                continue
            overhead.append(100 * (int(r["lcycles"]) / b - 1))
            extra += int(r["lcycles"]) - b
            held += int(r["lcycles_held"])
            hit += int(r["merges_held"]) > 0
        n = len(overhead)
        mean = statistics.mean(overhead) if n else math.nan
        ci = t975(n - 1) * statistics.stdev(overhead) / math.sqrt(n) if n > 1 else math.nan
        ratio = f"{extra / held:.2f}" if held else ""
        print(f"{circuit},{radius:g},{length},{rate:g},{n},{len(rows) - n},{hit},"
              f"{mean:.2f},{ci:.2f},{ratio}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="schedule every circuit with and without holds")
    p.add_argument("binary", help="path to the puremagic binary")
    p.add_argument("out", help="CSV file to write")
    p.add_argument("circuits", nargs="+", help=".trans files")
    p.add_argument("--rates", type=float, nargs="+", required=True,
                   help="burst onsets per patch per lcycle")
    p.add_argument("--lens", type=int, nargs="+", required=True, help="hold lengths in lcycles")
    p.add_argument("--radius", type=float, default=0.0, help="burst radius in tiles (default 0)")
    p.add_argument("--seeds", type=int, default=20, help="seeds per cell (default 20)")
    p.add_argument("--timeout", type=float, default=60, help="seconds per run (default 60)")
    p.add_argument("--workers", type=int, default=os.cpu_count(), help="parallel runs")
    p.set_defaults(func=run)
    p = sub.add_parser("summary", help="print the paired cost per cell as CSV")
    p.add_argument("csv", nargs="+", help="CSV files written by run")
    p.set_defaults(func=summary)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
