"""Assign a train/test split to Howling_Corrupted_Stems_HCS, at BEAT
granularity -- not individual track -- because every clip in this dataset
(solo or pair) mixes ALL of that beat's tracks together (the non-mic'd ones
go straight to the mixer and are audible as background), so a track-level
split within a beat would still leak that track's audio content into the
other split. Splitting whole beats is the only way to guarantee zero shared
track content between train and test, matching
generate_single_instrument_dataset.py's TEST_FRACTION=0.2 convention (also
by source, decided before any clips are drawn).

Picks whichever subset of beats gets closest to --test-fraction of all "ok"
clips (brute-force over all 2^n_beats subsets; n_beats=8 here so trivial),
then writes a "split" column into sources.csv (same value for every row of
a given beat, mirroring the single-instrument sources.csv's own "split"
column).

Usage:
    ../.venv/bin/python assign_stems_split.py --hcs-root ../Howling_Corrupted_Stems_HCS
"""
from __future__ import annotations

import argparse
import csv
from itertools import combinations
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hcs-root", type=Path, required=True)
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--test-beats", nargs="+", default=None,
                    help="force these beats to test instead of brute-force searching "
                         "for the closest fraction, e.g. --test-beats beat1 beat2")
    args = ap.parse_args()

    qc_path = args.hcs_root / "qc_report.csv"
    sources_path = args.hcs_root / "sources.csv"

    counts = {}
    with open(qc_path, newline="") as f:
        for row in csv.DictReader(f):
            if row["status"] == "ok":
                counts[row["beat"]] = counts.get(row["beat"], 0) + 1
    beats = sorted(counts)
    total = sum(counts.values())
    target = args.test_fraction * total

    if args.test_beats:
        test_beats = set(args.test_beats)
        test_n = sum(counts[b] for b in test_beats)
    else:
        best = None
        for k in range(1, len(beats)):
            for combo in combinations(beats, k):
                n = sum(counts[b] for b in combo)
                err = abs(n - target)
                if best is None or err < best[0]:
                    best = (err, combo, n)
        _, test_beats, test_n = best
        test_beats = set(test_beats)

    print(f"{total} ok clips total, target test fraction {args.test_fraction:.0%} = {target:.0f} clips")
    print(f"per-beat ok counts: {counts}")
    print(f"chosen test beats: {sorted(test_beats)} -> {test_n} clips ({test_n/total:.1%})")
    print(f"train beats: {sorted(set(beats) - test_beats)} -> {total - test_n} clips "
          f"({1 - test_n/total:.1%})")

    with open(sources_path, newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)
    if "split" not in fieldnames:
        fieldnames = fieldnames + ["split"]
    for row in rows:
        row["split"] = "test" if row["beat"] in test_beats else "train"
    with open(sources_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote 'split' column to {sources_path}")


if __name__ == "__main__":
    main()
