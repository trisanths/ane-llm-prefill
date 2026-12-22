"""Compare the paired MLX decode rates logged by contend.py, without MLX."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

LOG = Path(__file__).resolve().parent / "results" / "contend.jsonl"


def pairs(rows):
    if not rows or len(rows) % 2:
        raise ValueError("expected complete idle / saturated pairs")
    fields = ("model", "compress", "prompt_len", "gen")
    settings = tuple(rows[0][key] for key in fields)
    for i, row in enumerate(rows):
        if row["bench"] != "contend" or tuple(row[key] for key in fields) != settings:
            raise ValueError(f"benchmark configuration changed at row {i + 1}")
        if row["ane_duty"] != i % 2:
            raise ValueError(f"expected duty {i % 2} at row {i + 1}")
        rate = row["decode_tok_s"]
        if not (math.isfinite(rate) and rate > 0 and row["decode_s"] > 0):
            raise ValueError(f"invalid timing at row {i + 1}")
        if not math.isclose(rate * row["decode_s"], row["gen"], rel_tol=1e-5):
            raise ValueError(f"rate does not match elapsed time at row {i + 1}")
        count = row["ane_prefills"]
        bad_count = (count <= 0) if row["ane_duty"] else (count != 0)
        if bad_count or count * row["prompt_len"] != row["prompt_tok_prefilled"]:
            raise ValueError(f"invalid prefill count at row {i + 1}")
    return list(zip(rows[::2], rows[1::2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", type=Path, help="a fresh file with alternating duties 0 and 1")
    parser.add_argument("--warmup", type=int, default=1, help="initial pairs to exclude")
    args = parser.parse_args()
    rows = [json.loads(line) for line in (args.log or LOG).read_text().splitlines() if line.strip()]
    # The checked-in log starts with two duty sweeps and an unpaired trial.
    if args.log is None:
        if len(rows) < 17:
            parser.error("the saved sweep is incomplete")
        rows = rows[9:17]
    trials = pairs(rows)
    if not 0 <= args.warmup < len(trials):
        parser.error("at least one pair must remain after warmup")
    first = trials[0][0]
    print(f"{first['model']}  {first['compress']}  {first['prompt_len']} prompt tokens, {first['gen']} generated")
    print("pair   idle tok/s   busy tok/s   retained   prefills")
    ratios = []
    total = 0
    for i, (idle, busy) in enumerate(trials):
        a, b = idle["decode_tok_s"], busy["decode_tok_s"]
        n = busy["ane_prefills"]
        note = "  warmup" if i < args.warmup else ""
        print(f"{i+1:4d} {a:12.2f} {b:12.2f} {b/a:10.1%} {n:10d}{note}")
        if i >= args.warmup:
            ratios.append(b / a)
            total += n
    print(f"Median retention {median(ratios):.1%} across {len(ratios)} pairs, {total} prefills")


if __name__ == "__main__":
    main()
