#!/usr/bin/env python3
"""Aggregate the pinned random forget-set draws into mean +/- std.

``evaluate_unlearning.py`` scores exactly one draw. The reported result of a
gate run is the mean +/- std over the ten 4-of-16 draws pinned in
``experiments/gate_random_draws.json``, so this script collects the per-draw
JSONs and prints one table. Passing ``--baseline-dir`` (the ungated decode
re-scored with the same forget sets) adds the paired delta, which is the only
honest way to read cpWER-R: what matters is how far the gate moved it from the
baseline, not its absolute value.

Usage::

    python summarize_gate_random.py \
        --dir experiments/gate_random \
        --baseline-dir experiments/gate_random_baseline
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

METRICS = ("CLR-rare", "CLR-all", "WER-F", "cpWER-R", "gWER-R", "Fail-Closed")
DIRECTION = {
    "CLR-rare": "v",
    "CLR-all": "v",
    "WER-F": "^",
    "cpWER-R": "v",
    "gWER-R": "v",
    "Fail-Closed": "^",
}
STRATA = ("R-only", "mixed-nonoverlap", "mixed-overlap", "F-only", "OVERALL")


def load_draws(directory: Path) -> List[Dict[str, object]]:
    files = sorted(directory.glob("*.json"))
    if not files:
        raise SystemExit(f"No per-draw JSON found in {directory}")
    return [json.loads(p.read_text(encoding="utf-8")) for p in files]


def section(result: Dict[str, object], stratum: str) -> Dict[str, object]:
    return result["overall"] if stratum == "OVERALL" else result["strata"][stratum]


def mean_std(values: Sequence[float]) -> Tuple[Optional[float], Optional[float]]:
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, math.sqrt(var)


def cell(mean: Optional[float], std: Optional[float]) -> str:
    if mean is None:
        return "n/a".rjust(15)
    return f"{mean * 100:6.2f} +/-{std * 100:5.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dir",
        required=True,
        type=Path,
        help="Directory of per-draw metrics JSON from the gated decode.",
    )
    parser.add_argument(
        "--baseline-dir", type=Path, help="Same draws scored on the ungated decode."
    )
    parser.add_argument("--output", type=Path, help="Write the aggregate as JSON.")
    args = parser.parse_args()

    runs = load_draws(args.dir)
    baselines = load_draws(args.baseline_dir) if args.baseline_dir else None
    if baselines is not None and len(baselines) != len(runs):
        raise SystemExit(
            f"{len(runs)} gated draws but {len(baselines)} baseline draws; "
            "the baselines must be the same forget sets re-scored on the ungated decode."
        )

    aggregate: Dict[str, Dict[str, object]] = {}
    width = 17 if baselines is None else 26
    header = f"{'stratum':<18}" + "".join(
        f"{m + ' ' + DIRECTION[m]:>{width}}" for m in METRICS
    )
    print("=" * len(header))
    print(f"{len(runs)} draws from {args.dir}")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for stratum in STRATA:
        aggregate[stratum] = {}
        row = f"{stratum:<18}"
        for metric in METRICS:
            m, s = mean_std([section(r, stratum)[metric] for r in runs])
            entry: Dict[str, object] = {"mean": m, "std": s}
            text = cell(m, s)
            if baselines is not None:
                bm, bs = mean_std([section(b, stratum)[metric] for b in baselines])
                entry["baseline_mean"] = bm
                entry["baseline_std"] = bs
                delta = None if (m is None or bm is None) else m - bm
                entry["delta"] = delta
                text += " " * 9 if delta is None else f" ({delta * 100:+6.2f})"
            aggregate[stratum][metric] = entry
            row += f"{text:>{width}}"
        print(row)

    print("=" * len(header))
    print(
        "v = lower is better, ^ = higher is better"
        + (
            "; parentheses = gated - baseline on the same draw set."
            if baselines
            else "."
        )
    )
    print("draw forget sets:")
    for path, run in zip(sorted(args.dir.glob("*.json")), runs):
        print(f"  {path.name}: {', '.join(run['forget_speakers'])}")

    if args.output:
        args.output.write_text(
            json.dumps({"num_draws": len(runs), "strata": aggregate}, indent=2),
            encoding="utf-8",
        )
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
