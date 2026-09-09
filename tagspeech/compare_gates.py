#!/usr/bin/env python3
"""Three-way table over the pinned forget-set draws.

``summarize_gate_random.py`` compares one gated run against its baseline. This
puts several systems side by side on the *same* draws, which is what the
semantic-branch CGM vs voice-branch gate question needs:

    ungated baseline    what the released TagSpeech emits, re-scored per draw
    voice-branch gate   SpeakerRedactionGate, a learned redaction direction in
                        the voice stream (tsu-gate branch)
    semantic CGM        this branch: frame x speaker gate that suppresses the
                        semantic stream

Every system must have one JSON per draw, produced by evaluate_unlearning.py
with the same --draws file, so row i means the same forget set everywhere.

Usage::

    python compare_gates.py \
        --system baseline=experiments/cgm_random_baseline \
        --system voice-gate=experiments/gate_random_json \
        --system semantic-cgm=experiments/cgm_random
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


def load(directory: Path) -> Dict[int, Dict[str, object]]:
    """Per-draw results keyed by draw index, so partial runs still line up."""
    files = sorted(directory.glob("draw*.json"), key=lambda p: int(p.stem[4:]))
    if not files:
        raise SystemExit(f"No per-draw JSON in {directory}")
    return {int(p.stem[4:]): json.loads(p.read_text(encoding="utf-8")) for p in files}


def section(result: Dict[str, object], stratum: str) -> Dict[str, object]:
    return result["overall"] if stratum == "OVERALL" else result["strata"][stratum]


def mean_std(values: Sequence[Optional[float]]) -> Tuple[Optional[float], Optional[float]]:
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None
    mean = sum(vals) / len(vals)
    if len(vals) == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    return mean, math.sqrt(var)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--system",
        action="append",
        required=True,
        metavar="NAME=DIR",
        help="System to include; repeatable. The first one is the reference.",
    )
    parser.add_argument("--output", type=Path, help="Write the table as JSON.")
    args = parser.parse_args()

    loaded: Dict[str, Dict[int, Dict[str, object]]] = {}
    for spec in args.system:
        name, _, directory = spec.partition("=")
        loaded[name] = load(Path(directory))

    # A staged run leaves some systems with fewer draws; compare the draws they
    # all have rather than refusing to report, so partial results are usable.
    shared = sorted(set.intersection(*(set(runs) for runs in loaded.values())))
    if not shared:
        raise SystemExit(f"No draw index common to all systems: "
                         f"{ {n: sorted(r) for n, r in loaded.items()} }")
    skipped = {n: sorted(set(r) - set(shared)) for n, r in loaded.items()}
    for name, extra in skipped.items():
        if extra:
            print(f"note: {name} also has draws {extra}, not shown "
                  f"(another system lacks them)")

    systems: Dict[str, List[Dict[str, object]]] = {
        name: [runs[i] for i in shared] for name, runs in loaded.items()
    }

    forget_sets = {
        name: [tuple(r["forget_speakers"]) for r in runs] for name, runs in systems.items()
    }
    reference = next(iter(forget_sets.values()))
    for name, sets in forget_sets.items():
        if sets != reference:
            raise SystemExit(f"{name} was scored on different forget sets")

    n_draws = len(shared)
    width = max(16, max(len(n) for n in systems) + 2)
    aggregate: Dict[str, Dict[str, Dict[str, object]]] = {}

    for stratum in STRATA:
        aggregate[stratum] = {}
        header = f"{stratum + '  (' + str(n_draws) + ' draws)':<26}" + "".join(
            f"{name:>{width}}" for name in systems
        )
        print("=" * len(header))
        print(header)
        print("-" * len(header))
        for metric in METRICS:
            aggregate[stratum][metric] = {}
            row = f"{metric + ' ' + DIRECTION[metric]:<26}"
            for name, runs in systems.items():
                m, s = mean_std([section(r, stratum)[metric] for r in runs])
                aggregate[stratum][metric][name] = {"mean": m, "std": s}
                cell = "n/a" if m is None else f"{m * 100:.2f} +/-{s * 100:.2f}"
                row += f"{cell:>{width}}"
            print(row)
        print()

    print("v = lower is better, ^ = higher is better. Micro-averaged per draw,")
    print("then mean +/- std over draws. All systems scored on identical forget sets.")

    if args.output:
        args.output.write_text(
            json.dumps({"num_draws": n_draws, "strata": aggregate}, indent=2),
            encoding="utf-8",
        )
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
