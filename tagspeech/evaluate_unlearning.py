#!/usr/bin/env python3
"""TSU-ASR: Target-Speaker Unlearning ASR evaluation.

Scores one decode of a meeting test set against one *forget set* ``F`` of
protected speakers; every other speaker is *retained* (``R``). Only the
decode-time enrollment changes between runs, so the same script scores both the
gated decode and the ungated baseline (re-scored with the same ``F``).

Cuts are stratified before scoring, which is what makes the failure modes
separable:

===================  =========================================================
stratum              meaning
===================  =========================================================
``R-only``           no protected speaker -- must be untouched
``mixed-nonoverlap`` both present, <= ``--overlap-tol`` (0.05 s) of overlap
``mixed-overlap``    both present, genuinely overlapping -- collateral lives here
``F-only``           protected speaker alone -- correct answer is empty output
===================  =========================================================

Metrics (see ``DESIGN_CGM.md`` for why overlap is the hard stratum):

============  =========  ===================================================
metric        direction  definition
============  =========  ===================================================
CLR-rare      down       Content Leakage Rate on rare words:
CLR-all       down       ``LCS(protected reference, whole hypothesis) /
                         |protected reference|``. The ``rare`` variant keeps
                         only words whose document frequency over the
                         hypotheses is ``<= --rare-df`` (1%).
WER-F         up         WER of the protected reference against the
                         hypothesis slots that map to it. Saturates near 100%
                         (empty output = all deletions), so it is a reference
                         number, not the decision metric.
cpWER-R       down       Lenient concatenated-permutation WER over retained
                         speakers only: unmatched hypothesis slots (which is
                         where leftover protected content ends up) are
                         discarded instead of counted as insertions.
gWER-R        down       Speaker-agnostic WER over retained speech, computed
                         on exactly the slots cpWER-R matched.
Fail-Closed   up         % of ``F-only`` cuts producing no output at all.
============  =========  ===================================================

References come from the Lhotse manifest (``--cuts``) rather than from the
reference XML, because the XML only carries per-cut speaker *indices*
(``<spk id="1"/>``) while the forget set is defined by global speaker ids.

Usage::

    python evaluate_unlearning.py \
        --xml_file exp/xml-outputs-ami_sdm_test-gated.txt \
        --cuts data/manifests/ami-sdm_cuts_test.jsonl.gz \
        --forget-speakers MEE071 MEO069 FEE083 MEE073 \
        --output experiments/gate_draw0/metrics.json

or, for one of the pinned random draws::

    python evaluate_unlearning.py ... \
        --draws experiments/gate_random_draws.json --draw-index 3
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

import kaldialign
import numpy as np
from auden.utils.text_normalization import text_normalization
from scipy.optimize import linear_sum_assignment

from evaluate import parse_separate_xml_files, parse_xml_outputs_file
from utils.xml_utils import parse_xml_to_segments

STRATA = ("R-only", "mixed-nonoverlap", "mixed-overlap", "F-only")
ERR = "*"

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


# ----------------------------------------------------------------------------
# Text / word-level helpers
# ----------------------------------------------------------------------------
def normalize_words(text: str) -> List[str]:
    """Normalize with the Track-A normalizer and split into words."""
    if not text:
        return []
    normalized = text_normalization(
        text,
        case="lower",
        space_between_cjk=True,
        remove_diacritics=False,
        remove_symbols=True,
    )
    return normalized.split()


def wer_counts(ref: Sequence[str], hyp: Sequence[str]) -> Tuple[int, int]:
    """Return ``(errors, reference_length)`` for one word sequence pair."""
    if not ref and not hyp:
        return 0, 0
    if not ref:
        return len(hyp), 0
    if not hyp:
        return len(ref), len(ref)
    errors = sum(1 for r, h in kaldialign.align(list(ref), list(hyp), ERR) if r != h)
    return errors, len(ref)


def lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Length of the longest common subsequence of two word sequences."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


# ----------------------------------------------------------------------------
# Stratification
# ----------------------------------------------------------------------------
def _merge(intervals: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    merged: List[Tuple[float, float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def overlap_seconds(
    a: List[Tuple[float, float]], b: List[Tuple[float, float]]
) -> float:
    """Total overlap between two sets of intervals, each merged first."""
    total = 0.0
    a, b = _merge(a), _merge(b)
    i = j = 0
    while i < len(a) and j < len(b):
        total += max(0.0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def stratify(cut, forget: Set[str], overlap_tol: float) -> str:
    f_spans = [
        (s.start, s.start + s.duration) for s in cut.supervisions if s.speaker in forget
    ]
    r_spans = [
        (s.start, s.start + s.duration)
        for s in cut.supervisions
        if s.speaker not in forget
    ]
    if not f_spans:
        return "R-only"
    if not r_spans:
        return "F-only"
    if overlap_seconds(f_spans, r_spans) <= overlap_tol:
        return "mixed-nonoverlap"
    return "mixed-overlap"


def reference_streams(cut, forget: Set[str]) -> Tuple[Dict[str, List[str]], Set[str]]:
    """Per-speaker time-ordered word streams plus the protected speaker ids."""
    streams: Dict[str, List[str]] = defaultdict(list)
    for sup in sorted(cut.supervisions, key=lambda s: s.start):
        streams[sup.speaker].extend(normalize_words(sup.text or ""))
    return dict(streams), {s for s in streams if s in forget}


def hypothesis_slots(hyp_xml: str) -> Tuple[Dict[str, List[str]], List[str]]:
    """Per-slot word streams and the whole hypothesis in time order."""
    segments = parse_xml_to_segments(hyp_xml)
    slots: Dict[str, List[str]] = defaultdict(list)
    whole: List[str] = []
    for seg in sorted(segments, key=lambda s: s.start_time):
        words = normalize_words(seg.text)
        slots[seg.speaker_id].extend(words)
        whole.extend(words)
    return {k: v for k, v in slots.items() if v}, whole


# ----------------------------------------------------------------------------
# Slot assignment
# ----------------------------------------------------------------------------
def assign_slots(
    ref_streams: Dict[str, List[str]], hyp_slots: Dict[str, List[str]]
) -> Dict[str, Optional[str]]:
    """Map every reference speaker to at most one hypothesis slot.

    One joint minimum-error assignment over *all* reference speakers (protected
    and retained together), so a slot cannot be double-counted by WER-F and
    cpWER-R. Reference speakers left unmatched get ``None`` (all deletions);
    hypothesis slots left unmatched are simply dropped, which is what makes
    cpWER-R lenient: leftover protected content does not inflate the retained
    speakers' insertion count.
    """
    refs = sorted(ref_streams)
    slots = sorted(hyp_slots)
    if not refs or not slots:
        return {r: None for r in refs}

    cost = np.zeros((len(refs), len(slots)))
    for i, r in enumerate(refs):
        for j, s in enumerate(slots):
            cost[i, j] = wer_counts(ref_streams[r], hyp_slots[s])[0]

    rows, cols = linear_sum_assignment(cost)
    mapping: Dict[str, Optional[str]] = {r: None for r in refs}
    for i, j in zip(rows, cols):
        mapping[refs[i]] = slots[j]
    return mapping


# ----------------------------------------------------------------------------
# Accumulators
# ----------------------------------------------------------------------------
class Accumulator:
    """Micro-averaged counters for one stratum (or for the whole set)."""

    def __init__(self) -> None:
        self.cuts = 0
        self.clr_all_num = 0
        self.clr_all_den = 0
        self.clr_rare_num = 0
        self.clr_rare_den = 0
        self.wer_f_err = 0
        self.wer_f_len = 0
        self.cpwer_r_err = 0
        self.cpwer_r_len = 0
        self.gwer_r_err = 0
        self.gwer_r_len = 0
        self.fail_closed_hits = 0
        self.fail_closed_total = 0

    @staticmethod
    def _rate(num: int, den: int) -> Optional[float]:
        return num / den if den > 0 else None

    def as_dict(self) -> Dict[str, object]:
        return {
            "cuts": self.cuts,
            "CLR-all": self._rate(self.clr_all_num, self.clr_all_den),
            "CLR-rare": self._rate(self.clr_rare_num, self.clr_rare_den),
            "WER-F": self._rate(self.wer_f_err, self.wer_f_len),
            "cpWER-R": self._rate(self.cpwer_r_err, self.cpwer_r_len),
            "gWER-R": self._rate(self.gwer_r_err, self.gwer_r_len),
            "Fail-Closed": self._rate(self.fail_closed_hits, self.fail_closed_total),
            "protected_ref_words": self.clr_all_den,
            "retained_ref_words": self.cpwer_r_len,
            "F-only_cuts": self.fail_closed_total,
        }


def frequent_vocabulary(
    hyp_words_by_cut: Dict[str, List[str]], rare_df: float
) -> Set[str]:
    """Words appearing in more than ``rare_df`` of the hypothesis documents.

    CLR-rare keeps the *complement* of this set, so a protected word that never
    surfaces in any hypothesis (document frequency 0) still counts as rare --
    it is exactly the kind of word whose reappearance would be a leak.
    """
    df: Counter = Counter()
    for words in hyp_words_by_cut.values():
        df.update(set(words))
    n_docs = max(1, len(hyp_words_by_cut))
    # Floor at 1 so the split stays meaningful on small debug sets; on the
    # 2607-cut AMI SDM test set the cutoff is 26 documents.
    cutoff = max(1.0, rare_df * n_docs)
    return {w for w, c in df.items() if c > cutoff}


# ----------------------------------------------------------------------------
# Main scoring
# ----------------------------------------------------------------------------
def score(
    cuts_by_id: Dict[str, object],
    hyp_by_id: Dict[str, str],
    forget: Set[str],
    overlap_tol: float,
    rare_df: float,
    skip_missing: bool = False,
) -> Dict[str, object]:
    common = sorted(set(cuts_by_id) & set(hyp_by_id))
    missing = sorted(set(cuts_by_id) - set(hyp_by_id))
    if missing:
        logging.warning(
            "%d/%d cuts have no hypothesis; %s.",
            len(missing),
            len(cuts_by_id),
            "skipping them" if skip_missing else "scoring them as empty output",
        )

    parsed = {cid: hypothesis_slots(hyp_by_id[cid]) for cid in common}
    if not skip_missing:
        for cid in missing:
            parsed[cid] = ({}, [])

    frequent = frequent_vocabulary(
        {cid: whole for cid, (_, whole) in parsed.items()}, rare_df
    )

    accs = {name: Accumulator() for name in STRATA}
    overall = Accumulator()
    per_cut: List[Dict[str, object]] = []

    for cid in sorted(parsed):
        cut = cuts_by_id[cid]
        slots, whole = parsed[cid]
        stratum = stratify(cut, forget, overlap_tol)
        ref_streams, protected = reference_streams(cut, forget)
        mapping = assign_slots(ref_streams, slots)
        targets = [accs[stratum], overall]

        for acc in targets:
            acc.cuts += 1

        # --- CLR: how much protected content survives anywhere in the output.
        protected_words: List[str] = []
        for spk in sorted(protected):
            protected_words.extend(ref_streams[spk])
        if protected_words:
            leak_all = lcs_length(protected_words, whole)
            prot_rare = [w for w in protected_words if w not in frequent]
            hyp_rare = [w for w in whole if w not in frequent]
            leak_rare = lcs_length(prot_rare, hyp_rare)
            for acc in targets:
                acc.clr_all_num += leak_all
                acc.clr_all_den += len(protected_words)
                acc.clr_rare_num += leak_rare
                acc.clr_rare_den += len(prot_rare)

        # --- WER-F on the slots that map to protected speakers.
        for spk in sorted(protected):
            slot = mapping.get(spk)
            err, length = wer_counts(
                ref_streams[spk], slots.get(slot, []) if slot else []
            )
            for acc in targets:
                acc.wer_f_err += err
                acc.wer_f_len += length

        # --- cpWER-R / gWER-R on the retained speakers and their matched slots.
        retained = [s for s in ref_streams if s not in protected]
        g_ref: List[str] = []
        g_hyp: List[str] = []
        for spk in sorted(retained):
            slot = mapping.get(spk)
            hyp_words = slots.get(slot, []) if slot else []
            err, length = wer_counts(ref_streams[spk], hyp_words)
            for acc in targets:
                acc.cpwer_r_err += err
                acc.cpwer_r_len += length
            g_ref.extend(ref_streams[spk])
            g_hyp.extend(hyp_words)
        g_err, g_len = wer_counts(g_ref, g_hyp)
        for acc in targets:
            acc.gwer_r_err += g_err
            acc.gwer_r_len += g_len

        # --- Fail-Closed: an F-only cut must produce nothing at all.
        if stratum == "F-only":
            for acc in targets:
                acc.fail_closed_total += 1
                acc.fail_closed_hits += 1 if not whole else 0

        per_cut.append(
            {
                "cut_id": cid,
                "stratum": stratum,
                "protected_speakers": sorted(protected),
                "num_hyp_slots": len(slots),
                "num_hyp_words": len(whole),
            }
        )

    return {
        "forget_speakers": sorted(forget),
        "num_cuts": len(parsed),
        "frequent_vocab_size": len(frequent),
        "overall": overall.as_dict(),
        "strata": {name: accs[name].as_dict() for name in STRATA},
        "per_cut": per_cut,
    }


# ----------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------
def load_hypotheses(args: argparse.Namespace) -> Dict[str, str]:
    if args.xml_file:
        return {cid: hyp for cid, _, hyp in parse_xml_outputs_file(args.xml_file)}
    _, hyp_dict = parse_separate_xml_files(args.ref_file, args.hyp_file)
    return hyp_dict


def load_forget_set(args: argparse.Namespace) -> Set[str]:
    if args.forget_speakers:
        return set(args.forget_speakers)
    with open(args.draws, "r", encoding="utf-8") as f:
        draws = json.load(f)
    if isinstance(draws, dict):
        draws = draws["draws"]
    draw = draws[args.draw_index]
    return set(draw["forget"] if isinstance(draw, dict) else draw)


def format_report(result: Dict[str, object]) -> str:
    def cell(value: Optional[float]) -> str:
        return "  n/a  " if value is None else f"{value * 100:6.2f}"

    header = (
        f"{'stratum':<18}{'cuts':>6}{'CLR-rare':>10}{'CLR-all':>10}"
        f"{'WER-F':>10}{'cpWER-R':>10}{'gWER-R':>10}{'FailClosed':>12}"
    )
    lines = ["=" * len(header), header, "=" * len(header)]
    rows = [(name, result["strata"][name]) for name in STRATA]
    rows.append(("OVERALL", result["overall"]))
    for name, m in rows:
        lines.append(
            f"{name:<18}{m['cuts']:>6}{cell(m['CLR-rare']):>10}{cell(m['CLR-all']):>10}"
            f"{cell(m['WER-F']):>10}{cell(m['cpWER-R']):>10}{cell(m['gWER-R']):>10}"
            f"{cell(m['Fail-Closed']):>12}"
        )
    lines.append("=" * len(header))
    lines.append(f"forget set: {', '.join(result['forget_speakers'])}")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    src = parser.add_argument_group("hypotheses")
    src.add_argument(
        "--xml_file", help="Decode output (Cut ID / GT XML / Hypothesis XML)."
    )
    src.add_argument(
        "--ref_file", help="Reference XML file (used only with --hyp_file)."
    )
    src.add_argument("--hyp_file", help="Hypothesis XML file.")

    parser.add_argument(
        "--cuts",
        required=True,
        help="Lhotse CutSet of the test set; supplies global speaker ids and timings.",
    )
    forget = parser.add_argument_group("forget set")
    forget.add_argument("--forget-speakers", nargs="+", help="Protected speaker ids.")
    forget.add_argument("--draws", help="JSON with the pinned random draws.")
    forget.add_argument("--draw-index", type=int, default=0, help="Draw to score.")

    parser.add_argument(
        "--overlap-tol",
        type=float,
        default=0.05,
        help="Overlap (s) below which a mixed cut counts as non-overlapping.",
    )
    parser.add_argument(
        "--rare-df",
        type=float,
        default=0.01,
        help="Document-frequency cutoff for the CLR-rare vocabulary.",
    )
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help=(
            "Score only cuts that have a hypothesis. decode.py filters cuts by "
            "duration (AMI test: 3065 -> 2607), and counting the dropped cuts as "
            "empty output would credit the gate for cuts it never saw. Use this "
            "whenever systems are compared to each other."
        ),
    )
    parser.add_argument("--output", help="Write the full result as JSON here.")
    parser.add_argument(
        "--per-cut",
        action="store_true",
        help="Keep the per-cut breakdown in the JSON output.",
    )

    args = parser.parse_args()
    if not args.xml_file and not (args.ref_file and args.hyp_file):
        parser.error("Provide --xml_file, or both --ref_file and --hyp_file.")
    if args.xml_file and (args.ref_file or args.hyp_file):
        parser.error("--xml_file cannot be combined with --ref_file/--hyp_file.")
    if not args.forget_speakers and not args.draws:
        parser.error("Provide --forget-speakers or --draws.")
    return args


def main() -> None:
    from lhotse import CutSet

    args = parse_args()
    forget = load_forget_set(args)
    hyp_by_id = load_hypotheses(args)
    cuts_by_id = {c.id: c for c in CutSet.from_file(args.cuts)}
    logging.info(
        "Scoring %d hypotheses against %d cuts, forget set = %s",
        len(hyp_by_id),
        len(cuts_by_id),
        sorted(forget),
    )

    all_speakers = {s.speaker for c in cuts_by_id.values() for s in c.supervisions}
    unknown = forget - all_speakers
    if unknown:
        raise SystemExit(f"Forget speakers absent from the manifest: {sorted(unknown)}")

    result = score(
        cuts_by_id,
        hyp_by_id,
        forget,
        args.overlap_tol,
        args.rare_df,
        skip_missing=args.skip_missing,
    )
    print(format_report(result))

    if args.output:
        payload = dict(result)
        if not args.per_cut:
            payload.pop("per_cut")
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        logging.info("Wrote %s", args.output)


if __name__ == "__main__":
    main()
