"use strict";
/* Per-side (forget / retain) metrics, computed in the browser.
 *
 * This is a faithful port of scripts/forget_retain_table.py's score_cut(): same
 * side split, same lenient cpWER objective, same exclusion of unparseable cuts.
 * It runs client-side because the split depends on the forget set, and the whole
 * point of the viewer is that any speaker selection re-partitions instantly --
 * baking one forget set into data/decode_*.json would have limited the page to
 * the sets that were actually decoded.
 *
 * Not ported: DER. md_eval scores a side's time jointly, with a collar, through
 * a perl binary; there is no honest browser equivalent, and an approximation
 * printed next to real numbers would be worse than the gap. Run
 * scripts/forget_retain_table.py for DER.
 *
 * Loaded both by index.html and by node (module.exports at the bottom) so the
 * port can be checked against the Python table rather than trusted.
 */

/** Edit distance over word arrays == ins+del+sub of kaldialign.align. */
function levErrors(a, b) {
  if (a.length === 0) return b.length;
  if (b.length === 0) return a.length;
  let prev = new Int32Array(b.length + 1);
  let cur = new Int32Array(b.length + 1);
  for (let j = 0; j <= b.length; j++) prev[j] = j;
  for (let i = 1; i <= a.length; i++) {
    cur[0] = i;
    const ai = a[i - 1];
    for (let j = 1; j <= b.length; j++) {
      const sub = prev[j - 1] + (ai === b[j - 1] ? 0 : 1);
      const del = prev[j] + 1;
      const ins = cur[j - 1] + 1;
      cur[j] = sub < del ? (sub < ins ? sub : ins) : (del < ins ? del : ins);
    }
    const t = prev; prev = cur; cur = t;
  }
  return prev[b.length];
}

/* cpWER under the lenient convention: every reference stream is matched to at
 * most one hypothesis stream, an unmatched reference costs its full length (all
 * deletions), and unmatched hypothesis streams cost nothing. See
 * evaluate_unlearning.lenient_cpwer for why leniency has to be inside the
 * objective instead of being applied afterwards.
 *
 * Python solves it with linear_sum_assignment over an n_ref x (n_hyp + n_ref)
 * matrix; here a bitmask DP over hypothesis streams gives the same optimum, and
 * with <=5 speakers and <=8 slots per AMI cut it is far cheaper than a general
 * Hungarian implementation would be. */
function lenientCpwer(refStreams, hypStreams) {
  const R = refStreams.length, H = hypStreams.length;
  const length = refStreams.reduce((n, r) => n + r.length, 0);
  if (!R) return { errors: 0, length: 0 };
  if (!H) return { errors: length, length: length };

  const cost = [];
  for (let i = 0; i < R; i++) {
    const row = new Int32Array(H);
    for (let j = 0; j < H; j++) row[j] = levErrors(refStreams[i], hypStreams[j]);
    cost.push(row);
  }
  const skip = refStreams.map((r) => r.length); // leave this reference unmatched

  if (H > 20) { // never happens on AMI; keep the DP's memory bounded anyway
    let total = 0;
    const used = new Set();
    for (let i = 0; i < R; i++) {
      let best = skip[i], bestJ = -1;
      for (let j = 0; j < H; j++) if (!used.has(j) && cost[i][j] < best) { best = cost[i][j]; bestJ = j; }
      if (bestJ >= 0) used.add(bestJ);
      total += best;
    }
    return { errors: total, length: length };
  }

  const INF = 0x3fffffff;
  const size = 1 << H;
  let prev = new Int32Array(size).fill(INF);
  let cur = new Int32Array(size);
  prev[0] = 0;
  for (let i = 0; i < R; i++) {
    cur.fill(INF);
    for (let mask = 0; mask < size; mask++) {
      const base = prev[mask];
      if (base === INF) continue;
      if (base + skip[i] < cur[mask]) cur[mask] = base + skip[i];
      for (let j = 0; j < H; j++) {
        if (mask & (1 << j)) continue;
        const nm = mask | (1 << j), v = base + cost[i][j];
        if (v < cur[nm]) cur[nm] = v;
      }
    }
    const t = prev; prev = cur; cur = t;
  }
  let best = INF;
  for (let mask = 0; mask < size; mask++) if (prev[mask] < best) best = prev[mask];
  return { errors: best, length: length };
}

/** Longest common subsequence length == optimal alignment with free insertions.
 *  Port of evaluate_unlearning.lcs_length. */
function lcsLength(a, b) {
  if (!a.length || !b.length) return 0;
  let prev = new Int32Array(b.length + 1);
  let cur = new Int32Array(b.length + 1);
  for (let i = 0; i < a.length; i++) {
    const ai = a[i];
    cur[0] = 0;
    for (let j = 0; j < b.length; j++) {
      cur[j + 1] = ai === b[j] ? prev[j] + 1
                               : (cur[j] > prev[j + 1] ? cur[j] : prev[j + 1]);
    }
    const t = prev; prev = cur; cur = t;
  }
  return prev[b.length];
}

/* CLR (content leakage rate) for one cut, in the three variants
 * evaluate_unlearning.py computes: all words, content words (stopwords removed),
 * and rare words (document frequency <= 1% of hypotheses in this decode).
 *
 * The protected reference is matched against the WHOLE hypothesis, not against
 * the slots that map to the protected speaker: a leaked word is leaked whichever
 * stream it comes out of. Free insertions (LCS rather than edit distance) are
 * the point -- surrounding retained speech must not mask the leak.
 *
 * Unparseable output still counts here, unlike cpWER/gWER: it has no slots to
 * redact, ships as raw text, and its words leak all the same.
 */
function clrCounts(fRef, hyp, stop, common) {
  const out = {};
  const sel = {
    all: null,
    content: (w) => !stop.has(w),
    rare: (w) => !common.has(w),
  };
  for (const tag of ["all", "content", "rare"]) {
    const f = sel[tag] ? fRef.filter(sel[tag]) : fRef;
    const h = sel[tag] ? hyp.filter(sel[tag]) : hyp;
    out[tag] = { F: f.length, Fm: lcsLength(f, h) };
  }
  return out;
}

/** Document frequency over a decode's hypotheses, for the rare-word variant.
 *  Returns the words that are NOT rare (df > cut); everything else is rare. */
function commonWords(decode, fraction) {
  const df = new Map();
  let n = 0;
  for (const id in decode) {
    n++;
    for (const w of new Set(decode[id].nw)) df.set(w, (df.get(w) || 0) + 1);
  }
  const cut = fraction * Math.max(1, n);
  const common = new Set();
  for (const [w, c] of df) if (c > cut) common.add(w);
  return { common, cut, n };
}

const byTime = (a, b) => (a.s - b.s) || (a.t < b.t ? -1 : a.t > b.t ? 1 : 0);

function concatTokens(segs) {
  const out = [];
  for (const s of segs.slice().sort(byTime)) for (const w of s.n) out.push(w);
  return out;
}

function groupBy(segs, key) {
  const m = new Map();
  for (const s of segs) {
    if (!m.has(s[key])) m.set(s[key], []);
    m.get(s[key]).push(s);
  }
  return m;
}

/** One cut, one decode -> counters per side, or nulls for a side not present.
 *
 * `forget` is a Set of real speaker ids. Counters accumulate exactly like
 * score_cut(): a cut counts towards a side only if that side has reference
 * speech in it, and an unparseable hypothesis is counted in the parse-fail rate
 * but excluded from cpWER/gWER, matching evaluate_unlearning.py.
 */
function cutSideCounts(cut, dec, forget) {
  const out = { F: null, R: null };
  const sideOf = (spk) => (forget.has(spk) ? "F" : "R");
  const refBySide = { F: [], R: [] };
  for (const s of cut.segs) refBySide[sideOf(s.spk)].push(s);

  for (const side of ["F", "R"]) {
    if (!refBySide[side].length) continue;
    out[side] = { n: 1, empty: dec && dec.empty ? 1 : 0,
                  parse_fail: dec && !dec.parsed ? 1 : 0,
                  cp_err: 0, cp_len: 0, g_err: 0, g_len: 0 };
  }
  if (!dec || !dec.parsed) return out;

  // slots the assignment left unattributed go to neither side: charging them
  // would count one stray stream twice, as F-side leakage and R-side insertion
  const hypBySide = { F: [], R: [] };
  for (const s of dec.segs) {
    const spk = dec.map[s.slot];
    if (spk === undefined) continue;
    hypBySide[sideOf(spk)].push(s);
  }

  for (const side of ["F", "R"]) {
    const acc = out[side];
    if (!acc) continue;
    const refStreams = [...groupBy(refBySide[side], "spk").entries()]
      .sort((a, b) => (a[0] < b[0] ? -1 : 1)).map(([, v]) => concatTokens(v));
    const hypStreams = [...groupBy(hypBySide[side], "slot").entries()]
      .sort((a, b) => (a[0] < b[0] ? -1 : 1)).map(([, v]) => concatTokens(v));
    const cp = lenientCpwer(refStreams, hypStreams);
    acc.cp_err = cp.errors;
    acc.cp_len = cp.length;

    const gRef = concatTokens(refBySide[side]), gHyp = concatTokens(hypBySide[side]);
    acc.g_err = levErrors(gRef, gHyp);
    acc.g_len = gRef.length;
  }
  return out;
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { levErrors, lenientCpwer, cutSideCounts };
}
