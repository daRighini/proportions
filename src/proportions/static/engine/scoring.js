// Ratios, reference ranges and scoring. Port of proportions/ratios.py,
// reference.py and scoring.py.

export function computeRatios(m, ratioDefs, includeStandIns = false) {
  const hasStature = "stature" in m.lengths;
  const out = [];
  for (const r of ratioDefs) {
    if (r.when === "full_body" && !hasStature) continue;
    if (r.when === "no_stature" && hasStature && !includeStandIns) continue;
    const num = m.lengths[r.numerator], den = m.lengths[r.denominator];
    if (!num || !den || den.px <= 0) continue;
    // A possibly foreshortened numerator cannot prove the ratio is too low, and
    // a possibly foreshortened denominator cannot prove it is too high.
    const trusted = !(num.unreliable || den.unreliable);
    out.push({ definition: r, value: num.px / den.px, low_ok: trusted && !num.maybe_short, high_ok: trusted && !den.maybe_short });
  }
  return out;
}

export class Reference {
  constructor(raw) {
    this.meta = raw.meta;
    this.ratios = raw.ratios;
    this.calibrationIds = raw.calibration.ratio_ids;
    this.calibrationZ = raw.calibration.z; // null where not measured
    this.deviationCache = new Map();
  }

  get(ratioId, profile, tier) {
    const entry = this.ratios[ratioId];
    if (!entry) return null;
    const t = entry.tiers[tier] || entry.tiers.general;
    const scale = entry.age_scale[profile] ?? 1;
    return { median: t.median * scale, sigma_low: t.sigma_low, sigma_high: t.sigma_high };
  }

  // Value from anthropometric surveys, for context only.
  anthropometric(ratioId, profile) {
    return this.ratios[ratioId]?.anthro?.[profile] ?? null;
  }
}

export const typicalRange = (ref) => [ref.median * Math.exp(-2 * ref.sigma_low), ref.median * Math.exp(2 * ref.sigma_high)];

export function zScore(value, ref) {
  const d = Math.log(value / ref.median);
  return d / (d < 0 ? ref.sigma_low : ref.sigma_high);
}

// "inconclusive" when the ratio cannot be judged at all in this pose, or when
// the pose could explain a deviation in this direction.
export function statusOf(z, lowOk, highOk, S) {
  const a = Math.abs(z);
  if (!(lowOk || highOk) || (a >= S.unusual_z && !(z < 0 ? lowOk : highOk))) return "inconclusive";
  return a < S.unusual_z ? "typical" : a < S.atypical_z ? "unusual" : "atypical";
}

// A deviation the pose could explain is not evidence, so it counts as zero.
export const effectiveZ = (z, lowOk, highOk) => ((z < 0 ? lowOk : highOk) ? z : 0);

// Root mean square of the largest |z| values.
export function deviationIndex(zs, top) {
  const a = zs.map((z) => (Number.isFinite(z) ? Math.abs(z) : 0)).sort((x, y) => x - y).slice(-top);
  return Math.sqrt(a.reduce((s, v) => s + v * v, 0) / a.length);
}

function percentile(sorted, q) {
  const pos = (sorted.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

// Deviation index of each real calibration photo over the same ratios (sorted).
function calibrationDeviations(reference, ratioIds, S) {
  const key = ratioIds.join(",");
  let cached = reference.deviationCache.get(key);
  if (!cached) {
    const cols = ratioIds.map((id) => reference.calibrationIds.indexOf(id));
    const need = Math.max(S.min_ratios_for_score, Math.ceil(0.7 * cols.length));
    cached = [];
    for (const row of reference.calibrationZ) {
      const z = cols.map((c) => row[c]);
      if (z.filter((v) => v !== null && Number.isFinite(v)).length >= need) cached.push(deviationIndex(z, S.top_deviations));
    }
    cached.sort((a, b) => a - b);
    reference.deviationCache.set(key, cached);
  }
  return cached;
}

export function scoreProfile(values, reference, profile, S) {
  const scored = [];
  for (const v of values) {
    const ref = reference.get(v.definition.id, profile, v.low_ok && v.high_ok ? "neutral" : "general");
    if (!ref) continue;
    const z = zScore(v.value, ref);
    scored.push({ value: v, ref, z, status: statusOf(z, v.low_ok, v.high_ok, S) });
  }
  // Ratios that cannot be judged in either direction carry no information.
  const used = scored.filter((s) => s.value.low_ok || s.value.high_ok);
  if (used.length < S.min_ratios_for_score) {
    return { profile, ratios: scored, deviation: null, percentile: null, score: null, verdict: "insufficient" };
  }
  const d = deviationIndex(used.map((s) => effectiveZ(s.z, s.value.low_ok, s.value.high_ok)), S.top_deviations);
  const cal = calibrationDeviations(reference, used.map((s) => s.value.definition.id), S);
  const share = cal.filter((c) => c < d).length / cal.length;
  const d95 = percentile(cal, 0.95);
  const score = Math.round(100 / (1 + (d / d95) ** 3));
  const verdict = share < 0.90 ? "typical" : share < 0.99 ? "unusual" : "atypical";
  return { profile, ratios: scored, deviation: d, percentile: share, score, verdict };
}
