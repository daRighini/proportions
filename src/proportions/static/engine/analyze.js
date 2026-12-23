// Keypoints in, the result shown by the page out. Port of proportions/analyze.py.

import { measure } from "./measure.js";
import { computeRatios, scoreProfile, typicalRange } from "./scoring.js";

const round = (x, digits) => { const f = 10 ** digits; return Math.round(x * f) / f; };

function profilePayload(ps, reference) {
  const ratios = {};
  for (const s of ps.ratios) {
    const [low, high] = typicalRange(s.ref);
    ratios[s.value.definition.id] = {
      z: round(s.z, 2), status: s.status, median: round(s.ref.median, 4), low: round(low, 4), high: round(high, 4),
      survey: reference.anthropometric(s.value.definition.id, ps.profile),
    };
  }
  return {
    score: ps.score, verdict: ps.verdict,
    percentile: ps.percentile === null ? null : round(ps.percentile, 4),
    deviation: ps.deviation === null ? null : round(ps.deviation, 3),
    ratios,
  };
}

export function scoreAllProfiles(values, reference, spec) {
  const payload = {};
  let best = null, bestDeviation = Infinity;
  for (const { id } of spec.profiles) {
    const ps = scoreProfile(values, reference, id, spec.scoring);
    payload[id] = profilePayload(ps, reference);
    if (ps.deviation !== null && ps.deviation < bestDeviation) { best = id; bestDeviation = ps.deviation; }
  }
  return [payload, best];
}

// `inv` converts coordinates of the (possibly downscaled) analysed image back
// to the original image.
export function personPayload(index, pose, imageSize, reference, spec, inv) {
  const A = spec.analyze;
  const m = measure(pose, imageSize, spec);
  const values = computeRatios(m, spec.ratios);
  const [profiles, best] = scoreAllProfiles(values, reference, spec);

  const notes = [...m.notes];
  const heightPx = (pose.bbox[3] - pose.bbox[1]) * inv;
  if (heightPx < A.small_person_px) {
    notes.push(`The person is small in the image (${heightPx.toFixed(0)} px tall), so measurements are less precise.`);
  }
  if (m.yaw_deg !== null && m.yaw_deg > A.turned_yaw_deg) {
    notes.push("The body appears turned away from the camera; shoulder and hip widths may read narrow.");
  }
  if (m.legs_neutral === false) {
    notes.push("The person is not standing upright with straight legs (sitting, crouching or mid-stride), so "
      + "height, leg and torso lengths may be foreshortened. Only deviations that foreshortening "
      + "cannot explain are reported.");
  }
  if (m.arms_neutral === false) {
    notes.push("The arms are not hanging along the body, so they may be foreshortened: arms can be judged "
      + "too long but not too short.");
  }

  const line = (l) => l.map((v) => round(v * inv, 1));
  const lm = m.landmarks;
  const measurements = {};
  for (const [k, v] of Object.entries(m.lengths)) measurements[k] = { px: round(v.px * inv, 1), lines: v.lines.map(line) };
  return {
    index,
    bbox: pose.bbox.map((v) => round(v * inv, 1)),
    det_score: round(pose.det_score, 3),
    coverage: m.coverage, coverage_text: A.coverage_text[m.coverage],
    pose: { arms_neutral: m.arms_neutral, legs_neutral: m.legs_neutral, yaw_deg: m.yaw_deg === null ? null : round(m.yaw_deg, 1) },
    notes,
    skeleton: A.skeleton.filter(([a, b]) => lm[a].ok && lm[b].ok).map(([a, b]) => line([...lm[a].xy, ...lm[b].xy])),
    measurements,
    ratios: values.map((v) => ({ id: v.definition.id, value: round(v.value, 4), low_ok: v.low_ok, high_ok: v.high_ok })),
    profiles, best_profile: best,
  };
}

export function buildResult(image, poses, reference, spec) {
  const inv = 1 / image.scale;
  const size = [image.width, image.height];
  const persons = poses.map((p, i) => personPayload(i, p, size, reference, spec, inv));
  return {
    image: { width: Math.round(image.width * inv), height: Math.round(image.height * inv) },
    person_detected: persons.length > 0,
    persons,
    default_profile: spec.default_profile,
    thresholds: { unusual: spec.scoring.unusual_z, atypical: spec.scoring.atypical_z },
  };
}

// Re-score several people using only the ratios measured in all of them, so
// that images with different framing are ranked on equal terms.
export function compareItems(items, reference, spec) {
  const defs = new Map(spec.ratios.map((r) => [r.id, r]));
  const known = items.map((item) => item.filter((r) => defs.has(r.id) && Number.isFinite(r.value) && r.value > 0));
  const common = spec.ratios.map((r) => r.id).filter((id) => known.length > 0 && known.every((item) => item.some((r) => r.id === id)));
  const results = known.map((item) => {
    const values = item.filter((r) => common.includes(r.id))
      .map((r) => ({ definition: defs.get(r.id), value: r.value, low_ok: r.low_ok ?? true, high_ok: r.high_ok ?? true }));
    const [profiles] = scoreAllProfiles(values, reference, spec);
    return Object.fromEntries(Object.entries(profiles).map(([p, v]) => [p, { score: v.score, verdict: v.verdict, percentile: v.percentile }]));
  });
  return { common, results };
}
