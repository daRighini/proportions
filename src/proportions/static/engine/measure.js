// Named landmarks and body measurements (in pixels) from raw keypoints.
// Port of proportions/measure.py; constants come from data/spec.json.

const DEG = 180 / Math.PI;
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const edgeDistance = (xy, [w, h]) => Math.min(xy[0], xy[1], w - 1 - xy[0], h - 1 - xy[1]);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

export function extractLandmarks(p, imageSize, spec) {
  const K = spec.keypoints, C = spec.measure;
  const margin = C.border_margin * Math.min(imageSize[0], imageSize[1]);
  const inFrame = (xy) => edgeDistance(xy, imageSize) >= margin;
  const lm = {};

  for (const [name, i] of Object.entries(K.body)) {
    const xy = p.h26_xy[i], s = p.h26_score[i];
    lm[name] = { xy, score: s, z: p.wb_z[i], ok: s >= C.min_score_h26 && inFrame(xy) };
  }
  for (const [name, i] of Object.entries(K.h26_extra)) {
    const xy = p.h26_xy[i], s = p.h26_score[i];
    const z = name in K.wb_feet ? p.wb_z[K.wb_feet[name]] : null;
    lm[name] = { xy, score: s, z, ok: s >= C.min_score_h26 && inFrame(xy) };
  }
  for (const [name, i] of Object.entries(K.wb_extra)) {
    const xy = p.wb_xy[i], s = p.wb_score[i];
    lm[name] = { xy, score: s, z: p.wb_z[i], ok: s >= C.min_score_wb && inFrame(xy) };
  }
  for (const [side, start] of Object.entries(K.hand_start)) {
    K.hand_chain.forEach((k, j) => {
      const xy = p.wb_xy[start + k], s = p.wb_score[start + k];
      lm[`${side}_hand_${j}`] = { xy, score: s, z: p.wb_z[start + k], ok: s >= C.min_score_hand && inFrame(xy) };
    });
  }

  // Reject body joints that hug the frame edge or that the second model does
  // not confirm: both are signs of a joint invented for a cut-off limb.
  const sizes = [];
  if (lm.head_top.ok && lm.chin.ok) sizes.push(dist(lm.head_top.xy, lm.chin.xy) * C.stature_per_head);
  if (lm.l_shoulder.ok && lm.r_shoulder.ok) sizes.push(dist(lm.l_shoulder.xy, lm.r_shoulder.xy) * C.stature_per_shoulder);
  const bodyMargin = sizes.length ? C.edge_margin_body * Math.max(...sizes) : margin;
  for (const [name, i] of Object.entries(K.body)) {
    if (i < 5) continue;
    if (edgeDistance(lm[name].xy, imageSize) < bodyMargin || p.wb_score[i] < C.min_score_body_wb) lm[name].ok = false;
  }
  return lm;
}

const measurement = (id, px, lines, tilt = null) => ({ id, px, lines, tilt_deg: tilt, maybe_short: false, unreliable: false });

export function measure(p, imageSize, spec) {
  const C = spec.measure;
  const lm = extractLandmarks(p, imageSize, spec);
  const out = {
    landmarks: lm, lengths: {}, scale: null, yaw_deg: null,
    arms_neutral: null, legs_neutral: null, head_cropped: false, coverage: "partial", notes: [],
  };
  const L = out.lengths;
  const ok = (...names) => names.every((n) => lm[n].ok);
  const mid = (a, b) => [(lm[a].xy[0] + lm[b].xy[0]) / 2, (lm[a].xy[1] + lm[b].xy[1]) / 2];
  const seg = (a, b) => [a[0], a[1], b[0], b[1]];

  // Body size, used to bring the depth estimate to pixel units.
  const torsoOk = ok("l_shoulder", "r_shoulder", "l_hip", "r_hip");
  let midSh, midHip, torso;
  if (torsoOk) {
    midSh = mid("l_shoulder", "r_shoulder"); midHip = mid("l_hip", "r_hip");
    torso = dist(midSh, midHip);
    out.scale = torso / 0.30;
  } else if (ok("l_shoulder", "r_shoulder")) {
    out.scale = dist(lm.l_shoulder.xy, lm.r_shoulder.xy) / 0.20;
  }
  const scale = out.scale;

  const tilt = (a, b, length) => {
    if (scale === null || lm[a].z === null || lm[b].z === null || length <= 0) return null;
    return Math.atan2(Math.abs(lm[a].z - lm[b].z) * C.depth_scale * scale, length) * DEG;
  };
  const add = (id, a, b) => {
    if (!ok(a, b)) return null;
    const length = dist(lm[a].xy, lm[b].xy);
    if (length <= 0) return null;
    return (L[id] = measurement(id, length, [seg(lm[a].xy, lm[b].xy)], tilt(a, b, length)));
  };

  // --- head
  if (ok("head_top", "chin", "nose")) {
    const rel = dist(lm.head_top.xy, lm.chin.xy) / Math.max(dist(lm.head_top.xy, lm.nose.xy), 1e-6);
    if (!(C.chin_nose_range[0] <= rel && rel <= C.chin_nose_range[1])) {
      lm.chin.ok = false;
      out.notes.push("The chin could not be located reliably, so head-based ratios are omitted.");
    }
  }
  const head = add("head_height", "head_top", "chin");
  add("face_width", "face_side_a", "face_side_b");
  if (head !== null && edgeDistance(lm.head_top.xy, imageSize) < C.edge_margin_head * head.px) {
    out.head_cropped = true;
    out.notes.push("The top of the head is at or very near the image edge, so the head may be cropped and "
      + "its height underestimated: the head can be judged too large but not too small.");
  }

  // --- trunk
  const sw = add("shoulder_width", "l_shoulder", "r_shoulder");
  add("hip_width", "l_hip", "r_hip");
  if (sw !== null && sw.tilt_deg !== null) out.yaw_deg = sw.tilt_deg;
  if (torsoOk) L.torso = measurement("torso", torso, [seg(midSh, midHip)]);

  // Distances measured perpendicular to the shoulder line, so that a sideways
  // head tilt or a raised shoulder does not change them much.
  if (ok("l_shoulder", "r_shoulder") && sw !== null) {
    const a = lm.l_shoulder.xy, b = lm.r_shoulder.xy;
    const u = [(b[0] - a[0]) / sw.px, (b[1] - a[1]) / sw.px];
    const perp = (pt) => {
      const t = (pt[0] - a[0]) * u[0] + (pt[1] - a[1]) * u[1];
      const foot = [a[0] + u[0] * t, a[1] + u[1] * t];
      return [dist(pt, foot), foot];
    };
    if (lm.chin.ok) { const [d, foot] = perp(lm.chin.xy); L.neck = measurement("neck", d, [seg(lm.chin.xy, foot)]); }
    if (lm.head_top.ok) { const [d, foot] = perp(lm.head_top.xy); L.head_neck = measurement("head_neck", d, [seg(lm.head_top.xy, foot)]); }
  }

  // --- limbs
  const chainLength = spec.keypoints.hand_chain.length;
  for (const side of ["l", "r"]) {
    add(`upper_arm_${side}`, `${side}_shoulder`, `${side}_elbow`);
    add(`forearm_${side}`, `${side}_elbow`, `${side}_wrist`);
    add(`thigh_${side}`, `${side}_hip`, `${side}_knee`);
    add(`shank_${side}`, `${side}_knee`, `${side}_ankle`);
    add(`foot_height_${side}`, `${side}_ankle`, `${side}_heel`);
    const chain = Array.from({ length: chainLength }, (_, j) => `${side}_hand_${j}`);
    if (ok(...chain)) {
      const pts = chain.map((n) => lm[n].xy);
      let length = 0;
      const lines = [];
      for (let i = 0; i < pts.length - 1; i++) { length += dist(pts[i], pts[i + 1]); lines.push(seg(pts[i], pts[i + 1])); }
      const straight = dist(pts[0], pts[pts.length - 1]);
      // A curled hand has a finger path much longer than its chord.
      if (length > 0 && Math.acos(clamp(straight / length, 0, 1)) * DEG <= C.hand_max_curl_deg) {
        L[`hand_${side}`] = measurement(`hand_${side}`, length, lines);
      }
    }
  }
  for (const name of ["upper_arm", "forearm", "hand", "thigh", "shank", "foot_height"]) combineSides(L, name);

  addChains(L);
  poseDescriptors(out, C);
  out.coverage = "stature" in L ? "full_body" : ("torso" in L && "head_height" in L ? "upper_body" : "partial");
  return out;
}

// Paired limbs: use the longer side, since foreshortening can only shorten.
function combineSides(L, name) {
  const sides = [L[`${name}_l`], L[`${name}_r`]].filter(Boolean);
  if (!sides.length) return;
  const best = sides.reduce((a, b) => (b.px > a.px ? b : a));
  L[name] = measurement(name, best.px, best.lines, best.tilt_deg);
}

// Sums of segments: arm, leg and stature measured along the body.
function addChains(L) {
  const chain = (id, parts) => {
    if (!parts.every((p) => p in L)) return;
    const ms = parts.map((p) => L[p]);
    L[id] = measurement(id, ms.reduce((s, m) => s + m.px, 0), ms.flatMap((m) => m.lines));
  };
  chain("arm", ["upper_arm", "forearm"]);
  chain("leg", ["thigh", "shank", "foot_height"]);
  chain("stature", ["head_neck", "torso", "leg"]);
}

// Classify arms and legs as neutral (hanging along the body) or not, and mark
// the lengths the pose may have foreshortened.
function poseDescriptors(out, C) {
  const lm = out.landmarks, L = out.lengths;
  let axis = [0, 1];
  if ("torso" in L) {
    const [x1, y1, x2, y2] = L.torso.lines[0];
    axis = [(x2 - x1) / L.torso.px, (y2 - y1) / L.torso.px];
  }
  const angle = (a, b) => {
    const v = [lm[b].xy[0] - lm[a].xy[0], lm[b].xy[1] - lm[a].xy[1]];
    return Math.acos(clamp((v[0] * axis[0] + v[1] * axis[1]) / (Math.hypot(v[0], v[1]) + 1e-9), -1, 1)) * DEG;
  };
  const neutral = (segments) => {
    let seen = false, good = true;
    for (const side of ["l", "r"]) {
      for (const [name, [a, b]] of Object.entries(segments)) {
        if (`${name}_${side}` in L) {
          seen = true;
          good = good && angle(`${side}_${a}`, `${side}_${b}`) <= C.neutral_max_deg[name];
        }
      }
    }
    return seen ? good : null;
  };
  out.arms_neutral = neutral({ upper_arm: ["shoulder", "elbow"], forearm: ["elbow", "wrist"] });
  out.legs_neutral = neutral({ thigh: ["hip", "knee"], shank: ["knee", "ankle"] });
  if (out.legs_neutral) {
    const tilts = ["thigh_l", "thigh_r"].filter((k) => k in L && L[k].tilt_deg !== null).map((k) => L[k].tilt_deg);
    if (tilts.length && Math.max(...tilts) > C.max_thigh_tilt_deg) out.legs_neutral = false;
  }

  const short = new Set(["neck"]); // a tucked chin or raised shoulders always shorten it
  if (out.head_cropped) short.add("head_height");
  if (out.arms_neutral === false) ["upper_arm", "forearm", "arm"].forEach((k) => short.add(k));
  if (out.legs_neutral === false) {
    // Not standing upright: the legs, and with them the torso and overall
    // height, may all be foreshortened.
    ["thigh", "shank", "foot_height", "leg", "torso", "head_neck", "stature"].forEach((k) => short.add(k));
  }
  for (const [key, m] of Object.entries(L)) {
    const base = key.endsWith("_l") || key.endsWith("_r") ? key.slice(0, -2) : key;
    m.maybe_short = short.has(base);
  }
  // With flexed hips the hip joints cannot be placed consistently.
  if (out.legs_neutral === false && "hip_width" in L) L.hip_width.unreliable = true;
}
