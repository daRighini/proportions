// The browser implementation must reproduce what the Python package computes.
// Inputs and expected results come from tests/fixtures/parity.json
// (scripts/build_parity_fixture.py).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { compareItems, personPayload } from "../../src/proportions/static/engine/analyze.js";
import { Reference } from "../../src/proportions/static/engine/scoring.js";
import { cropInput, decodeKeypoints, detBoxes, detInput, selectPersons } from "../../src/proportions/static/engine/vision.js";

const read = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url)));
const fixture = read("../fixtures/parity.json");
const reference = new Reference(read("../../src/proportions/data/reference.json"));
const spec = fixture.spec;

// Results are rounded for display, so a last-digit difference in floating
// point may move a value by one rounding step.
const TOLERANCE = {
  score: 1, z: 0.011, deviation: 0.0011, percentile: 0.002, det_score: 0.0011,
  median: 1.1e-4, low: 1.1e-4, high: 1.1e-4, value: 1.1e-4,
  px: 0.11, lines: 0.11, bbox: 0.11, skeleton: 0.11, yaw_deg: 0.11,
};

function assertClose(actual, expected, path = "", key = "") {
  if (typeof expected === "number") {
    assert.equal(typeof actual, "number", `${path}: expected a number, got ${JSON.stringify(actual)}`);
    const tol = TOLERANCE[key] ?? 1e-6 * Math.max(1, Math.abs(expected));
    assert.ok(Math.abs(actual - expected) <= tol, `${path}: ${actual} differs from ${expected}`);
  } else if (Array.isArray(expected)) {
    assert.ok(Array.isArray(actual) && actual.length === expected.length, `${path}: array length ${actual?.length} vs ${expected.length}`);
    expected.forEach((e, i) => assertClose(actual[i], e, `${path}[${i}]`, key));
  } else if (expected !== null && typeof expected === "object") {
    assert.deepEqual(Object.keys(actual ?? {}).sort(), Object.keys(expected).sort(), `${path}: keys differ`);
    for (const k of Object.keys(expected)) assertClose(actual[k], expected[k], `${path}.${k}`, k);
  } else {
    assert.equal(actual, expected, path);
  }
}

for (const c of fixture.cases) {
  test(`person: ${c.name}`, () => {
    assertClose(personPayload(0, c.pose, c.image_size, reference, spec, c.inv), c.expected, c.name);
  });
}

test("comparison on shared ratios", () => {
  assertClose(compareItems(fixture.compare.items, reference, spec), fixture.compare.expected, "compare");
});

// --- image and tensor steps -----------------------------------------------------
// Same deterministic image as test_image() in scripts/build_parity_fixture.py.
function testImage(width, height) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      for (let c = 0; c < 3; c++) {
        const t = (x * 3 + y * 2 + c * 40) % 510;
        data[(y * width + x) * 4 + c] = t <= 255 ? t : 510 - t;
      }
      data[(y * width + x) * 4 + 3] = 255;
    }
  }
  return { data, width, height };
}

// OpenCV resamples in fixed point, so single values may differ by a grey level.
function assertTensor(tensor, expected, maxDiff, label) {
  assert.equal(tensor.length, expected.length, `${label}: tensor length`);
  let worst = 0, sum = 0;
  expected.index.forEach((i, n) => { const d = Math.abs(tensor[i] - expected.values[n]); worst = Math.max(worst, d); sum += d; });
  assert.ok(worst <= maxDiff, `${label}: largest difference ${worst}`);
  assert.ok(sum / expected.index.length <= maxDiff / 10, `${label}: mean difference ${sum / expected.index.length}`);
  const mean = tensor.reduce((s, v) => s + v, 0) / tensor.length;
  assert.ok(Math.abs(mean - expected.mean) <= maxDiff / 20, `${label}: mean ${mean} vs ${expected.mean}`);
}

for (const c of fixture.vision.det_input) {
  test(`detector input ${c.size.join("x")}`, () => {
    const { tensor, ratio } = detInput(testImage(...c.size));
    assert.ok(Math.abs(ratio - c.ratio) < 1e-9);
    assertTensor(tensor, c.tensor, 1.01, "detector input");
  });
}

for (const c of fixture.vision.crop_input) {
  test(`pose input ${c.size.join("x")} box ${c.bbox.join(",")}`, () => {
    const { tensor, center, scale } = cropInput(testImage(...c.size), c.bbox, 288, 384);
    assertClose(center, c.center, "center");
    assertClose(scale, c.scale, "scale");
    assertTensor(tensor, c.tensor, 1.01 / 57, "pose input"); // one grey level after normalisation
  });
}

test("keypoint decoding, 2D and 3D", () => {
  const d = fixture.vision.decode;
  const outputs = d.outputs.map((o) => ({ dims: o.dims, data: Float32Array.from(o.data) }));
  const close = (a, e, label) => assertClose(JSON.parse(JSON.stringify(a)), e, label, "px");
  const two = decodeKeypoints(outputs.slice(0, 2), d.center, d.scale, 288, 384);
  close(two.xy, d.two_d.xy, "2D xy"); close(two.score, d.two_d.score, "2D score");
  assert.equal(two.z, null);
  const three = decodeKeypoints(outputs, d.center, d.scale, 288, 384);
  close(three.xy, d.three_d.xy, "3D xy"); close(three.score, d.three_d.score, "3D score"); close(three.z, d.three_d.z, "3D z");
});

test("detections to person boxes", () => {
  const d = fixture.vision.detections;
  const all = detBoxes(Float32Array.from(d.dets), d.ratio, d.width, d.height);
  assertClose(all.map((x) => x.box), d.boxes, "boxes", "px");
  assertClose(all.map((x) => x.score), d.scores, "scores", "px");
  const kept = selectPersons(all, d.threshold, d.max_persons);
  assertClose(kept.map((x) => x.box), d.kept_boxes, "kept boxes", "px");
  assertClose(kept.map((x) => x.score), d.kept_scores, "kept scores", "px");
});
