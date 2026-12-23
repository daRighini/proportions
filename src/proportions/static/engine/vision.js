// Image-to-tensor and tensor-to-keypoint steps around the models. These mirror
// what rtmlib and OpenCV do on the Python side: channels are fed in BGR order
// and resampling is plain bilinear, so both implementations see the same input.
//
// An image is { data: RGBA bytes, width, height }.

const POSE_MEAN = [123.675, 116.28, 103.53];
const POSE_STD = [58.395, 57.12, 57.375];
const BBOX_PADDING = 1.25;
const SIMCC_SPLIT = 2;
export const Z_RANGE = 2.1744869;

// Letterbox for the detector: resize to fit `size`, pad with grey, top-left aligned.
export function detInput(img, size = 640) {
  const { data, width: w, height: h } = img;
  const plane = size * size;
  const tensor = new Float32Array(3 * plane).fill(114);
  let ratio = 1, rw = w, rh = h;
  if (w !== size || h !== size) {
    ratio = Math.min(size / h, size / w);
    rw = Math.max(1, Math.trunc(w * ratio)); rh = Math.max(1, Math.trunc(h * ratio));
  }
  // OpenCV's bilinear resize of 8-bit images works in fixed point (11-bit
  // weights, truncating); the same arithmetic is used here so that the
  // detector sees identical pixels.
  const weights = (nDst, nSrc) => {
    const i0 = new Int32Array(nDst), i1 = new Int32Array(nDst), w0 = new Int32Array(nDst), w1 = new Int32Array(nDst);
    for (let d = 0; d < nDst; d++) {
      const f = Math.fround((d + 0.5) * (nSrc / nDst) - 0.5);
      let i = Math.floor(f), t = Math.fround(f - i);
      if (i < 0) { i = 0; t = 0; }
      if (i >= nSrc - 1) { i = nSrc - 1; t = 0; }
      i0[d] = i; i1[d] = Math.min(i + 1, nSrc - 1);
      w0[d] = Math.round(Math.fround(1 - t) * 2048); w1[d] = Math.round(t * 2048);
    }
    return { i0, i1, w0, w1 };
  };
  const X = weights(rw, w), Y = weights(rh, h);
  for (let y = 0; y < rh; y++) {
    const r0 = Y.i0[y] * w * 4, r1 = Y.i1[y] * w * 4, b0 = Y.w0[y], b1 = Y.w1[y], row = y * size;
    for (let x = 0; x < rw; x++) {
      const c0 = X.i0[x] * 4, c1 = X.i1[x] * 4, a0 = X.w0[x], a1 = X.w1[x];
      for (let ch = 0; ch < 3; ch++) {
        const s = 2 - ch; // BGR plane order from RGBA bytes
        const top = data[r0 + c0 + s] * a0 + data[r0 + c1 + s] * a1;
        const bottom = data[r1 + c0 + s] * a0 + data[r1 + c1 + s] * a1;
        tensor[ch * plane + row + x] = (((b0 * (top >> 4)) >> 16) + ((b1 * (bottom >> 4)) >> 16) + 2) >> 2;
      }
    }
  }
  return { tensor, ratio };
}

// Detector output rows (x1, y1, x2, y2, score) to boxes in image coordinates,
// highest score first.
export function detBoxes(dets, ratio, width, height) {
  const out = [];
  for (let i = 0; i + 4 < dets.length; i += 5) {
    out.push({
      box: [
        Math.min(Math.max(dets[i] / ratio, 0), width - 1), Math.min(Math.max(dets[i + 1] / ratio, 0), height - 1),
        Math.min(Math.max(dets[i + 2] / ratio, 0), width - 1), Math.min(Math.max(dets[i + 3] / ratio, 0), height - 1),
      ],
      score: dets[i + 4],
    });
  }
  return out.sort((a, b) => b.score - a.score);
}

// Confident detections, largest person first.
export function selectPersons(detections, scoreThreshold, maxPersons) {
  const area = (d) => (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]);
  return detections.filter((d) => d.score >= scoreThreshold).sort((a, b) => area(b) - area(a)).slice(0, maxPersons);
}

// Crop around a person box for the pose models: the padded box is fitted to the
// model's aspect ratio and resampled to inW x inH, then normalised.
export function cropInput(img, bbox, inW, inH) {
  const { data, width: w, height: h } = img;
  const center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2];
  let sw = (bbox[2] - bbox[0]) * BBOX_PADDING, sh = (bbox[3] - bbox[1]) * BBOX_PADDING;
  const aspect = inW / inH;
  if (sw > sh * aspect) sh = sw / aspect; else sw = sh * aspect;
  const k = sw / inW; // source pixels per output pixel

  const plane = inW * inH;
  const tensor = new Float32Array(3 * plane);
  const px = (x, y, s) => (x >= 0 && y >= 0 && x < w && y < h ? data[(y * w + x) * 4 + s] : 0);
  for (let dy = 0; dy < inH; dy++) {
    const fy = (dy - inH / 2) * k + center[1];
    const y0 = Math.floor(fy), wy = fy - y0;
    for (let dx = 0; dx < inW; dx++) {
      const fx = (dx - inW / 2) * k + center[0];
      const x0 = Math.floor(fx), wx = fx - x0;
      for (let ch = 0; ch < 3; ch++) {
        const s = 2 - ch;
        const top = px(x0, y0, s) * (1 - wx) + px(x0 + 1, y0, s) * wx;
        const bottom = px(x0, y0 + 1, s) * (1 - wx) + px(x0 + 1, y0 + 1, s) * wx;
        tensor[ch * plane + dy * inW + dx] = (Math.round(top * (1 - wy) + bottom * wy) - POSE_MEAN[ch]) / POSE_STD[ch];
      }
    }
  }
  return { tensor, center, scale: [sw, sh] };
}

function rowMaxima({ data, dims }) {
  const k = dims[dims.length - 2], n = dims[dims.length - 1];
  const loc = new Array(k), val = new Array(k);
  for (let j = 0; j < k; j++) {
    let best = 0, bestVal = data[j * n];
    for (let i = 1; i < n; i++) { const v = data[j * n + i]; if (v > bestVal) { bestVal = v; best = i; } }
    loc[j] = best; val[j] = bestVal;
  }
  return { loc, val };
}

// Model outputs (per-axis classification vectors) to keypoints in image
// coordinates. With three outputs the third axis is depth.
export function decodeKeypoints(outputs, center, scale, inW, inH) {
  const x = rowMaxima(outputs[0]), y = rowMaxima(outputs[1]);
  const depth = outputs.length > 2 ? rowMaxima(outputs[2]) : null;
  const count = x.loc.length;
  const xy = new Array(count), score = new Array(count), z = depth ? new Array(count) : null;
  for (let j = 0; j < count; j++) {
    // The 2D and 3D models combine the two axis confidences differently.
    score[j] = depth ? Math.min(x.val[j], y.val[j]) : 0.5 * (x.val[j] + y.val[j]);
    const valid = score[j] > 0;
    const lx = valid ? x.loc[j] : -1, ly = valid ? y.loc[j] : -1;
    xy[j] = [
      (lx / SIMCC_SPLIT / inW) * scale[0] + center[0] - scale[0] / 2,
      (ly / SIMCC_SPLIT / inH) * scale[1] + center[1] - scale[1] / 2,
    ];
    if (depth) z[j] = ((valid ? depth.loc[j] : -1) / SIMCC_SPLIT / (inH / 2) - 1) * Z_RANGE;
  }
  return { xy, score, z };
}
