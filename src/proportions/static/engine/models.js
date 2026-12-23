// Download (once), cache and load the three ONNX models.

import * as ort from "../vendor/ort/ort.all.min.mjs";

ort.env.wasm.wasmPaths = new URL("../vendor/ort/", import.meta.url).href;
ort.env.logLevel = "error";

const MODELS_URL = new URL("../models/", import.meta.url);
const CACHE_NAME = "proportions-models";
const DET_SIZE = 640;
export const POSE_SIZE = [288, 384]; // width, height

// Browsers refuse very large single entries in cache storage, so each model
// is stored in parts, with an index entry written last.
const PART_BYTES = 64 * 1024 * 1024;

async function openCache() {
  // Cache storage needs a secure context (HTTPS or localhost).
  try { return typeof caches === "undefined" ? null : await caches.open(CACHE_NAME); } catch { return null; }
}

async function store(cache, key, data) {
  const parts = Math.ceil(data.length / PART_BYTES);
  for (let i = 0; i < parts; i++) {
    await cache.put(`${key}&part=${i}`, new Response(data.subarray(i * PART_BYTES, (i + 1) * PART_BYTES)));
  }
  await cache.put(`${key}&parts`, new Response(JSON.stringify({ parts })));
}

async function readStored(cache, key, bytes) {
  const index = await cache.match(`${key}&parts`);
  if (!index) return null;
  const { parts } = await index.json();
  const data = new Uint8Array(bytes);
  let offset = 0;
  for (let i = 0; i < parts; i++) {
    const part = await cache.match(`${key}&part=${i}`);
    if (!part) return null;
    const chunk = new Uint8Array(await part.arrayBuffer());
    if (offset + chunk.length > bytes) return null;
    data.set(chunk, offset); offset += chunk.length;
  }
  return offset === bytes ? data : null;
}

async function download(url, bytes, onChunk) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`The model files could not be downloaded (${response.status}).`);
  const data = new Uint8Array(bytes);
  let offset = 0;
  const reader = response.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (offset + value.length > bytes) throw new Error("A model file has an unexpected size. Reload the page to try again.");
    data.set(value, offset); offset += value.length; onChunk(value.length);
  }
  if (offset !== bytes) throw new Error("A model file was downloaded incompletely. Reload the page to try again.");
  return data;
}

export async function loadModels({ backend, onStatus }) {
  const manifest = await (await fetch(new URL("manifest.json", MODELS_URL), { cache: "no-cache" })).json();
  const names = Object.keys(manifest.models);
  const sizeOf = (name) => manifest.models[name].bytes;
  const keyOf = (name) => new URL(`${manifest.models[name].file}?v=${manifest.version}`, MODELS_URL).href;
  const cache = await openCache();

  // Drop models of an earlier version.
  if (cache) {
    const wanted = names.map(keyOf);
    for (const request of await cache.keys()) {
      if (!wanted.some((key) => request.url.startsWith(key))) await cache.delete(request);
    }
  }

  const total = names.reduce((s, n) => s + sizeOf(n), 0);
  let loaded = 0;
  const inMemory = {}; // models that could not be stored: kept for this visit only
  for (const name of names) {
    if (cache && (await cache.match(`${keyOf(name)}&parts`))) { loaded += sizeOf(name); continue; }
    onStatus({ stage: "download", loaded, total });
    const data = await download(keyOf(name), sizeOf(name), (n) => { loaded += n; onStatus({ stage: "download", loaded, total }); });
    try {
      await store(cache, keyOf(name), data);
    } catch {
      inMemory[name] = data;
    }
  }
  const bytesOf = async (name) => inMemory[name]
    ?? (cache && (await readStored(cache, keyOf(name), sizeOf(name))))
    ?? download(keyOf(name), sizeOf(name), () => {});

  const hasWebGpu = typeof navigator !== "undefined" && "gpu" in navigator && (await navigator.gpu.requestAdapter().catch(() => null)) !== null;
  const candidates = backend === "wasm" ? ["wasm"] : backend === "webgpu" ? ["webgpu"] : hasWebGpu ? ["webgpu", "wasm"] : ["wasm"];
  let lastError = null;
  for (const candidate of candidates) {
    onStatus({ stage: "prepare", backend: candidate });
    const sessions = {};
    try {
      for (const name of names) {
        sessions[name] = await ort.InferenceSession.create(await bytesOf(name), { executionProviders: [candidate], logSeverityLevel: 3 });
      }
      const models = new Models(sessions, candidate);
      await models.warmUp();
      return models;
    } catch (err) {
      lastError = err;
      for (const s of Object.values(sessions)) await s.release().catch(() => {});
    }
  }
  throw new Error(`The models could not be started in this browser: ${lastError?.message || lastError}`);
}

export class Models {
  constructor(sessions, backend) {
    this.sessions = sessions;
    this.backend = backend;
  }

  async run(name, tensor, width, height) {
    const session = this.sessions[name];
    const input = new ort.Tensor("float32", tensor, [1, 3, height, width]);
    const result = await session.run({ [session.inputNames[0]]: input });
    return session.outputNames.map((n) => ({ data: result[n].data, dims: result[n].dims }));
  }

  detect(tensor) { return this.run("det", tensor, DET_SIZE, DET_SIZE); }
  wholebody(tensor) { return this.run("wholebody", tensor, ...POSE_SIZE); }
  body(tensor) { return this.run("body", tensor, ...POSE_SIZE); }

  // The first run compiles the models, which would otherwise delay the first image.
  async warmUp() {
    await this.detect(new Float32Array(3 * DET_SIZE * DET_SIZE).fill(114));
    const crop = new Float32Array(3 * POSE_SIZE[0] * POSE_SIZE[1]);
    await this.wholebody(crop);
    await this.body(crop);
  }
}
