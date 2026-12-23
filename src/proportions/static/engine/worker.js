// Runs the whole analysis off the main thread so the page stays responsive.

import { buildResult, compareItems } from "./analyze.js";
import { decodeImage } from "./image.js";
import { loadModels } from "./models.js";
import { estimatePoses } from "./pipeline.js";
import { Reference } from "./scoring.js";

const json = async (path) => {
  const response = await fetch(new URL(path, import.meta.url), { cache: "no-cache" });
  if (!response.ok) throw new Error(`${path} could not be loaded (${response.status}).`);
  return response.json();
};

let spec, reference, models;

async function init({ backend }) {
  [spec, reference] = await Promise.all([json("../data/spec.json"), json("../data/reference.json").then((r) => new Reference(r))]);
  models = await loadModels({ backend, onStatus: (status) => postMessage({ event: "status", status }) });
  return { backend: models.backend };
}

async function analyze({ file }) {
  const image = await decodeImage(file, spec.analyze.max_side);
  return buildResult(image, await estimatePoses(image, models, spec.detection), reference, spec);
}

const commands = { init, analyze, compare: async ({ items }) => compareItems(items, reference, spec) };

// One request at a time: the models are not re-entrant.
let queue = Promise.resolve();
onmessage = ({ data: { id, command, payload } }) => {
  queue = queue.then(async () => {
    try {
      postMessage({ id, result: await commands[command](payload) });
    } catch (err) {
      postMessage({ id, error: err?.message || String(err) });
    }
  });
};
