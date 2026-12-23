// Main-thread handle on the analysis worker.

export class Engine {
  constructor({ backend = null, onStatus = () => {} } = {}) {
    this.pending = new Map();
    this.nextId = 1;
    this.worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    this.worker.onmessage = ({ data }) => {
      if (data.event === "status") { onStatus(data.status); return; }
      const { resolve, reject } = this.pending.get(data.id);
      this.pending.delete(data.id);
      if ("error" in data) reject(new Error(data.error)); else resolve(data.result);
    };
    this.worker.onerror = (event) => {
      const error = new Error(event.message || "The analysis could not be started in this browser.");
      for (const { reject } of this.pending.values()) reject(error);
      this.pending.clear();
    };
    // Resolves with { backend } once the models are loaded.
    this.ready = this.call("init", { backend });
    this.ready.catch(() => {});
  }

  call(command, payload) {
    return new Promise((resolve, reject) => {
      const id = this.nextId++;
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ id, command, payload });
    });
  }

  analyze(file) { return this.ready.then(() => this.call("analyze", { file })); }
  compare(items) { return this.ready.then(() => this.call("compare", { items })); }
}
