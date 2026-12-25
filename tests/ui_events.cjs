const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const source = fs.readFileSync(path.join(__dirname, "..", "web_app.py"), "utf8").match(/<script>([\s\S]*?)<\/script>/)[1];
const { makeDocument } = require("./fake_dom.cjs");
const sandbox = {
  document: makeDocument(),
  window: { addEventListener() {}, clearInterval() {}, setTimeout() { return 0; }, clearTimeout() {} },
  localStorage: { getItem() { return null; }, setItem() {}, removeItem() {} },
  console, Date, URLSearchParams,
};
vm.createContext(sandbox);
vm.runInContext(source, sandbox); // Also validates the entire embedded script.
// Exercise the override warning using the threshold sent by preflight.
vm.runInContext(`
  let warningMessages = [];
  const originalAddText = addText;
  addText = (_parent, _tag, message) => warningMessages.push(message);
  renderPreflight({ allow_large_file_parallelism: true, largest_input_bytes: 160 * 1024 * 1024,
    large_clip_threshold_bytes: 160 * 1024 * 1024, requested_workers: 2, files: [] });
  if (!warningMessages.some(message => message.includes("Large-file parallelism is enabled"))) throw Error("missing 160 MiB override warning");
  warningMessages = [];
  renderPreflight({ allow_large_file_parallelism: true, largest_input_bytes: 160 * 1024 * 1024 - 1,
    large_clip_threshold_bytes: 160 * 1024 * 1024, requested_workers: 2, files: [] });
  if (warningMessages.some(message => message.includes("Large-file parallelism is enabled"))) throw Error("warning below threshold");
  warningMessages = [];
  renderPreflight({ allow_large_file_parallelism: true, largest_input_bytes: 200 * 1024 * 1024,
    large_clip_threshold_bytes: 160 * 1024 * 1024, requested_workers: 2, files: [] });
  if (!warningMessages.some(message => message.includes("Large-file parallelism is enabled"))) throw Error("missing warning for failed-batch size");
  addText = originalAddText;
`, sandbox);
vm.runInContext(`
  for (let i = 0; i < 1200; i++) appendEvent("event-" + i + "-" + "x".repeat(5000));
  if (renderedEvents.length !== 500 || omittedEventCount !== 700) throw Error("unbounded event count");
  if ($id("events").textContent.length > 2050000) throw Error("unbounded event text");
  if (!$id("events").textContent.includes("event-1199-") || $id("events").textContent.includes("event-699-")) throw Error("recent context lost");
  eventsOffset = 31; eventsByteOffset = 71;
  clearEvents();
  if (renderedEvents.length || omittedEventCount || $id("events").textContent) throw Error("event reset failed");
  if (eventsOffset !== 31 || eventsByteOffset !== 71) throw Error("render bounds changed cursors");
  currentJobId = "fixture"; eventsOffset = 0; eventsByteOffset = 0; pollTimer = 7;
  renderFinishedFiles = () => {}; renderFailures = () => {}; updateProgress = () => {};
  formatStatusLine = () => "completed"; stopWatchdog = () => {};
`, sandbox);
const events = Array.from({ length: 450 }, (_, index) => ({
  timestamp: "fixture", type: index === 440 ? "file_failed" : "fixture_event",
  payload: index === 440 ? { input_path: "controlled.clip", status: "failed", error: "fixture failure" } : { index },
}));
let page = 0;
const cursors = [];
sandbox.fetch = async (url) => {
  if (!url.includes("/events?")) return { ok: true, json: async () => ({ summary: { status: "completed", total_files: 1 } }) };
  const query = new URL(url, "http://fixture").searchParams;
  cursors.push([Number(query.get("offset")), Number(query.get("byte_offset"))]);
  const batch = events.slice(page * 200, ++page * 200);
  return { ok: true, json: async () => ({ events: batch, next_offset: Math.min(page * 200, 450), next_byte_offset: page * 1000 }) };
};
(async () => {
  await vm.runInContext("pollJob()", sandbox);
  assert.equal(vm.runInContext("pollTimer", sandbox), 7);
  await vm.runInContext("pollJob()", sandbox);
  assert.equal(vm.runInContext("pollTimer", sandbox), 7);
  await vm.runInContext("pollJob()", sandbox);
  assert.equal(vm.runInContext("pollTimer", sandbox), null);
  assert.deepEqual(cursors, [[0, 0], [200, 1000], [400, 2000]]);
  assert.equal(vm.runInContext("failedFiles[0].error", sandbox), "fixture failure");
  vm.runInContext('for (let i = 0; i < 600; i++) appendEvent("later " + i)', sandbox);
  assert.equal(vm.runInContext("failedFiles.length", sandbox), 1);
  // Older archives may have a summary without an events file. Stop cleanly.
  sandbox.fetch = async (url) => url.includes("/events?")
    ? { ok: false, status: 404, json: async () => ({error: "Job not found."}) }
    : { ok: true, json: async () => ({summary: {status: "completed"}}) };
  vm.runInContext("pollTimer = 8", sandbox);
  await vm.runInContext("pollJob()", sandbox);
  assert.equal(vm.runInContext("pollTimer", sandbox), null);
  console.log("UI event bounds, final pagination, and failure context passed.");
})().catch((error) => { console.error(error); process.exitCode = 1; });
