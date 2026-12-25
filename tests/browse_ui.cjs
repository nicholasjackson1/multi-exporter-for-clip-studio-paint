const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { makeDocument } = require('./fake_dom.cjs');
const source = fs.readFileSync(path.join(__dirname, '..', 'web_app.py'), 'utf8').match(/<script>([\s\S]*?)<\/script>/)[1];

function page(startupFailure = false) {
  const document = makeDocument();
  const node = (id) => document.getElementById(id);
  let ready;
  const context = vm.createContext({ document,
    window: { addEventListener(type, handler) { if (type === 'DOMContentLoaded') ready = handler; } },
    Event: class { constructor(type, options) { this.type = type; Object.assign(this, options); } },
  });
  vm.runInContext(source, context);
  context.failure = startupFailure;
  vm.runInContext(`renderFormatChecks = () => {}; resetProgress = () => {}; syncDpiControl = () => {};
    loadPresets = () => failure ? Promise.reject(new Error('preset request failed')) : new Promise(() => {});`, context);
  ready(); // Actual page initialization: Browse must bind before a startup await.
  return { context, node };
}

(async () => {
  for (const failure of [false, true]) {
    const { context, node } = page(failure);
    const requests = [];
    context.fetch = async (url, options) => {
      const payload = JSON.parse(options.body);
      requests.push([url, payload]);
      return { ok: true, json: async () => payload.kind === 'file'
        ? { paths: ['C:\\controlled\\one.clip', 'C:\\controlled\\two.clip'], canceled: false }
        : { path: url.endsWith('input') ? 'C:\\controlled\\input' : 'C:\\controlled\\output', canceled: false } };
    };
    await node('browse_input_file').handlers.click();
    assert.equal(node('input_path').value, 'C:\\controlled\\one.clip\nC:\\controlled\\two.clip');
    await node('browse_input_folder').handlers.click();
    assert.equal(node('input_path').value, 'C:\\controlled\\input');
    await node('browse_output_folder').handlers.click();
    assert.equal(node('output_path').value, 'C:\\controlled\\output');
    assert.deepEqual(requests, [['/api/browse/input', { kind: 'file', multiple: true }],
      ['/api/browse/input', { kind: 'folder', multiple: false }],
      ['/api/browse/output', { kind: 'folder', multiple: false }]]);
    assert.equal(node('input_path').events[0].type, 'input');
    assert.equal(node('input_path').events[0].bubbles, true);
    context.fetch = async () => ({ ok: true, json: async () => ({ canceled: true, path: '', paths: [] }) });
    await node('browse_input_file').handlers.click();
    assert.equal(node('input_path').value, 'C:\\controlled\\input');
    assert.match(node('browse_feedback').textContent, /canceled/i);
    context.fetch = async () => { throw new Error('connection unavailable'); };
    await node('browse_output_folder').handlers.click();
    assert.match(node('browse_feedback').textContent, /connection unavailable/);
    assert.equal(node('browse_output_folder').disabled, false);
    context.fetch = async () => ({ ok: false, json: async () => ({ error: 'native picker failed' }) });
    await node('browse_input_folder').handlers.click();
    assert.match(node('browse_feedback').textContent, /native picker failed/);
  }
  const { context, node } = page();
  let finish, calls = 0;
  context.fetch = () => { calls++; return new Promise((resolve) => { finish = resolve; }); };
  const pending = node('browse_input_file').handlers.click();
  assert.equal(node('browse_input_folder').disabled, true);
  assert.match(node('browse_feedback').textContent, /Opening file picker/);
  await node('browse_output_folder').handlers.click();
  assert.equal(calls, 1, 'duplicate clicks must not open another native picker');
  finish({ ok: true, json: async () => ({ canceled: true }) });
  await pending;
  assert.equal(node('browse_input_folder').disabled, false);
  console.log('Browse binding survives failed/hung startup; selection, cancel, errors and duplicate clicks passed.');
})().catch((error) => { console.error(error); process.exitCode = 1; });
