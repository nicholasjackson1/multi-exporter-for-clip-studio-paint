// Minimal DOM stand-in for the embedded dashboard script tests. Elements keep a
// real child tree so textContent reflects what was rendered.
class FakeClassList {
  constructor(element) { this.element = element; }
  names() { return this.element.className.split(/\s+/).filter(Boolean); }
  write(list) { this.element.className = list.join(" "); }
  add(...tokens) { this.write([...new Set([...this.names(), ...tokens])]); }
  remove(...tokens) { this.write(this.names().filter((name) => !tokens.includes(name))); }
  contains(token) { return this.names().includes(token); }
  toggle(token, force) {
    const on = force === undefined ? !this.contains(token) : Boolean(force);
    if (on) this.add(token); else this.remove(token);
    return on;
  }
}

// Supports the simple selectors the dashboard uses: tag, .class, #id, [attr]
// chains, comma-separated. Parsed once per selector string.
const parsedSelectors = new Map();
function parseSelector(selector) {
  if (!parsedSelectors.has(selector)) {
    parsedSelectors.set(selector, selector.split(",").map((part) => {
      const parts = part.trim().match(/^([a-zA-Z0-9-]*)((?:[.#][\w-]+|\[[^\]]+\])*)$/);
      if (!parts) return null;
      const tokens = (parts[2].match(/[.#][\w-]+|\[[^\]]+\]/g) || []).map((token) => {
        if (token[0] !== "[") return { kind: token[0], value: token.slice(1) };
        const [name, value] = token.slice(1, -1).split("=");
        return { kind: "[", name, value: value === undefined ? undefined : value.replace(/^["']|["']$/g, "") };
      });
      return { tag: parts[1].toUpperCase(), tokens };
    }).filter(Boolean));
  }
  return parsedSelectors.get(selector);
}

function matchesSelector(element, selector) {
  if (!element.tagName) return false;
  return parseSelector(selector).some(({ tag, tokens }) => {
    if (tag && element.tagName !== tag) return false;
    return tokens.every((token) => {
      if (token.kind === ".") return (" " + element.className + " ").includes(" " + token.value + " ");
      if (token.kind === "#") return element.id === token.value;
      if (!(token.name in element.attributes)) return false;
      return token.value === undefined || element.attributes[token.name] === token.value;
    });
  });
}

function findAll(root, selector, firstOnly) {
  const found = [];
  const visit = (node) => {
    for (const child of node.children || []) {
      if (matchesSelector(child, selector)) { found.push(child); if (firstOnly) return true; }
      if (visit(child)) return true;
    }
    return false;
  };
  visit(root);
  return found;
}

// A class keeps per-element cost low: the event tests build over a million nodes.
class FakeElement {
  constructor(tag, id) {
    this.tagName = String(tag).toUpperCase(); this.id = id; this.className = "";
    this.children = []; this.parentNode = null; this._text = "";
    this.attributes = {}; this.dataset = {}; this.style = {}; this.handlers = {}; this.events = [];
    this.value = ""; this.checked = false; this.disabled = false; this.hidden = false; this.title = "";
    this.scrollTop = 0; this.scrollHeight = 10; this.clientHeight = 10;
    this.classList = new FakeClassList(this);
  }
  get textContent() { return this._text + this.children.map((child) => child.textContent).join(""); }
  set textContent(text) { this.children = []; this._text = text == null ? "" : String(text); }
  appendChild(child) {
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this; this.children.push(child); return child;
  }
  append(...nodes) {
    for (const node of nodes) this.appendChild(typeof node === "string" ? makeText(node) : node);
  }
  removeChild(child) {
    this.children = this.children.filter((node) => node !== child); child.parentNode = null; return child;
  }
  remove() { if (this.parentNode) this.parentNode.removeChild(this); }
  replaceChildren(...nodes) { this.children = []; this._text = ""; this.append(...nodes); }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  getAttribute(name) { return name in this.attributes ? this.attributes[name] : null; }
  removeAttribute(name) { delete this.attributes[name]; }
  addEventListener(type, handler) { this.handlers[type] = handler; }
  removeEventListener(type) { delete this.handlers[type]; }
  dispatchEvent(event) { this.events.push(event); return true; }
  querySelectorAll(selector) { return findAll(this, selector, false); }
  querySelector(selector) { return findAll(this, selector, true)[0] || null; }
  matches(selector) { return matchesSelector(this, selector); }
  closest(selector) {
    for (let node = this; node; node = node.parentNode) if (node.matches && node.matches(selector)) return node;
    return null;
  }
  scrollIntoView() {}
  focus() {}
  select() {}
  showModal() { this.open = true; }
  close() { this.open = false; }
}

function makeElement(tag = "div", id = "") {
  return new FakeElement(tag, id);
}

function makeText(text) {
  return { nodeType: 3, textContent: String(text), parentNode: null, children: [] };
}

function makeDocument() {
  const elements = new Map();
  const body = makeElement("body");
  return {
    elements,
    body,
    title: "",
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, makeElement("div", id));
      return elements.get(id);
    },
    createElement: (tag) => makeElement(tag),
    createTextNode: makeText,
    querySelectorAll: (selector) => body.querySelectorAll(selector),
    querySelector: (selector) => body.querySelector(selector),
    execCommand() { return false; },
  };
}

module.exports = { makeDocument, makeElement };
