/* Offline state regression: uncertain predictions require selection AND confirmation.
 * Run with: node tests/test_photo_candidates.cjs
 * No network, image upload, model or browser dependency is used here.
 */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

class Element {
  constructor(tag = 'div') {
    this.tagName = tag; this.children = []; this.dataset = {}; this.handlers = {};
    this.value = ''; this.checked = false; this.hidden = false; this.selectedOptions = [];
  }
  append(...children) {
    for (const child of children) {
      if (typeof child === 'object') {
        if (child.parentNode) child.parentNode.children = child.parentNode.children.filter((item) => item !== child);
        child.parentNode = this;
      }
      this.children.push(child);
    }
  }
  replaceChildren(...children) {
    for (const child of this.children) if (typeof child === 'object') child.parentNode = null;
    this.children = []; this.append(...children);
  }
  set textContent(text) { this.replaceChildren(String(text)); }
  get textContent() { return this.children.map((child) => typeof child === 'object' ? child.textContent : child).join(''); }
  matches(selector) {
    if (selector === 'label') return this.tagName === 'label';
    if (selector.startsWith('input')) return this.tagName === 'input'
      && (!selector.includes('checkbox') || this.type === 'checkbox')
      && (!selector.includes(':checked') || this.checked);
    return false;
  }
  querySelectorAll(selector) {
    const found = [];
    for (const child of this.children) if (typeof child === 'object') {
      if (child.matches(selector)) found.push(child);
      found.push(...child.querySelectorAll(selector));
    }
    return found;
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  closest(selector) { return this.matches(selector) ? this : this.parentNode?.closest(selector); }
  addEventListener(name, handler) { this.handlers[name] = handler; }
}

(async () => {
  const nodes = new Map();
  const byId = (id) => { if (!nodes.has(id)) nodes.set(id, new Element()); return nodes.get(id); };
  byId('photo-tags').append(byId('photo-selected-tags'), byId('photo-candidate-tags'), byId('photo-other-tags'));
  const predictions = [{id:'car',name:'car',score:.79,suggested:false}, {id:'truck',name:'truck',score:.72,suggested:false}];
  const context = vm.createContext({
    byId, appBusy:false, console,
    document:{createElement:(tag) => new Element(tag)},
    run:async (_, action) => action(), say:() => {},
    request:async () => ({json:async () => ({objects:{predictions},activity:null,people:null,errors:[]})}),
    showVersions:() => {},
    inputCatalog:{labels:[{id:'car',name:'car'},{id:'truck',name:'truck'}]},
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname,'../dist/photo.js'),'utf8'), context);
  vm.runInContext('photoWorkflow.configure(inputCatalog, null)', context);
  assert.equal(byId('photo-candidate-tags').children.length, 0);
  byId('photo-file').files = [{}];
  await byId('photo-analyze').handlers.click();
  await new Promise((resolve) => setImmediate(resolve));
  const candidates = byId('photo-candidate-tags').querySelectorAll('input');
  assert.equal(candidates.length, 2);
  assert.equal(byId('photo-selected-tags').querySelectorAll('input').length, 0);
  assert.equal(byId('photo-write').disabled, true);
  assert.equal(byId('photo-candidates-note').hidden, false);
  assert.match(byId('photo-candidate-tags').textContent, /car · 0\.79/);
  assert.match(byId('photo-feedback').textContent, /No objects passed/);
  candidates[0].checked = true;
  byId('photo-tags').handlers.change({target:candidates[0]});
  assert.equal(byId('photo-selected-tags').querySelectorAll('input').length, 1);
  assert.equal(byId('photo-write').disabled, true);
  byId('photo-confirm').checked = true;
  byId('photo-confirm').handlers.change();
  assert.equal(byId('photo-write').disabled, false);
  candidates[0].checked = false;
  byId('photo-tags').handlers.change({target:candidates[0]});
  assert.equal(byId('photo-write').disabled, true);
  assert.equal(byId('photo-confirm').checked, false);
  assert.equal(byId('photo-candidate-tags').querySelectorAll('input').length, 2);
  console.log('PASS: uncertain scores are visible, never auto-selected, and require manual confirmation before writing.');
})().catch((error) => { console.error(error); process.exitCode = 1; });
