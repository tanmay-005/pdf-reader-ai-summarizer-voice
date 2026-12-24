/*
  The answer text in the page: tables, formulas, citations, streaming, read aloud.
  Run: node --test tests/page.test.mjs     (Node 20 or newer, no packages)

  app.js is written for a browser. Here it gets a very small stand-in for one:
  elements that hold their children and their text. Only the functions that
  draw an answer are used, so that is enough.
*/
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const read = (path) => readFileSync(new URL(path, import.meta.url), 'utf8').replace(/\r/g, '');
const source = read('../web/app.js');

class El {
  constructor(tag) {
    this.tagName = tag.toUpperCase(); this.nodeType = tag === '#text' ? 3 : 1; this.kids = []; this.own = ''; this.className = '';
    this.classList = { add: (c) => { this.className += ' ' + c; }, contains: (c) => this.className.split(' ').includes(c) };
  }
  append(...kids) { for (const k of kids) { k.parent = this; this.kids.push(k); } }
  remove() { this.parent.kids = this.parent.kids.filter((k) => k !== this); }
  get lastChild() { return this.kids.at(-1) || null; }
  get textContent() { return this.kids.length ? this.kids.map((k) => k.textContent).join('') : this.own; }
  set textContent(text) { this.kids = []; this.own = String(text); }
  setAttribute() {}
  addEventListener() {}
  all(name) { return this.kids.flatMap((k) => [...(k.tagName === name.toUpperCase() || k.classList.contains(name) ? [k] : []), ...k.all(name)]); }
}
const document = {
  createElement: (tag) => new El(tag),
  createTextNode: (text) => { const n = new El('#text'); n.own = text; return n; },
};

// the part of app.js from citationNumbers() to plainText(), and the small helper el()
const part = (from, to) => source.slice(source.indexOf(from), source.indexOf(to, source.indexOf(from)));
const code = part('function el(', 'function icon(') + part('function citationNumbers(', '// ------');
const { renderAnswerText, finishedPart, plainText } = new Function('document', 'window', 'Node', 'button',
  code + '\nreturn { renderAnswerText, finishedPart, plainText };')(
  document, {}, { TEXT_NODE: 3 }, (className) => { const b = new El('button'); b.className = className; return b; });

const draw = (text) => renderAnswerText(text, new Set([1, 2, 3, 4]), () => {});
const TABLE = '| Telescope | Mirror |\n|---|:---:|\n| Hubble | 2.4 [2] |\n| `jwst.pdf` | **6.5** [1][3] |';

test('a table is a real table', () => {
  const page = draw('Before:\n' + TABLE + '\nAfter.');
  assert.equal(page.all('th').length, 2);
  assert.equal(page.all('td').length, 4);
  assert.equal(page.all('cite').length, 3);
  assert.ok(!page.textContent.includes('|'));
  assert.equal(page.kids[0].textContent, 'Before:');
  assert.equal(page.lastChild.textContent, 'After.');
});

test('money and | inside a cell', () => {
  assert.equal(draw('| a | b |\n|---|---|\n| $5 | $6 |').all('td')[1].textContent, '$6');
  assert.equal(draw('| a |\n|---|\n| x \\| y |').all('td')[0].textContent, 'x | y');
});

test('one line with | is not a table', () => assert.equal(draw('| not a table |').all('table').length, 0));

test('HTML from an answer stays text', () => {
  const evil = '<img src=x onerror=alert(1)>';
  const page = draw(`${evil}\n| a |\n|---|\n| ${evil} |\n\`<b>x</b>\``);
  assert.equal(page.all('img').length + page.all('b').length, 0);
  assert.equal(page.all('td')[0].textContent, evil);
});

test('the page never writes HTML from a text', () => {
  const lines = source.split('\n').filter((l) => /\.innerHTML|outerHTML\s*=|insertAdjacentHTML|document\.write|\beval\(/.test(l));
  assert.deepEqual(lines, []);
});

test('only a citation with a source is a button', () => {
  const page = draw('Yes [1, 3]. No [9].');
  assert.deepEqual(page.all('cite').map((b) => b.textContent), ['1', '3']);
  assert.ok(page.textContent.includes('[9]'));
});

test('half signs wait for their end', () => {
  const cases = [
    ['Mars has 2 moons [1', 'Mars has 2 moons '], ['a [1].', 'a [1].'], ['**Mar', '**Mar**'], ['x **', 'x '],
    ['is $x^', 'is '], ['is $x_{1}$ and $y', 'is $x_{1}$ and '], ['costs $5 now', 'costs $5 now'], ['$$a', ''],
    ['a \\[x', 'a '], ['- **T**: x', '- **T**: x'],
  ];
  for (const [text, shown] of cases) assert.equal(finishedPart(text), shown);
});

test('no raw sign at any moment while an answer arrives', () => {
  const full = 'See `a_b.pdf`:\n\n' + TABLE + '\n\nDone [1].';
  for (let i = 1; i <= full.length; i++) {
    const seen = draw(finishedPart(full.slice(0, i))).textContent;
    assert.ok(!/[|`]|---/.test(seen), `after ${i} letters: ${seen}`);
  }
  assert.equal(finishedPart(full), full);
});

test('read aloud skips the signs', () => {
  const spoken = plainText('See `a.pdf` [1]:\n' + TABLE + '\nIt is **big** [2, 3].');
  assert.ok(!/[|`*[\]]|---/.test(spoken), spoken);
  assert.ok(spoken.includes('Hubble, 2.4'));
});
