/*
  PHASE 7.2: THE WEB PAGE (behaviour)

  The page talks to the API of Phase 7.1 (rag/api.py) on the same server:
      GET    /me             who am I? Without a user, the start screen is shown (Phase 8.4)
      GET    /login/google   sign in (a link: the browser goes to Google and comes back)
      POST   /guest, /leave  start as a guest; delete the user and everything
      POST   /logout         end the session
      GET    /files          the documents (name, type, chunks)
      POST   /upload         add or replace a document
      DELETE /files/{name}   delete a document
      POST   /ask/stream     a question -> the answer while it is written,
                             then the full result (answer, sources, warnings)
      GET    /chats          the saved chats; PATCH renames one, DELETE deletes one or all

  Safety rules for this file:
    - Text from the server (answers, sources, file names) is ALWAYS put on
      the page with textContent, NEVER with innerHTML. An answer or a
      document that contains "<img src=...>" or "<script>" shows as plain
      text; it cannot load anything or run code.
    - Links in answers are not made clickable.
  The server saves the chats (Phase 8.4). This browser keeps only the theme, the
  width of the side panel and which chat is open (localStorage).
*/
'use strict';

const OWNER_KEY = 'docask.v1';   // the app's old name: a new key would lose the saved chats
let storeKey = OWNER_KEY;              // with accounts, each user has a key of their own (enter())
let maxUploadMb = 20;                  // the server sends its own limit with GET /files
const SIDE_MIN = 200, SIDE_MAX = 420, SIDE_DEFAULT = 260;

const $ = (id) => document.getElementById(id);
const app = $('app');
const narrow = window.matchMedia('(max-width: 900px)');

let files = [];                // [{name, type, chunks}] from GET /files
const chosen = new Set();      // "Search only in" check boxes
let busy = false;              // one question at a time
let controller = null;         // AbortController of the question that is waiting (the Stop button)
let live = null;               // the answer that arrives now: {id, text, status, box, frame}
let speakingId = null;         // the answer that is read aloud now
let openMenu = null;           // {kind: 'doc' | 'chat', key}
let renamingId = null;
let filesError = null;
let toastTimer = null;
const sourcesOpen = new Map(); // message id -> is the sources box open

// ---------------------------------------------------------------- saved state

let oldChats = null;           // chats that an older version kept in this browser; enter() sends them to the server
let state = loadState();

function loadState() {
  try {
    const s = JSON.parse(localStorage.getItem(storeKey));
    if (s) {
      const old = (s.chats || []).filter((c) => c.msgs.length);
      oldChats = old.length ? old : null;
      return { ...s, chats: [] };
    }
  } catch (e) { /* damaged or blocked storage: start empty */ }
  return { chats: [], current: null, theme: null, sideW: SIDE_DEFAULT, sideClosed: false };
}

function save() {
  // The old chats stay here until the server has them.
  try { localStorage.setItem(storeKey, JSON.stringify({ ...state, chats: oldChats || undefined })); }
  catch (e) { /* full or blocked storage: only the settings are lost */ }
}

const STOPPED = 'You stopped this answer, so it is not complete and its sources are not listed. Click ↻ to ask again.';

/** The chats from the server. The first time, the server also gets the chats that this browser kept. */
async function loadChats() {
  try {
    let data;
    if (oldChats) {
      data = await api('/chats/import', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ chats: oldChats }) });
      oldChats = null;
    } else data = await api('/chats');
    state.chats = data.chats;
  } catch (e) {
    state.chats = [];
    toast('Your chats could not be loaded. ' + e.message, 6000);
  }
  for (const chat of state.chats) {
    for (const m of chat.msgs) {
      if (m.a && m.a.stopped) { m.a.answer = finishedPart(m.a.answer); m.a.warnings = [STOPPED]; }
      if (!m.a && !m.error) m.error = 'The page was closed before the answer came. Ask again.';
    }
  }
}

/** Tell the server about a change of a chat. A chat without questions is not on the server: 404 is fine. */
function tellServer(path, method, body) {
  request(path, { method, headers: { 'Content-Type': 'application/json' }, body: body && JSON.stringify(body) })
    .catch((e) => { if (e.status !== 404) toast('This change was not saved. ' + e.message, 6000); });
}
const saveTitle = (chat) => tellServer('/chats/' + encodeURIComponent(chat.id), 'PATCH', { title: chat.title });

const newId = () => (crypto.randomUUID ? crypto.randomUUID() : Date.now().toString(36) + Math.random().toString(36).slice(2));

function currentChat() {
  let chat = state.chats.find((c) => c.id === state.current);
  if (!chat) {
    chat = state.chats[0];
    if (!chat) { chat = { id: newId(), title: 'New chat', msgs: [] }; state.chats.unshift(chat); }
    state.current = chat.id;
  }
  return chat;
}

// ---------------------------------------------------------------- small helpers

function el(tag, className, text) {
  const e = document.createElement(tag);
  if (className) e.className = className;
  if (text !== undefined) e.textContent = text;      // never innerHTML
  return e;
}

function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('class', 'icon');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('aria-hidden', 'true');
  const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
  use.setAttribute('href', '#i-' + name);
  svg.append(use);
  return svg;
}

function button(className, iconName, label, onClick) {
  const b = el('button', className);
  b.type = 'button';
  if (iconName) b.append(icon(iconName));
  if (label) { b.title = label; b.setAttribute('aria-label', label); }
  b.addEventListener('click', (ev) => { ev.stopPropagation(); onClick(ev); });
  return b;
}

function fileIcon(type, name) {
  const ext = (name.split('.').pop() || '').toLowerCase();
  if (type === 'image') return 'photo';
  if (['csv', 'xlsx'].includes(ext)) return 'table';
  return 'file';
}

function toast(text, ms = 2600) {
  const t = $('toast');
  t.textContent = text;
  t.hidden = false;
  clearTimeout(toastTimer);
  if (ms) toastTimer = setTimeout(() => { t.hidden = true; }, ms);
}

/** Ask "Delete ...?" Returns a Promise: true for Delete, false for Cancel. */
function confirmDialog(title, text, okLabel) {
  return new Promise((resolve) => {
    const before = document.activeElement;
    $('dlgTitle').textContent = title;
    $('dlgText').textContent = text;
    $('dlgOk').textContent = okLabel;
    $('dlgShade').hidden = false;
    $('dlg').hidden = false;
    $('dlgNo').focus();
    const done = (answer) => {
      $('dlgShade').hidden = true;
      $('dlg').hidden = true;
      $('dlgOk').onclick = $('dlgNo').onclick = $('dlgShade').onclick = null;
      document.removeEventListener('keydown', onKey, true);
      if (before && before.focus) before.focus();
      resolve(answer);
    };
    const onKey = (e) => { if (e.key === 'Escape') { e.stopPropagation(); done(false); } };
    document.addEventListener('keydown', onKey, true);
    $('dlgOk').onclick = () => done(true);
    $('dlgNo').onclick = () => done(false);
    $('dlgShade').onclick = () => done(false);
  });
}

/** Call the API. Returns the JSON, or throws an Error with a message for the user. */
async function api(path, options = {}) {
  const response = await request(path, options);
  try { return await response.json(); } catch (e) { return null; }   // not JSON
}

/** The same for the raw response: throws if there is no answer, or an error status. */
async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (e) {
    if (e.name === 'AbortError') throw e;          // the user pressed Stop
    throw new Error('The server does not answer. Is "python -m rag.api" running?');
  }
  if (!response.ok) {
    if (response.status === 401) showGate('Your session has ended. Sign in again. (The files of a guest are deleted then.)');
    let data = null;
    try { data = await response.json(); } catch (e) { /* not JSON */ }
    const detail = data && data.detail;
    const message = typeof detail === 'string' ? detail
      : Array.isArray(detail) ? 'The request was not valid.' : `The server answered with error ${response.status}.`;
    throw Object.assign(new Error(message), { status: response.status });
  }
  return response;
}

const LOST = 'The connection to the server was lost before the answer was complete. Ask again.';

/**
 * Ask a question with POST /ask/stream. onEvent(event) gets each "text",
 * "status" and "clear" event at once; returns the "done" event (the full result).
 * The server sends one JSON object per line. The network cuts the bytes
 * anywhere, also in the middle of a line or a letter (é is 2 bytes), so a
 * TextDecoder keeps half letters and `rest` keeps the half line.
 */
async function askStream(body, signal, onEvent) {
  const response = await request('/ask/stream', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal,
  });
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let rest = '';
  for (;;) {
    let part;
    try { part = await reader.read(); }
    catch (e) { if (e.name === 'AbortError') throw e; throw new Error(LOST); }
    if (part.done) throw new Error(LOST);          // the end came before "done"
    const lines = (rest + decoder.decode(part.value, { stream: true })).split('\n');
    rest = lines.pop();
    for (const line of lines) {
      if (!line) continue;
      const event = JSON.parse(line);
      if (event.type === 'done') return event;
      if (event.type === 'error') throw new Error(event.message);
      onEvent(event);
    }
  }
}

// ---------------------------------------------------------------- answer text

/** "1, 3" -> [1, 3]   "2-4" -> [2, 3, 4]   (the same rule as cited_numbers() in rag/generator.py) */
function citationNumbers(group) {
  const numbers = [];
  for (const part of group.split(/\s*,\s*/)) {
    const ends = part.split(/\s*[–-]\s*/).map(Number);
    if (ends.length === 2 && ends[1] >= ends[0] && ends[1] - ends[0] < 50) {
      for (let n = ends[0]; n <= ends[1]; n++) numbers.push(n);
    } else {
      numbers.push(...ends);
    }
  }
  return numbers;
}

/*
  Math (KaTeX). Gemini writes formulas in LaTeX: $...$ in a sentence, $$...$$
  (or \[...\]) on a line of their own. KaTeX turns them into MathML, which the
  browser draws as real math. The settings make it safe for text from outside:
    trust: false        no \href, \url, \includegraphics, \htmlClass ... (no links,
                        no images, no HTML attributes from the answer)
    output: 'mathml'    no KaTeX CSS or fonts needed; no inline styles (our CSP)
    throwOnError: true  a bad formula is reported to us; we show it as plain text
                        (KaTeX's own red error text uses an inline style, which our CSP blocks)
    maxExpand, maxSize  a formula cannot make the page hang or grow huge
  Without the KaTeX file (web/vendor/katex/katex.min.js) the formula stays text.
*/
const KATEX_OPTIONS = { output: 'mathml', throwOnError: true, trust: false, strict: 'ignore', maxExpand: 300, maxSize: 20 };

function mathElement(tex, display) {
  const box = el('span', display ? 'math math-display' : 'math');
  if (window.katex && tex.length <= 2000) {
    try { window.katex.render(tex, box, { ...KATEX_OPTIONS, displayMode: display }); return box; }
    catch (e) { box.classList.add('math-error'); box.title = 'This formula could not be shown'; }
  }
  box.textContent = display ? `$$${tex}$$` : `$${tex}$`;
  return box;
}

// $$..$$ | \[..\] | \(..\) | $..$ (not money: "$5 and $10" stays text) | **bold** | `code` | [1, 2] citations
const INLINE = /\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\(([\s\S]+?)\\\)|(?<![\\$\w])\$(?=[^\s$])([^$\n]+?)(?<=\S)\$(?![\w$])|(\*\*[^*]+\*\*)|(?<!`)`([^`\n]+)`(?!`)|\[(\d+(?:\s*[,–-]\s*\d+)*)\]/g;

/** Add one line of answer text: math, **bold**, `code` and [n] citations become elements, the rest is plain text. */
function addInline(parent, text, cited, onCite) {
  let last = 0;
  for (const match of text.matchAll(INLINE)) {
    if (match.index > last) parent.append(document.createTextNode(text.slice(last, match.index)));
    const [whole, display1, display2, inline1, inline2, bold, code, group] = match;
    if (display1 !== undefined || display2 !== undefined) {
      parent.append(mathElement((display1 ?? display2).trim(), true));
    } else if (inline1 !== undefined || inline2 !== undefined) {
      const tex = (inline1 ?? inline2).trim();
      parent.append(/^[\d.,\s]+$/.test(tex) ? document.createTextNode(whole) : mathElement(tex, false));
    } else if (bold) {
      const strong = el('strong');
      addInline(strong, bold.slice(2, -2), cited, onCite);    // **`file.pdf`**: the code inside too
      parent.append(strong);
    } else if (code !== undefined) {
      parent.append(el('code', null, code));
    } else {
      const numbers = citationNumbers(group).filter((n) => cited.has(n));
      if (!numbers.length) {
        parent.append(document.createTextNode(whole));
      } else {
        // drop the space before the first chip: "95 [1]." -> "95" + chip + "."
        let prev = parent.lastChild;
        if (prev && prev.nodeType === Node.TEXT_NODE && !prev.textContent.trim()) { prev.remove(); prev = parent.lastChild; }
        if (prev && prev.nodeType === Node.TEXT_NODE) prev.textContent = prev.textContent.replace(/\s+$/, '');
        // after a formula on its own line, the chips go at the end of that line
        const target = prev && prev.classList && prev.classList.contains('math-display') ? prev : parent;
        for (const n of numbers) {
          const chip = button('cite', null, 'Show source ' + n, () => onCite(n));
          chip.textContent = String(n);
          target.append(chip);
        }
      }
    }
    last = match.index + whole.length;
  }
  if (last < text.length) parent.append(document.createTextNode(text.slice(last)));
}

const TABLE_ROW = /^\|.*\|$/;                                   // | a | b |
const TABLE_RULE = /^\|(?:\s*:?-+:?\s*\|)+$/;                    // |---|:--:|  the line under the header

/** "| a | b |" -> ["a", "b"]. A | written as \| does not split (the rule of Markdown). */
const tableCells = (line) => line.slice(1, -1).split(/(?<!\\)\|/).map((c) => c.trim().replace(/\\\|/g, '|'));

/** A Markdown table as a real one. The box around it scrolls sideways on a narrow screen. */
function tableElement(lines, cited, onCite) {
  const [header, , ...rows] = lines;
  const names = tableCells(header);
  const row = (cells, tag) => {
    const tr = el('tr');
    names.forEach((_, i) => { const cell = el(tag); addInline(cell, cells[i] || '', cited, onCite); tr.append(cell); });
    return tr;
  };
  const head = el('thead'), body = el('tbody'), table = el('table'), box = el('div', 'table-box');
  head.append(row(names, 'th'));
  rows.forEach((r) => body.append(row(tableCells(r), 'td')));
  table.append(head, body);
  box.append(table);
  return box;
}

/** The answer as paragraphs, lists and tables (a small, safe part of Markdown). */
function renderAnswerText(text, cited, onCite) {
  const box = el('div', 'answer-text');
  let list = null;
  let paragraph = null;
  text = text.replace(/\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]/g, (m) => m.replace(/\s*\n\s*/g, ' '));   // a formula over several lines -> one line
  const lines = text.split('\n').map((l) => l.trim());
  for (let at = 0; at < lines.length; at++) {
    const line = lines[at];
    if (TABLE_ROW.test(line) && TABLE_RULE.test(lines[at + 1] || '')) {
      let end = at + 2;
      while (end < lines.length && TABLE_ROW.test(lines[end])) end++;
      box.append(tableElement(lines.slice(at, end), cited, onCite));
      at = end - 1;
      list = null; paragraph = null;
      continue;
    }
    const bullet = line.match(/^[-*•]\s+(.*)$/);
    const numbered = line.match(/^(\d+)[.)]\s+(.*)$/);
    const heading = line.match(/^#{1,6}\s+(.*)$/);
    if (!line) { list = null; paragraph = null; continue; }
    if (bullet || numbered) {
      const tag = bullet ? 'UL' : 'OL';
      if (!list || list.tagName !== tag) { list = el(tag.toLowerCase()); box.append(list); }
      const li = el('li');
      addInline(li, bullet ? bullet[1] : numbered[2], cited, onCite);
      list.append(li);
      paragraph = null;
      continue;
    }
    list = null;
    if (heading) {
      const h = el('p', 'heading');
      addInline(h, heading[1], cited, onCite);
      box.append(h);
      paragraph = null;
      continue;
    }
    if (!paragraph) { paragraph = el('p'); box.append(paragraph); }
    else paragraph.append(document.createTextNode(' '));
    addInline(paragraph, line, cited, onCite);
  }
  return box;
}

/**
 * The part of an unfinished answer that can be shown now. A citation, bold
 * text or a formula whose end has not come yet would show as raw signs
 * ("[1", "**Mar", "$\\frac{") and then jump, so it waits for the next piece.
 */
function finishedPart(text) {
  text = text.replace(/\[[\d\s,–-]*$/, '');                      // "[1, " -> wait for "]"
  for (const [open, close] of [['$$', '$$'], ['\\[', '\\]'], ['\\(', '\\)']]) {
    let at = 0;
    for (;;) {
      const start = text.indexOf(open, at);
      if (start < 0) break;
      const end = text.indexOf(close, start + 2);
      if (end < 0) { text = text.slice(0, start); break; }
      at = end + 2;
    }
  }
  if (/(?:^|\n)[ \t]*\|[^\n]*$/.test(text)) {                       // the last line is a table row
    if (!/\|[ \t]*$/.test(text) || !TABLE_RULE.test(text.slice(text.lastIndexOf('\n') + 1).trim())) {
      text = text.slice(0, text.lastIndexOf('\n') + 1);               // it waits for its end
    }
  }
  const done = text.trimEnd().split('\n');                          // a header waits for the |---| line
  if (TABLE_ROW.test(done[done.length - 1].trim()) && !TABLE_ROW.test((done[done.length - 2] || '').trim())) {
    text = done.slice(0, -1).join('\n') + (done.length > 1 ? '\n' : '');
  }
  const lineStart = text.lastIndexOf('\n') + 1;
  let line = text.slice(lineStart);
  let closed = 0;                                                   // the end of the last complete formula
  for (const m of line.matchAll(/\$\$.+?\$\$|(?<![\\$\w])\$(?=[^\s$])[^$]+?(?<=\S)\$(?![\w$])/g)) closed = m.index + m[0].length;
  line = line.slice(0, closed)
    + line.slice(closed).replace(/(?<![\\$\w])\$(?=[^\s$\d])[^$]{0,200}$/, '')   // "$x^" waits; "$5" is money
      .replace(/(?<!\*)\*$/, '');                                   // half of "**"
  if (!line.includes('```') && line.split('`').length % 2 === 0) line = line.slice(0, line.lastIndexOf('`'));   // "`space_re" waits
  if (line.split('**').length % 2 === 0) line = (line + '**').replace(/\*\*\*\*$/, '');   // open bold: show it bold already
  return text.slice(0, lineStart) + line;
}

const plainText = (text) => text
  .replace(/^[ \t]*\|(?:[ \t]*:?-+:?[ \t]*\|)+[ \t]*$/gm, '')                 // a table: no |---| line,
  .replace(/^[ \t]*\|(.*)\|[ \t]*$/gm, (m, row) => row.split('|').map((c) => c.trim()).join(', ') + '.')   // and commas between cells
  .replace(/`/g, '')
  .replace(/\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]/g, ' (formula) ')
  .replace(/\\\(([\s\S]+?)\\\)|\$([^$\n]+?)\$/g, (m, a, b) => (a ?? b).replace(/\\[a-zA-Z]+/g, ' ').replace(/[{}^_]/g, ' '))
  .replace(/\s*\[\d+(?:\s*[,–-]\s*\d+)*\]/g, '').replace(/\*\*/g, '').replace(/^[-*•#]+\s*/gm, '');

// ---------------------------------------------------------------- documents

async function refreshFiles() {
  try {
    const data = await api('/files');
    maxUploadMb = data.max_upload_mb;
    files = data.files;
    filesError = null;
  } catch (e) {
    filesError = e.message;
  }
  for (const name of [...chosen]) if (!files.some((f) => f.name === name)) chosen.delete(name);
  renderDocs();
}

function renderDocs() {
  const box = $('docs');
  box.replaceChildren();
  $('fileCount').textContent = files.length === 1 ? '1 file' : `${files.length} files`;
  if (filesError) box.append(el('div', 'empty-note', 'Could not load the documents. ' + filesError));
  else if (!files.length) box.append(el('div', 'empty-note', 'No documents yet. Upload a file.'));

  for (const f of files) {
    const menuOpen = openMenu && openMenu.kind === 'doc' && openMenu.key === f.name;
    const row = el('label', 'row' + (menuOpen ? ' menu-open' : ''));
    const check = el('input');
    check.type = 'checkbox';
    check.checked = chosen.has(f.name);
    check.addEventListener('change', () => { check.checked ? chosen.add(f.name) : chosen.delete(f.name); renderScope(); });
    const kind = el('span', 'kind');
    kind.append(icon(fileIcon(f.type, f.name)));
    const dots = button('ib dots', 'dots', 'More options for ' + f.name, (ev) => {
      ev.preventDefault();                                   // do not tick the check box
      openMenu = menuOpen ? null : { kind: 'doc', key: f.name };
      renderDocs(); renderChats();
    });
    row.append(check, kind, el('span', 'name', f.name), dots);
    if (menuOpen) {
      const menu = el('div', 'menu');
      const del = button('item danger', 'trash', null, (ev) => { ev.preventDefault(); openMenu = null; renderDocs(); deleteFile(f); });
      del.append(document.createTextNode('Delete'));
      menu.append(del);
      row.append(menu);
    }
    box.append(row);
  }
  renderScope();
}

function renderScope() {
  $('scope').textContent = chosen.size
    ? 'Searching in: ' + [...chosen].join(', ')
    : `Searching in: all ${files.length} ${files.length === 1 ? 'file' : 'files'}`;
}

async function uploadFile(file) {
  if (!file) return;
  if (file.size === 0) { toast('The file is empty.'); return; }
  if (file.size > maxUploadMb * 1024 * 1024) { toast(`The file is bigger than ${maxUploadMb} MB.`); return; }
  const form = new FormData();
  form.append('file', file);
  $('upload').disabled = true;
  toast(`Uploading ${file.name}… (large files and images can take a minute)`, 0);
  try {
    const r = await api('/upload', { method: 'POST', body: form });
    toast(`${r.name} ${r.replaced ? 'replaced' : 'added'} (${r.chunks_added} parts, ${r.seconds} s)`);
  } catch (e) {
    toast(e.message, 6000);
  } finally {
    $('upload').disabled = false;
    await refreshFiles();
  }
}

async function deleteFile(f) {
  const ok = await confirmDialog(`Delete ${f.name}?`,
    `This removes the file and its ${f.chunks} ${f.chunks === 1 ? 'part' : 'parts'} from the app. ` +
    'Questions can no longer find it. Old answers in your chats stay. You cannot undo this.', 'Delete');
  if (!ok) return;
  try {
    await api('/files/' + encodeURIComponent(f.name), { method: 'DELETE' });
    toast(`${f.name} deleted`);
  } catch (e) {
    toast(e.message, 6000);
  }
  await refreshFiles();
}

// ---------------------------------------------------------------- chats (side panel)

function chatMatches(chat, text) {
  if (!text) return true;
  text = text.toLowerCase();
  return chat.title.toLowerCase().includes(text) || chat.msgs.some((m) => m.q.toLowerCase().includes(text));
}

function renderChats() {
  const box = $('chats');
  box.replaceChildren();
  const search = $('find').value.trim();
  const shown = state.chats.filter((c) => chatMatches(c, search));
  for (const chat of shown) {
    const menuOpen = openMenu && openMenu.kind === 'chat' && openMenu.key === chat.id;
    const row = el('div', 'row' + (chat.id === state.current ? ' on' : '') + (menuOpen ? ' menu-open' : ''));
    row.tabIndex = 0;
    row.setAttribute('role', 'button');
    row.append(icon('message'));
    if (renamingId === chat.id) {
      const input = el('input', 'rename');
      input.value = chat.title;
      input.setAttribute('aria-label', 'New name for the chat');
      let finished = false;
      const finish = (keep) => {
        if (finished) return;
        finished = true;
        if (keep && input.value.trim()) { chat.title = input.value.trim().slice(0, 80); saveTitle(chat); }
        renamingId = null; save(); renderChats();
      };
      input.addEventListener('click', (e) => e.stopPropagation());
      input.addEventListener('keydown', (e) => { e.stopPropagation(); if (e.key === 'Enter') finish(true); if (e.key === 'Escape') finish(false); });
      input.addEventListener('blur', () => finish(true));
      row.append(input);
      setTimeout(() => { input.focus(); input.select(); });
    } else {
      row.append(el('span', 'name', chat.title));
    }
    row.append(button('ib dots', 'dots', 'More options for ' + chat.title, () => {
      openMenu = menuOpen ? null : { kind: 'chat', key: chat.id };
      renderChats(); renderDocs();
    }));
    if (menuOpen) {
      const menu = el('div', 'menu');
      const rename = button('item', 'pencil', null, () => { openMenu = null; renamingId = chat.id; renderChats(); });
      rename.append(document.createTextNode('Rename'));
      const del = button('item danger', 'trash', null, () => { openMenu = null; deleteChat(chat); });
      del.append(document.createTextNode('Delete'));
      menu.append(rename, del);
      row.append(menu);
    }
    const open = () => { state.current = chat.id; openMenu = null; save(); renderChats(); renderMsgs(true); closeDrawer(); };
    row.addEventListener('click', open);
    row.addEventListener('keydown', (e) => { if (e.target === row && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); open(); } });
    box.append(row);
  }
  if (!shown.length) box.append(el('div', 'empty-note', search ? 'No chats match.' : 'No chats yet.'));
}

function deleteChat(chat) {
  tellServer('/chats/' + encodeURIComponent(chat.id), 'DELETE');
  state.chats = state.chats.filter((c) => c !== chat);
  if (state.current === chat.id) state.current = null;
  currentChat();
  save(); renderChats(); renderMsgs();
  toast('Chat deleted');
}

async function clearAll() {
  const count = state.chats.filter((c) => c.msgs.length).length;
  if (!count) return;
  const ok = await confirmDialog('Delete all chats?',
    `This removes all ${count} ${count === 1 ? 'chat' : 'chats'} for ever. Your documents stay. You cannot undo this.`, 'Delete all');
  if (!ok) return;
  tellServer('/chats', 'DELETE');
  state.chats = [];
  state.current = null;
  currentChat();
  save(); renderChats(); renderMsgs();
  toast('All chats deleted');
}

function newChat() {
  const chat = currentChat();
  if (chat.msgs.length) {
    const empty = state.chats.find((c) => !c.msgs.length);
    if (empty) state.current = empty.id;
    else { const fresh = { id: newId(), title: 'New chat', msgs: [] }; state.chats.unshift(fresh); state.current = fresh.id; }
  }
  $('find').value = '';
  save(); renderChats(); renderMsgs();
  closeDrawer();
  $('q').focus();
}

// ---------------------------------------------------------------- messages

function renderMsgs(scrollToEnd) {
  const box = $('inner');
  box.replaceChildren();
  const chat = currentChat();
  if (!chat.msgs.length) {
    const w = el('div', 'welcome');
    w.append(el('b', null, 'Ask a question about your documents'),
             el('span', null, 'Answers come only from your files, with the sources they used.'));
    box.append(w);
    return;
  }
  for (const m of chat.msgs) {
    const turn = el('div', 'turn');
    const q = el('div', 'question');
    const avatar = el('div', 'avatar');
    avatar.append(icon('user'));
    q.append(avatar, el('div', 'text', m.q));
    turn.append(q, renderAnswer(m));
    box.append(turn);
  }
  if (scrollToEnd) { const s = $('msgs'); s.scrollTop = s.scrollHeight; }
}

const ANY_NUMBER = { has: () => true };     // while the answer is written, its sources are not known yet

/** The answer that arrives now: "Thinking…" (or what the app does), then the text so far. */
function drawLive(box, { text, status }) {
  if (text) {
    const shown = renderAnswerText(finishedPart(text), ANY_NUMBER, () => {});
    shown.classList.add('live');
    box.replaceChildren(shown);
    return;
  }
  const t = el('div', 'thinking');
  t.append(el('i'), el('i'), el('i'), document.createTextNode(` ${status || 'Thinking'}…`));
  box.replaceChildren(t);
}

const nearEnd = () => { const s = $('msgs'); return s.scrollHeight - s.scrollTop - s.clientHeight < 80; };

/** One event of /ask/stream. Many can come in one screen frame, so draw at most once per frame. */
function onLiveEvent(event) {
  if (event.type === 'text') live.text += event.text;
  else if (event.type === 'clear') live.text = '';
  else if (event.type === 'status') live.status = event.text;
  if (live.frame) return;
  const now = live;
  live.frame = requestAnimationFrame(() => {
    now.frame = 0;
    if (live !== now || !now.box || !now.box.isConnected) return;   // finished, or another chat is open
    const follow = nearEnd();              // the user scrolled up to read: do not pull them down
    drawLive(now.box, now);
    if (follow) { const s = $('msgs'); s.scrollTop = s.scrollHeight; }
  });
}

function renderAnswer(m) {
  const box = el('div', 'answer');
  if (!m.a && !m.error) {
    if (live && live.id === m.id) live.box = box;
    drawLive(box, live && live.id === m.id ? live : { text: '', status: '' });
    return box;
  }
  if (m.error) {
    const note = el('div', 'note');
    note.append(icon('alert'), el('span', null, m.error));
    box.append(note);
    const actions = el('div', 'actions');
    actions.append(button('act', 'refresh', 'Ask again', () => askAgain(m)));
    box.append(actions);
    return box;
  }

  // sources: only the ones the answer cites (Phase 6.1), with their original numbers
  const sources = m.a.sources;
  const cited = new Set(sources.map((s) => s.n));
  let list = null, chevron = null, rows = new Map();
  let open = sourcesOpen.has(m.id) ? sourcesOpen.get(m.id) : true;
  const setOpen = (value) => {
    open = value;
    sourcesOpen.set(m.id, value);
    list.hidden = !value;
    chevron.replaceWith(chevron = icon(value ? 'chevron-down' : 'chevron-right'));
  };
  const showSource = (n) => {
    if (!list) return;
    setOpen(true);
    const row = rows.get(n);
    row.classList.add('open', 'flash');
    row.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    setTimeout(() => row.classList.remove('flash'), 900);
  };

  if (m.a.passages) {          // Gemini could not answer: a note, not an answer
    const note = el('div', 'note');
    note.append(icon('alert'), el('span', null, m.a.answer));
    box.append(note);
  } else box.append(renderAnswerText(m.a.answer, cited, showSource));

  if (sources.length) {
    const wrap = el('div', 'sources');
    const head = el('button', 'sources-head');
    head.type = 'button';
    chevron = icon(open ? 'chevron-down' : 'chevron-right');
    head.append(el('span', null, m.a.passages ? 'Passages from your documents' : 'Sources'), chevron);
    head.setAttribute('aria-expanded', String(open));
    head.addEventListener('click', () => { setOpen(!open); head.setAttribute('aria-expanded', String(open)); });
    list = el('div');
    list.hidden = !open;
    for (const s of sources) {
      const row = el('button', 'source');
      row.type = 'button';
      row.append(el('span', 'n', `[${s.n}] `), document.createTextNode(s.source), el('div', 'source-text', s.text));
      if (m.a.passages) row.classList.add('open');   // the passages ARE the result: show their text
      row.addEventListener('click', () => row.classList.toggle('open'));
      rows.set(s.n, row);
      list.append(row);
    }
    wrap.append(head, list);
    box.append(wrap);
  }

  for (const w of m.a.warnings || []) {
    const note = el('div', 'note');
    note.append(icon('alert'), el('span', null, w));
    box.append(note);
  }

  const actions = el('div', 'actions');
  const copy = button('act', 'copy', 'Copy', async () => {
    try { await navigator.clipboard.writeText(m.a.answer); } catch (e) { toast('The browser did not allow copying.'); return; }
    copy.replaceChildren(icon('check'));
    setTimeout(() => copy.replaceChildren(icon('copy')), 1200);
  });
  const speaking = speakingId === m.id;
  const read = button('act', speaking ? 'stop' : 'volume', speaking ? 'Stop reading' : 'Read aloud', () => readAloud(m));
  const again = button('act', 'refresh', 'Ask again', () => askAgain(m));
  again.disabled = busy;
  actions.append(copy, read, again);
  if (m.a.saved) {
    const saved = el('span', 'saved', 'Saved answer');
    saved.title = 'You asked this before in this chat, so the answer came from memory. Click ↻ for a new answer.';
    actions.append(saved);
  }
  box.append(actions);
  return box;
}

/*
  PHASE 7.3: Read aloud uses the browser's own voices (speechSynthesis), with
  no server code. The page picks the best voice for the answer's language:
    1. a natural voice: Edge "Microsoft ... Online (Natural)", Chrome
       "Google ...", or any other voice that is not on this computer
       (localService false). These are the neural voices; with them the
       answer text goes to Microsoft or Google, which make the sound.
    2. if there is none (Firefox, offline): a voice on this computer
       (for example "Microsoft Zira"). It sounds robotic, but it always works.
  Decision of 2026-12-18: no edge-tts server voice (not an official API) and
  no paid service (ElevenLabs).
*/
const SCRIPTS = [               // the language of an answer, from its letters
  [/[ऀ-ॿ]/, 'hi'],    // Devanagari: Hindi
  [/[ঀ-৿]/, 'bn'],    // Bengali
  [/[਀-੿]/, 'pa'],    // Gurmukhi: Punjabi
  [/[஀-௿]/, 'ta'],    // Tamil
  [/[؀-ۿ]/, 'ar'],    // Arabic
  [/[Ѐ-ӿ]/, 'ru'],    // Cyrillic
  [/[぀-ヿ]/, 'ja'],    // Japanese kana
  [/[가-힯]/, 'ko'],    // Korean
  [/[一-鿿]/, 'zh'],    // Chinese
];
const SPEECH_PIECE = 220;       // characters: Chrome stops online voices after about 15 s of one utterance

function answerLanguage(text) {
  for (const [letters, lang] of SCRIPTS) if (letters.test(text)) return lang;
  const page = (navigator.language || 'en').toLowerCase();
  return page.startsWith('en') ? page : 'en';   // Latin letters: English (the page's English variant if it has one)
}

function isNatural(voice) {
  return /natural|neural|online|google/i.test(voice.name) || voice.localService === false;
}

/* The best voice for `lang` ("hi" or "en-in"), or null to use the browser's default. */
function pickVoice(voices, lang) {
  const base = lang.split('-')[0];
  const fits = voices.filter((v) => v.lang.toLowerCase().replace('_', '-').split('-')[0] === base);
  if (!fits.length) return null;
  const score = (v) => (isNatural(v) ? 10 : 0)
    + (v.lang.toLowerCase().replace('_', '-') === lang ? 2 : 0)
    + (v.lang.toLowerCase().replace('_', '-') === 'en-us' && base === 'en' ? 1 : 0)
    + (v.default ? 0.5 : 0);
  return fits.reduce((best, v) => (score(v) > score(best) ? v : best));
}

/* Chrome loads its voice list late: wait for it (at most 1.5 s). */
function loadVoices(synth) {
  const now = synth.getVoices();
  if (now.length) return Promise.resolve(now);
  return new Promise((resolve) => {
    const done = () => { synth.removeEventListener('voiceschanged', done); resolve(synth.getVoices()); };
    synth.addEventListener('voiceschanged', done);
    setTimeout(done, 1500);
  });
}

/* Short pieces, cut after a sentence where possible. */
function speechPieces(text) {
  const pieces = [];
  for (const sentence of text.replace(/\s+/g, ' ').match(/[^.!?।]+[.!?।]*\s*/g) || []) {
    const last = pieces.length - 1;
    if (last >= 0 && pieces[last].length + sentence.length <= SPEECH_PIECE) pieces[last] += sentence;
    else for (let i = 0; i < sentence.length; i += SPEECH_PIECE) pieces.push(sentence.slice(i, i + SPEECH_PIECE));
  }
  return pieces.map((p) => p.trim()).filter(Boolean);
}

async function readAloud(m) {
  const synth = window.speechSynthesis;
  if (!synth) { toast('Read aloud is not available in this browser.'); return; }
  synth.cancel();
  if (speakingId === m.id) { speakingId = null; renderMsgs(); return; }
  speakingId = m.id;
  renderMsgs();
  const text = plainText(m.a.answer);
  const lang = answerLanguage(text);
  const voices = await loadVoices(synth);
  const voice = pickVoice(voices, lang);
  if (speakingId !== m.id) return;              // Stop was clicked while the voices loaded
  if (!voice && voices.length) toast('This browser has no voice for the language of this answer, so the reading may not be clear.', 4000);
  const pieces = speechPieces(text);
  const finish = () => { if (speakingId === m.id) { speakingId = null; renderMsgs(); } };
  pieces.forEach((piece, i) => {
    const u = new SpeechSynthesisUtterance(piece);
    if (voice) { u.voice = voice; u.lang = voice.lang; } else u.lang = lang;
    if (i === pieces.length - 1) u.onend = finish;
    u.onerror = (e) => { if (e.error !== 'interrupted' && e.error !== 'canceled') toast('The voice stopped. Try Read aloud again.'); finish(); };
    synth.speak(u);
  });
  if (!pieces.length) finish();
}

// ---------------------------------------------------------------- asking

/*
  The name of a new chat in "Your chats", made from its FIRST question.
  `question` is the text exactly as the user typed it: it can be very long,
  have several lines or extra spaces, or start with "Summarize ..." or
  "/only pdf ...". Return a short string (it shows on one line in the side panel).
*/
function chatTitle(question) {
  let text = question.replace(/\s+/g, ' ').trim()
    .replace(/^\/only\s+\S+\s*/i, '')                                   // "/only pdf ..." -> "..."
    .replace(/^(please|can you|could you|tell me|i want to know)\b[\s,]*/i, '')
    .replace(/[?.!\s]+$/, '');
  if (!text) return 'New chat';
  text = text[0].toUpperCase() + text.slice(1);
  if (text.length <= 32) return text;
  const cut = text.slice(0, 32);
  const space = cut.lastIndexOf(' ');
  return (space > 15 ? cut.slice(0, space) : cut).replace(/[,;:\s]+$/, '') + '…';   // cut at a whole word
}

function setBusy(value) {
  busy = value;
  const b = $('send');
  b.classList.toggle('stop', value);
  b.replaceChildren(icon(value ? 'stop' : 'send'));
  b.title = value ? 'Stop the answer' : 'Send';
  b.setAttribute('aria-label', b.title);
}

/** fresh: true for "Ask again", so the server does not send its kept answer. */
async function send(chat, m, fresh = false) {
  controller = new AbortController();
  setBusy(true);
  m.a = null; m.error = null;
  sourcesOpen.delete(m.id);
  live = { id: m.id, text: '', status: '', box: null, frame: 0 };
  $('msgs').setAttribute('aria-busy', 'true');       // screen readers wait for the full answer
  save(); renderMsgs(true);
  try {
    const r = await askStream(
      { question: m.q, conversation_id: chat.id, message_id: m.id, title: chat.title, only: m.only && m.only.length ? m.only : null, fresh },
      controller.signal, onLiveEvent);
    if (r.route === 'small_talk' && chat.title === chatTitle(m.q)) { chat.title = 'New chat'; saveTitle(chat); }   // not "Hi": wait for a real question
    m.a = { answer: r.answer, sources: r.sources.filter((s) => s.cited), warnings: r.warnings || [],
            passages: !!r.passages_only, saved: !!r.saved };   // no AI answer: only the best passages
  } catch (e) {
    if (e.name !== 'AbortError') m.error = e.message;
    else if (live.text) {                            // stopped in the middle: keep what the user has read
      m.a = { answer: finishedPart(live.text), sources: [], passages: false,
              warnings: [STOPPED] };
    } else m.error = 'You stopped this answer. Click ↻ to ask again.';
  }
  const streamed = live.text !== '';
  live = null;
  controller = null;
  setBusy(false);
  save();
  if (state.current === chat.id) {
    const s = $('msgs'), top = s.scrollTop, follow = !streamed || nearEnd();
    renderMsgs(follow);
    // The sources now appear below the text. Show the start of them, but keep the
    // last lines of the answer on the screen; if the user reads further up, stay there.
    if (streamed) s.scrollTop = follow ? Math.min(s.scrollTop, top + s.clientHeight * 0.4) : top;
  }
  $('msgs').removeAttribute('aria-busy');
  renderChats();
}

function ask() {
  const box = $('q');
  const text = box.value.trim();
  if (!text) { $('qerr').textContent = 'Write a question first.'; return; }
  if (busy) { $('qerr').textContent = 'Wait for the answer, or press Stop.'; return; }
  $('qerr').textContent = '';
  const chat = currentChat();
  const m = { id: newId(), q: text, only: [...chosen], a: null, error: null };
  chat.msgs.push(m);
  if (chat.title === 'New chat') chat.title = chatTitle(text);
  box.value = '';
  growQuestionBox();
  renderChats();
  send(chat, m);
}

function askAgain(m) {
  if (busy) { toast('Wait for the answer, or press Stop.'); return; }
  const chat = state.chats.find((c) => c.msgs.includes(m));
  if (chat) send(chat, m, true);
}

function growQuestionBox() {
  const box = $('q');
  box.style.height = 'auto';
  box.style.height = Math.min(box.scrollHeight, 154) + 'px';
}

// ---------------------------------------------------------------- layout: theme, side panel, drawer

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  document.querySelectorAll('.seg').forEach((s) => s.setAttribute('aria-checked', String(s.dataset.theme === theme)));
}

function setSideWidth(w) {
  state.sideW = Math.max(SIDE_MIN, Math.min(SIDE_MAX, Math.round(w)));
  document.documentElement.style.setProperty('--side-w', state.sideW + 'px');
}

/** The saved theme and side panel. Again in enter(): each user has settings of their own. */
function applySettings() {
  setTheme(state.theme || (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'));
  setSideWidth(state.sideW || SIDE_DEFAULT);
  app.classList.toggle('closed', !!state.sideClosed);
}

function closeDrawer() { app.classList.remove('open'); }

function closeMenus() {
  let changed = false;
  if (openMenu) { openMenu = null; changed = true; }
  $('settingsPop').hidden = true;
  if (changed) { renderDocs(); renderChats(); }
}

function setupGrip() {
  const grip = $('grip');
  grip.addEventListener('pointerdown', (e) => {
    if (narrow.matches) return;
    e.preventDefault();
    grip.setPointerCapture(e.pointerId);
    grip.classList.add('drag');
    const left = app.getBoundingClientRect().left;
    const move = (ev) => setSideWidth(ev.clientX - left);
    const up = () => {
      grip.classList.remove('drag');
      grip.removeEventListener('pointermove', move);
      grip.removeEventListener('pointerup', up);
      save();
    };
    grip.addEventListener('pointermove', move);
    grip.addEventListener('pointerup', up);
  });
  grip.addEventListener('dblclick', () => { setSideWidth(SIDE_DEFAULT); save(); });
}

// ---------------------------------------------------------------- who is it? (Phase 8.4)

/** The start screen, in front of the app. */
function showGate(message = '') {
  $('gate').hidden = false;
  app.hidden = true;
  $('gateErr').textContent = message;
  $('guest').disabled = false;
  $('guest').focus();
}

/** Open the app for this user. Chats of an earlier guest of this browser are removed: that guest is gone. */
async function enter(user, guestHours, google = false) {
  if (user.kind !== 'owner') {
    storeKey = OWNER_KEY + '.' + user.key;
    try {
      Object.keys(localStorage).filter((k) => k.startsWith(OWNER_KEY + '.') && k !== storeKey).forEach((k) => localStorage.removeItem(k));
    } catch (e) { /* blocked storage: nothing was saved */ }
    const { theme } = state;
    state = loadState();
    state.theme = state.theme || theme;
    applySettings();
    chosen.clear();
    $('account').hidden = false;
    const guest = user.kind === 'guest';
    $('accountNote').textContent = guest
      ? `You are a guest. Your files and chats are deleted when you are away for ${guestHours} hours.`
      : `Signed in as ${user.name}`;
    $('keep').hidden = !(guest && google);
    $('logout').hidden = guest;                  // a guest who signs out can never come back: only "leave"
    $('leave').textContent = guest ? 'Leave and delete my data' : 'Delete my account and data';
  }
  $('status').hidden = !user.admin;
  await loadChats();
  $('gate').hidden = true;
  app.hidden = false;
  currentChat();
  save();
  renderChats();
  renderMsgs(true);
  refreshFiles();
}

/** "4 of 15 questions used today", each time the settings open. The owner has no limits. */
async function showLimits() {
  if ($('account').hidden) return;
  try {
    const l = await api('/limits');
    const hours = l.hours_left === 1 ? '1 hour' : `${l.hours_left} hours`;
    $('limitNote').textContent = `Today: ${l.questions.used} of ${l.questions.limit} questions (new ones in ${hours}). ` +
      `Files: ${l.files.used} of ${l.files.limit}, ${l.mb.used} of ${l.mb.limit} MB.`;
  } catch (e) { $('limitNote').textContent = ''; }
}

async function openApp() {
  let me;
  try { me = await api('/me'); }
  catch (e) { me = { user: { kind: 'owner' } }; }      // no server: show the app with its usual error
  const hours = me.guest_hours;
  $('google').hidden = !me.google;
  $('gateNote').textContent = 'You start with 11 sample files about space, and you can add your own. ' +
    `As a guest you need no account, and everything is deleted when you are away for ${hours} hours.` +
    (me.google ? ' With Google, your files and chats stay. We see only your email address, never your password.' : '');
  const problem = { cancelled: 'You did not finish the sign-in.', failed: 'The sign-in with Google did not work. Try again.' }[
    new URLSearchParams(location.search).get('login')] || '';
  if (location.search) history.replaceState(null, '', '/');        // a reload must not show it again
  $('guest').addEventListener('click', async () => {
    $('guest').disabled = true;
    $('gateErr').textContent = '';
    try { await enter(await api('/guest', { method: 'POST' }), hours, me.google); }
    catch (e) { showGate(e.message); }
  });
  $('logout').addEventListener('click', async () => {
    if (controller) controller.abort();
    try { await api('/logout', { method: 'POST' }); }
    catch (e) { toast(e.message, 6000); return; }
    closeMenus(); closeDrawer();
    showGate();
  });
  $('leave').addEventListener('click', async () => {
    const ok = await confirmDialog($('leave').textContent + '?', 'Your files and all your chats are deleted now. You cannot undo this.', 'Delete all');
    if (!ok) return;
    if (controller) controller.abort();
    try { await api('/leave', { method: 'POST' }); }
    catch (e) { toast(e.message, 6000); return; }
    try { localStorage.removeItem(storeKey); } catch (e) { /* blocked storage */ }
    closeMenus(); closeDrawer();
    showGate('Your files and chats are deleted.');
  });
  if (!me.user) { showGate(problem); return; }
  await enter(me.user, hours, me.google);
  if (problem) toast(problem, 6000);
}

// ---------------------------------------------------------------- start

function start() {
  document.querySelectorAll('[data-icon]').forEach((e) => e.prepend(icon(e.dataset.icon)));

  applySettings();

  $('newChat').addEventListener('click', newChat);
  $('newChat2').addEventListener('click', newChat);
  $('upload').addEventListener('click', () => $('fileIn').click());
  $('fileIn').addEventListener('change', () => { const f = $('fileIn').files[0]; $('fileIn').value = ''; uploadFile(f); });
  $('find').addEventListener('input', () => { openMenu = null; renderChats(); });
  $('clearAll').addEventListener('click', (e) => { e.stopPropagation(); clearAll(); });

  $('settings').addEventListener('click', (e) => { e.stopPropagation(); const p = $('settingsPop'); p.hidden = !p.hidden; if (!p.hidden) showLimits(); });
  $('settingsPop').addEventListener('click', (e) => e.stopPropagation());
  document.querySelectorAll('.seg').forEach((s) => s.addEventListener('click', () => { state.theme = s.dataset.theme; setTheme(state.theme); save(); }));

  $('hideSide').addEventListener('click', () => { app.classList.add('closed'); state.sideClosed = true; save(); });
  $('showSide').addEventListener('click', () => { app.classList.remove('closed'); state.sideClosed = false; setSideWidth(SIDE_DEFAULT); save(); });
  $('menuBtn').addEventListener('click', () => app.classList.add('open'));
  $('closeDrawer').addEventListener('click', closeDrawer);
  $('shade').addEventListener('click', closeDrawer);
  narrow.addEventListener('change', closeDrawer);
  setupGrip();

  $('send').addEventListener('click', () => { if (busy && controller) controller.abort(); else ask(); });
  $('q').addEventListener('input', () => { $('qerr').textContent = ''; growQuestionBox(); });
  $('q').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); ask(); }   // Shift+Enter: new line
  });

  document.addEventListener('click', closeMenus);
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') { closeMenus(); closeDrawer(); } });

  openApp();
}

start();
