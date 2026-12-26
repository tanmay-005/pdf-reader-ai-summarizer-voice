/*
  PHASE 8.6: THE STATUS PAGE
  GET /stats every minute, and draw it. As in app.js, all text goes to the page
  with textContent, never with innerHTML.
*/
'use strict';

const $ = (id) => document.getElementById(id);
document.documentElement.dataset.theme = matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';

function el(tag, className, text) {
  const e = document.createElement(tag);
  if (className) e.className = className;
  if (text !== undefined) e.textContent = text;
  return e;
}

const PARTS = {
  database: 'The database does not work.',
  disk: 'The disk is almost full, so nobody can add files.',
  answers: 'The last questions all failed. Look at the problems below.',
};
const shortDay = (iso) => new Date(iso + 'T12:00').toLocaleDateString('en-GB', { day: 'numeric', month: 'short' });
const many = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
const seconds = (s) => (s === null ? '–' : `${s} s`);

function drawState(health) {
  const bad = Object.keys(health).filter((k) => health[k] !== 'ok');
  $('state').className = bad.length ? 'state bad' : 'state';
  $('state').textContent = bad.length ? '⚠ ' + bad.map((k) => PARTS[k] || k).join(' ') : '✓ Everything works.';
}

function tile(label, value, note) {
  const t = el('div', 'tile');
  t.append(el('div', 'small muted', label), el('div', 'value', value), el('div', 'small muted', note));
  return t;
}

function drawTiles({ today, answer_seconds: a }) {
  const hours = many(today.hours_left, 'hour');
  const calls = tile('Gemini calls today', String(today.calls),
    today.calls_limit ? `of ${today.calls_limit}, new ones in ${hours}` : `new ones in ${hours}`);
  if (today.calls_limit) {
    const share = Math.min(1, today.calls / today.calls_limit);
    const meter = el('div', share >= 0.9 ? 'meter full' : 'meter'), fill = el('div');
    fill.style.width = `${share * 100}%`;
    meter.append(fill);
    calls.append(meter);
  }
  $('tiles').replaceChildren(
    tile('Questions today', String(today.questions), `${many(today.guest, 'new guest')}, ${many(today.accounts, 'new account')}`),
    calls,
    tile('Not answered today', String(today.failed), `and ${today.limit} stopped by a limit`),
    tile('Typical answer time', seconds(a.typical), a.answers ? `the slow ones: ${seconds(a.slow)} (${a.days} days)` : 'no answers yet'));
}

function drawChart(days) {
  const top = Math.max(...days.map((d) => d.questions), 1);
  const highest = days.findIndex((d) => d.questions === top);
  $('chart').replaceChildren(...days.map((d, i) => {
    const slot = el('div', 'slot');
    slot.tabIndex = 0;
    const height = (d.questions / top) * 100;
    if (d.questions) {
      const bar = el('div', 'bar');
      bar.style.height = `max(3px, ${height}%)`;
      slot.append(bar);
    }
    // Numbers only on the highest day and on today; the others are in the tooltip and the table
    if (d.questions && (i === highest || i === days.length - 1)) {
      const label = el('div', 'bar-label', String(d.questions));
      label.style.bottom = `calc(max(3px, ${height}%) + 2px)`;
      slot.append(label);
    }
    slot.append(el('div', 'day', i === days.length - 1 ? 'Today' : shortDay(d.day)));
    const text = many(d.questions, 'question');
    const more = `${shortDay(d.day)}: ${d.failed} not answered, ${d.limit} stopped by a limit`;
    slot.setAttribute('role', 'img');
    slot.setAttribute('aria-label', `${text}, ${more}`);
    const show = () => {
      const tip = $('tip'), box = slot.getBoundingClientRect();
      tip.replaceChildren(el('b', null, text), el('span', 'muted', more));
      tip.hidden = false;
      tip.style.left = `${Math.max(8, Math.min(innerWidth - tip.offsetWidth - 8, box.left + box.width / 2 - tip.offsetWidth / 2))}px`;
      tip.style.top = `${Math.max(8, box.top - tip.offsetHeight)}px`;
    };
    const hide = () => { $('tip').hidden = true; };
    slot.addEventListener('pointerenter', show);
    slot.addEventListener('focus', show);
    slot.addEventListener('pointerleave', hide);
    slot.addEventListener('blur', hide);
    return slot;
  }));
}

/** columns: [title, function of a row, is a number] */
function drawTable(table, columns, rows) {
  const line = (tag, texts) => {
    const tr = el('tr');
    texts.forEach((text, i) => tr.append(el(tag, columns[i][2] ? 'n' : '', text)));
    return tr;
  };
  const head = el('thead'), body = el('tbody');
  head.append(line('th', columns.map((c) => c[0])));
  body.append(...rows.map((r) => line('td', columns.map((c) => String(c[1](r))))));
  table.replaceChildren(head, body);
}

function draw(s) {
  drawState(s.health);
  drawTiles(s);
  drawChart(s.days);
  drawTable($('table'), [
    ['Day', (d) => shortDay(d.day)], ['Questions', (d) => d.questions, true], ['Not answered', (d) => d.failed, true],
    ['Stopped by a limit', (d) => d.limit, true], ['Gemini calls', (d) => d.calls, true],
    ['New guests', (d) => d.guest, true], ['Files added', (d) => d.upload, true],
    ['Typical time', (d) => seconds(d.seconds), true]], [...s.days].reverse());
  $('noProblems').hidden = s.problems.length > 0;
  $('problems').hidden = !s.problems.length;
  drawTable($('problems'), [
    ['Time', (p) => new Date(p.time).toLocaleString('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })],
    ['Error number', (p) => p.id], ['Event', (p) => p.event], ['What', (p) => p.what], ['Where in the code', (p) => p.where]], s.problems);
  const facts = [`Running since ${new Date(s.running_since).toLocaleString('en-GB', { dateStyle: 'medium', timeStyle: 'short' })}`,
    `${(s.disk_free_mb / 1024).toFixed(1)} GB free on the disk`];
  if (s.users) facts.push(`${many(s.users.accounts, 'account')} and ${many(s.users.guests, 'guest')} now`);
  if (!s.log) facts.push('the log is off, so most numbers are missing');
  $('facts').textContent = facts.join(' · ') + '. A day here is a day of Google: it starts at midnight in California.';
}

async function refresh() {
  try {
    const r = await fetch('/stats');
    if (!r.ok) throw new Error();
    draw(await r.json());
  } catch (e) {
    $('state').className = 'state bad';
    $('state').textContent = '⚠ The server does not answer, or you are signed out. The numbers below can be old.';
  }
}

refresh();
setInterval(refresh, 60_000);
