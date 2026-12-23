"use strict";
// 三個畫面（挑戰、解題、重播）各有自己的棋盤與狀態，互不影響。
// 備援檔 A10_Replay.html 會先放好 window.A10_DATA，此時不連線，只播放保存的紀錄。

const SAVED = window.A10_DATA || null;
const N = 19, COLS = "ABCDEFGHIJKLMNOPQRS", STEP = 30, PAD = 40; // 不跳過 I，第 1 列在最下面
const CELL = /^[A-S](1[0-9]|[1-9])$/;
const SIDE_TEXT = { black: "黑棋", white: "白棋" };
const MODE_TEXT = { V5: "單獨上場", "V5-assisted": "＋ 軍師" };
// 簡報與報告使用的正式名稱，放在「技術細節」裡對照
const BASE = "A"; // 微調前的模型。答案是事先錄好的，只在「考考 V5」出現
const MODE_NOTE = {
  A: "微調前：原本的 Qwen3.8-27B，題目、提示詞與合法座標限制都和 V5 相同。回答上限是 1,000 token，V5 是 300。",
  V5: "V5 自選模式：模型自己選點，程式只排除不合法的座標。",
  "V5-assisted": "V5 輔助模式：模型先提案，搜尋程式（畫面上的軍師）檢查後保留或改下。",
};
const STORE = "a10-v5-challenge";
const SLOW = 15, GIVE_UP = 30; // 等待秒數：先提醒，再停止等待
const $ = (id) => document.getElementById(id);
const other = (side) => (side === "black" ? "white" : "black");
const uid = () => `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
const sameCells = (a, b) => a.length === b.length && a.every((x) => b.includes(x));

function h(tag, cls, ...kids) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  e.append(...kids.filter((k) => k !== null && k !== undefined && k !== false));
  return e;
}
function button(text, onClick, cls) {
  const b = h("button", cls, text);
  b.type = "button";
  b.addEventListener("click", onClick);
  return b;
}
function press(group, active) { // 標示目前選取的按鈕
  for (const b of group.children) b.setAttribute("aria-pressed", String(b.dataset.key === String(active)));
}

// ───── 棋盤 ─────
function svg(tag, attrs, parent, text) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}
const xy = (n) => [PAD + COLS.indexOf(n[0]) * STEP, PAD + (N - Number(n.slice(1))) * STEP];

class BoardView {
  constructor(host, onPick) {
    this.root = svg("svg", { viewBox: "0 0 620 620", role: "img", "aria-label": "六子棋棋盤，19 乘 19" }, host);
    const end = PAD + (N - 1) * STEP;
    svg("rect", { width: 620, height: 620, fill: "var(--board)" }, this.root);
    for (let i = 0; i < N; i++) {
      const p = PAD + i * STEP;
      svg("line", { x1: PAD, y1: p, x2: end, y2: p, class: "grid-line" }, this.root);
      svg("line", { x1: p, y1: PAD, x2: p, y2: end, class: "grid-line" }, this.root);
      for (const q of [15, 605]) {
        svg("text", { x: p, y: q, class: "coord" }, this.root, COLS[i]);
        svg("text", { x: q, y: p, class: "coord" }, this.root, String(N - i));
      }
    }
    for (const x of [3, 9, 15]) for (const y of [3, 9, 15])
      svg("circle", { cx: PAD + x * STEP, cy: PAD + y * STEP, r: 3.5, fill: "var(--board-line)" }, this.root);
    this.marks = svg("g", {}, this.root);
    this.spots = svg("g", {}, this.root);
    for (let r = 1; r <= N; r++) for (const c of COLS) {
      const [cx, cy] = xy(c + r);
      svg("title", {}, svg("circle", { cx, cy, r: 14, class: "spot", "data-cell": c + r }, this.spots), c + r);
    }
    this.spots.addEventListener("click", (e) => {
      const cell = e.target.closest("[data-cell]");
      if (cell && !this.root.classList.contains("locked")) onPick(cell.dataset.cell);
    });
    this.drawn = null; // 上次畫過的棋子。只有新下的子才播放動畫
  }

  // d：black、white 是棋子，其餘是標記，都是座標陣列（threats 是整條線）
  draw(d) {
    const g = this.marks, now = new Set();
    g.replaceChildren();
    const ring = (n, cls, r = 16) => { const [cx, cy] = xy(n); svg("circle", { cx, cy, r, class: cls }, g); };
    const line = (cells, cls, to = g) => {
      const at = cells.map(xy).sort((a, b) => a[0] - b[0] || a[1] - b[1]), [a, b] = [at[0], at[at.length - 1]];
      svg("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], class: cls }, to);
    };
    let fresh = 0;
    // 只有剛下的一兩顆才播放動畫。換題或跳到別的局面時，整盤直接顯示
    const added = this.drawn && this.drawn.size ? ["black", "white"].flatMap((side) => d[side].filter((n) => !this.drawn.has(side + n))).length : 0;
    const stone = (n, side) => {
      const key = side + n, isNew = added > 0 && added <= 2 && !this.drawn.has(key);
      now.add(key);
      ring(n, `s-${side}${isNew ? " new" : ""}`, 13);
      if (isNew) g.lastChild.style.setProperty("--i", fresh++); // 兩子先後落下，看得出是兩顆
    };
    const faint = svg("g", { class: "threats" }, g);
    for (const cells of d.threats || []) line(cells, "threat-line", faint);
    for (const cells of d.chances || []) line(cells, "threat-line mine", faint);
    if (d.line && d.line.length) line(d.line, "win-line");
    for (const side of ["black", "white"]) for (const n of d[side]) stone(n, side);
    for (const n of d.ghost || []) {
      const [x, y] = xy(n);
      ring(n, "ghost", 13);
      svg("text", { x, y, class: "ghost-text" }, g, "✕");
    }
    for (const n of d.pending || []) ring(n, "pending-ring");
    for (const n of d.changed || []) ring(n, "changed-ring");
    for (const n of d.defense || []) ring(n, "defense-ring");
    (d.line || []).forEach((n, i) => {
      ring(n, `win-ring${d.celebrate ? " now" : ""}`, 15);
      g.lastChild.style.setProperty("--i", i);
    });
    for (const n of d.last || []) ring(n, `last-dot${d.lastMine ? " mine" : ""}`, 4.5);
    this.drawn = now;
    const used = new Set([...d.black, ...d.white]);
    for (const s of this.spots.children) s.classList.toggle("taken", used.has(s.dataset.cell));
    this.root.classList.toggle("locked", Boolean(d.locked));
  }
}

function stonesOf(turns) {
  const out = { black: [], white: [] };
  for (const t of turns) out[t.side].push(...t.cells);
  return out;
}
// 搜尋改下時，標出被換掉的提案與換上的著手
function shiftMarks(info) {
  if (!info || !info.override) return {};
  return { ghost: info.proposal.filter((x) => !info.move.includes(x)), changed: info.move.filter((x) => !info.proposal.includes(x)) };
}

// ───── 看懂局面 ─────
// 全部由規則計算，不使用模型的說法。六格的視窗裡只有同一方的棋子，才有機會連成六子
const WINDOWS = [];
for (let x = 0; x < N; x++) for (let y = 1; y <= N; y++) for (const [dx, dy] of [[1, 0], [0, 1], [1, 1], [1, -1]]) {
  const ex = x + dx * 5, ey = y + dy * 5;
  if (ex < N && ey >= 1 && ey <= N) WINDOWS.push([0, 1, 2, 3, 4, 5].map((i) => COLS[x + dx * i] + (y + dy * i)));
}
// left：離獲勝最少還差幾顆。hot：兩顆以內就能連成的線
function survey(stones, side) {
  const own = new Set(stones[side]), foe = new Set(stones[other(side)]), hot = [];
  let best = 0;
  for (const cells of WINDOWS) {
    if (cells.some((n) => foe.has(n))) continue;
    const gaps = cells.filter((n) => !own.has(n));
    best = Math.max(best, 6 - gaps.length);
    if (gaps.length <= 2) hot.push({ cells, gaps });
  }
  return { left: 6 - best, hot };
}
// 最少要下幾顆才能擋住全部的線。超過兩顆就擋不完（回傳 3）
function toBlock(hot) {
  if (!hot.length) return 0;
  const spots = [...new Set(hot.flatMap((w) => w.gaps))], stops = (...at) => hot.every((w) => w.gaps.some((n) => at.includes(n)));
  if (spots.some((a) => stops(a))) return 1;
  return spots.some((a) => spots.some((b) => stops(a, b))) ? 2 : 3;
}
const add = (stones, side, cells) => ({ ...stones, [side]: stones[side].concat(cells) });
// 用一句話說明這一手做了什麼。foe 是對手的稱呼
function describe(before, side, cells, foe) {
  const after = add(before, side, cells), me0 = survey(before, side), me = survey(after, side);
  const danger = survey(before, other(side)), left = survey(after, other(side)), need = toBlock(me.hot);
  if (me.left <= 0) return { kind: "win", head: "連成 6 顆，獲勝！", sub: "" };
  if (me0.left <= cells.length) return { kind: "oops", head: "錯過了獲勝的機會", sub: "其實這一手就能連成 6 顆。" };
  if (left.hot.length) return { kind: "oops", head: "沒有完全擋住", sub: `${foe}再 ${left.left} 顆就贏了。` };
  if (need > 2) return { kind: "force", head: "做出擋不完的連線", sub: `${foe}一次只能下 2 顆，擋不完。` };
  if (danger.hot.length) return need
    ? { kind: "counter", head: "擋住對手，同時進攻", sub: `換${foe}要防守了。` }
    : { kind: "block", head: "擋住對手的連線", sub: `不擋的話，${foe}再 ${danger.left} 顆就贏了。` };
  if (need) return { kind: "attack", head: `進攻！再 ${me.left} 顆就贏`, sub: `${foe}現在一定要擋。` };
  return { kind: "build", head: "先布局，把棋連起來", sub: "目前還沒有人快要連成 6 顆。" };
}
const ICONS = {
  win: "M7 4h10v5a5 5 0 0 1-10 0zM7 6H4c0 3 1 4 3 4M17 6h3c0 3-1 4-3 4M12 14v4M8 20h8",
  force: "M13 3L5 14h6l-1 7 8-11h-6z", attack: "M13 3L5 14h6l-1 7 8-11h-6z",
  block: "M12 3l7 3v5c0 5-3 8-7 10-4-2-7-5-7-10V6z", counter: "M12 3l7 3v5c0 5-3 8-7 10-4-2-7-5-7-10V6z",
  build: "M4 4h7v7H4zM13 13h7v7h-7zM16.500 4v7M13 7.500h7", oops: "M12 4v9M12 18v.5",
};
function actLine(act) {
  const s = svg("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" });
  svg("path", { d: ICONS[act.kind] }, s);
  return h("div", `act ${act.kind}`, s, h("div", "", h("b", "", act.head), act.sub ? h("span", "", act.sub) : null));
}

// ───── 頭像 ─────
// 圖案都是固定的字串，不含任何外部資料
const EYES = {
  idle: (c) => `<g class="eyes"><circle class="eye" cx="18" cy="25" r="3.600" fill="${c}"/><circle class="eye" cx="30" cy="25" r="3.600" fill="${c}"/></g>`,
  happy: (c) => `<g fill="none" stroke="${c}" stroke-width="2.800" stroke-linecap="round"><path d="M14.500 26q3.500-5 7 0M26.500 26q3.500-5 7 0"/><path d="M20 30.500q4 3.500 8 0" stroke-width="2.200"/></g>`,
  worry: (c) => `<g fill="${c}"><circle cx="18" cy="26" r="2.800"/><circle cx="30" cy="26" r="2.800"/></g><path d="M13.500 21l6-2M34.500 21l-6-2" stroke="${c}" stroke-width="2.200" stroke-linecap="round"/>`,
  sad: (c) => `<g fill="none" stroke="${c}" stroke-width="2.800" stroke-linecap="round"><path d="M14.500 23l6 4M20.500 23l-6 4M27.500 23l6 4M33.500 23l-6 4"/><path d="M20 32q4-3.500 8 0" stroke-width="2.200"/></g>`,
  cool: () => `<path d="M11 21h26l-1.500 7.500q-1 2-5 2t-5.500-6h-2q-1.500 6-5.500 6t-5-2z" fill="#15110f"/><path d="M15 23.500l4 4M28 23.500l4 4" stroke="#fff" stroke-width="1.500" stroke-linecap="round"/><path d="M20 33.500q5 3 9-1" fill="none" stroke="#fff" stroke-width="2.200" stroke-linecap="round"/>`,
};
const HEADS = {
  v5: (e, mood) => `<path d="M24 9V4" stroke="#ff9068" stroke-width="3"/><circle cx="24" cy="4" r="3" fill="#ffd061"/><rect x="1" y="20" width="5" height="11" rx="2.500" fill="#d9683f"/><rect x="42" y="20" width="5" height="11" rx="2.500" fill="#d9683f"/><rect x="4" y="9" width="40" height="34" rx="12" fill="#ff9068"/><rect x="9" y="15" width="30" height="21" rx="9" fill="${mood === "cool" ? "#ff9068" : "#2b1710"}"/>${e}`,
  base: (e) => `<path d="M24 9V4" stroke="#8f877c" stroke-width="3"/><circle cx="24" cy="4" r="3" fill="#6f685f"/><rect x="1" y="20" width="5" height="11" rx="2.500" fill="#6f685f"/><rect x="42" y="20" width="5" height="11" rx="2.500" fill="#6f685f"/><rect x="4" y="9" width="40" height="34" rx="12" fill="#a79f93"/><rect x="9" y="15" width="30" height="21" rx="9" fill="#24211e"/>${e}`,
  aide: (e) => `<rect x="5" y="10" width="38" height="33" rx="14" fill="#82baff"/><path d="M8 17L11 3h26l3 14z" fill="#234a7c"/><path d="M18 3v13M30 3v13" stroke="#82baff" stroke-width="1.600"/><rect x="4" y="14" width="40" height="5" rx="2.500" fill="#ffd061"/>${e}<path d="M12.500 25a5.500 5.500 0 1 0 11 0 5.500 5.500 0 1 0-11 0M24.500 25a5.500 5.500 0 1 0 11 0 5.500 5.500 0 1 0-11 0" fill="none" stroke="#234a7c" stroke-width="1.800"/><path d="M20 34q4 3 8 0" fill="none" stroke="#234a7c" stroke-width="2.400" stroke-linecap="round"/><path d="M21 42h6l-3 6z" fill="#234a7c"/>`,
  you: (e, mood) => `<rect x="2" y="2" width="44" height="44" rx="14" fill="#86cf5f"/><rect x="8" y="9" width="32" height="32" rx="15" fill="#fff3d9"/><path d="M8 24Q7 6 24 6t16 18Q38 15 29 14 20 19 8 24z" fill="#33521f"/>${e}${mood === "idle" ? '<path d="M20 32.500q4 3 8 0" fill="none" stroke="#1c3510" stroke-width="2.200" stroke-linecap="round"/>' : ""}`,
  bot: (e) => `<rect x="4" y="8" width="40" height="34" rx="6" fill="#ffd061"/><path d="M12 42v4M36 42v4" stroke="#a87b16" stroke-width="4"/>${e}`,
};
const INK = { v5: "#fff", base: "#e4ddd2", aide: "#12294a", you: "#1c3510", bot: "#4a3500" };
function face(kind, mood = "idle") {
  const s = svg("svg", { viewBox: "0 0 48 48", class: `face${mood === "thinking" ? " thinking" : ""}`, "aria-hidden": "true" });
  s.innerHTML = HEADS[kind]((EYES[mood] || EYES.idle)(INK[kind]), mood);
  return s;
}
// 棋手名牌。六個圓點是「目前最好的一條線上有幾顆」，看得出誰快贏了
function player(box, p) {
  const key = JSON.stringify(p);
  if (box.dataset.key === key) return;
  box.dataset.key = key;
  box.className = `player ${p.kind}${p.active ? " active" : ""}`;
  const left = Math.max(0, p.left), pips = h("div", "pips", ...[0, 1, 2, 3, 4, 5].map((i) => h("i", i < 6 - left ? "on" : "")));
  pips.setAttribute("aria-hidden", "true");
  box.replaceChildren(face(p.kind, p.mood), h("div", "who", h("b", "", p.name, h("i", `stone ${p.side}`)), h("span", "", p.tag)),
    h("div", `race${left <= 2 ? " near" : ""}`, pips, left ? `還差 ${left} 顆` : "連成 6 顆！"));
}

// ───── V5 與軍師的對話 ─────
// 軍師（搜尋程式）換掉落子的原因，用沒學過六子棋也看得懂的說法
const WHY = {
  win: "這樣下就直接連成 6 顆！",
  block: "這裡不擋住，對手下一手就贏了。",
  force: "這樣下，對手用 2 顆也擋不完，下一手就能贏。",
  prevent: "先守這裡，不然對手下一手會做出擋不完的棋。",
  develop: "這裡能多連幾顆，也能限制對手。",
  attack: "這樣下，對手就得先防守。",
  counter: "擋住對手，同時逼對手防守。",
  chain: "連續進攻：就算對手這次全擋住，下一手還是能做出擋不完的棋。",
};
let textOpen = false; // 技術細節是否展開，保持使用者的選擇
const chips = (cells, cls = "") => cells.map((n) => h("span", `chip ${cls}`, n));
function bubble(kind, name, ...kids) {
  return h("div", `msg ${kind}`, face(kind), h("div", "say", h("span", "name", name), ...kids));
}
function decision(info, mode, meta) {
  const box = document.createDocumentFragment(), changed = Boolean(info.override);
  const out = info.proposal.filter((x) => !info.move.includes(x)), into = info.move.filter((x) => !info.proposal.includes(x));
  const why = (/理由[：:]\s*([^\n]+)/.exec(info.model_text || "") || [])[1];
  box.append(bubble("v5", "V5（AI）", h("div", "", changed ? "我想下 " : "我下 ", ...info.proposal.map((n) => chips([n], out.includes(n) ? "out" : "")[0])),
    why ? h("p", "quote", why) : null));
  if (mode === "V5-assisted") box.append(changed
    ? bubble("aide", "軍師（搜尋程式）", h("div", "", "換掉 ", ...chips(out, "out"), "，改下 ", ...chips(into, "in")), h("p", "quote", WHY[info.override] || info.reason || ""))
    : bubble("aide", "軍師（搜尋程式）", "我檢查過了，就照 V5 的下。"));
  if (info.decode_adjusted) box.append(h("p", "notice warn",
    info.forced_line ? "V5 沒有寫出下在哪裡，程式請它補選了座標。V5 的說明可能和實際落子不同。" : "V5 原本寫的座標不合規則，程式請它重選了。V5 的說明可能和實際落子不同。"));
  const d = h("details", "", h("summary", "", "技術細節"), h("p", "meta", MODE_NOTE[mode]), meta ? h("p", "meta", meta) : null,
    info.model_text ? h("p", "model-text", info.model_text) : h("p", "meta", "這一手沒有模型說明。"),
    h("p", "meta", "V5 的理由由 AI 生成，不一定正確。上方的標題由程式依規則判斷。"));
  d.open = textOpen;
  d.addEventListener("toggle", () => { textOpen = d.open; });
  box.append(d);
  return box;
}
// 微調前的模型保存的答案。它常常寫到上限還沒選好，所以引用最後幾句，看得出停在哪裡
function beforeTuning(info) {
  const box = document.createDocumentFragment(), text = info.model_text.split("\n落子：")[0];
  const lines = text.split("\n").map((x) => x.replace(/^[\s*]+/, "").replace(/\*\*/g, "")).filter(Boolean);
  let tail = lines.pop() || "";
  while (lines.length && tail.length < 45) tail = `${lines.pop()} ${tail}`;
  box.append(bubble("base", "微調前（原本的模型）", h("div", "", "我下 ", ...chips(info.move)), h("p", "quote", info.forced_line ? `……${tail}……` : tail)),
    info.forced_line ? h("p", "meta", `寫到長度上限（${info.token_limit.toLocaleString("en-US")} token）還沒選好，程式請它立刻作答。用了 ${info.seconds.toFixed(1)} 秒。`)
      : h("p", "meta", `用了 ${info.seconds.toFixed(1)} 秒。`));
  const d = h("details", "", h("summary", "", "技術細節"), h("p", "meta", MODE_NOTE[BASE]), h("p", "model-text", info.model_text));
  d.open = textOpen;
  d.addEventListener("toggle", () => { textOpen = d.open; });
  box.append(d);
  return box;
}
// V5 作答時，把它正在寫的原文直接顯示出來。寫完後換成整理過的說明
function showWriting(card, wait) {
  if (card.dataset.key !== wait.id) {
    card.dataset.key = wait.id;
    card.replaceChildren(h("div", "msg v5", face("v5", "thinking"), h("div", "say", h("span", "name", "V5（AI）正在作答"), h("div", "live"))));
    card.classList.remove("old");
  }
  const lines = wait.text.split("\n").filter(Boolean).map((line) => {
    const [, label, rest] = /^([^：]{1,12}：)?(.*)$/.exec(line);
    return h("p", label === "落子：" ? "move" : "", label ? h("b", "", label) : null, rest);
  });
  if (lines.length) lines[lines.length - 1].append(h("i", "caret"));
  card.querySelector(".live").replaceChildren(...lines);
  card.scrollTop = card.scrollHeight;
}

// ───── 慶祝效果 ─────
const calm = window.matchMedia("(prefers-reduced-motion: reduce)");
let fxRun = 0;
function stopFx() {
  fxRun++;
  $("fx").style.display = "none";
}
// 贏了灑彩帶，輸了下棋子雨。粒子落完就停止，不擋住任何按鈕
function celebrate(kind) {
  stopFx();
  if (calm.matches) return;
  const run = fxRun, c = $("fx"), g = c.getContext("2d"), scale = Math.min(window.devicePixelRatio || 1, 2);
  const w = window.innerWidth, ht = window.innerHeight, rnd = (a, b) => a + Math.random() * (b - a), unit = Math.min(w, ht);
  c.width = w * scale;
  c.height = ht * scale;
  c.style.display = "block";
  g.scale(scale, scale);
  const colors = ["#86cf5f", "#ffd061", "#ff9068", "#82baff", "#f6f2ea"];
  const bits = kind === "win"
    ? Array.from({ length: 190 }, (_, i) => { // 從左右下角往中間噴
      const left = i % 2, a = rnd(0.95, 1.45), v = rnd(0.9, 2) * unit;
      return { x: left ? 0 : w, y: ht * 0.92, vx: (left ? 1 : -1) * Math.cos(a) * v * 1.25, vy: -Math.sin(a) * v, r: rnd(5, 11), spin: rnd(-9, 9), a: rnd(0, 6), color: colors[i % 5], wait: i > 110 ? 0.55 : 0, round: i % 6 === 0 };
    })
    : Array.from({ length: 80 }, (_, i) => ({ x: rnd(0, w), y: -rnd(20, 60), vx: rnd(-70, 70), vy: rnd(0, 120), r: rnd(0.014, 0.024) * unit, stone: i % 2 ? "#0d0c0b" : "#fbfbf9", wait: rnd(0, 1.7) }));
  const life = kind === "win" ? 4.6 : 4.8, start = performance.now();
  let last = start;
  const frame = (now) => {
    if (run !== fxRun) return;
    const t = (now - start) / 1000, dt = Math.min(0.033, (now - last) / 1000);
    last = now;
    g.clearRect(0, 0, w, ht);
    if (t > life) return stopFx();
    g.globalAlpha = Math.min(1, (life - t) / 0.7);
    for (const b of bits) {
      if (t < b.wait) continue;
      if (b.stone) {
        b.vy += unit * 2.6 * dt;
        b.x += b.vx * dt;
        b.y += b.vy * dt;
        if (b.y > ht - b.r) { b.y = ht - b.r; b.vy *= -0.55; b.vx *= 0.9; }
        g.beginPath();
        g.arc(b.x, b.y, b.r, 0, 7);
        g.fillStyle = b.stone;
        g.fill();
        g.strokeStyle = "#8b857b";
        g.stroke();
      } else {
        const drag = 1 - 1.5 * dt;
        b.vx *= drag;
        b.vy = b.vy * drag + unit * 1.15 * dt;
        b.x += b.vx * dt;
        b.y += b.vy * dt;
        b.a += b.spin * dt;
        g.save();
        g.translate(b.x, b.y);
        g.rotate(b.a);
        g.fillStyle = b.color;
        if (b.round) { g.beginPath(); g.arc(0, 0, b.r * 0.6, 0, 7); g.fill(); } else g.fillRect(-b.r / 2, -b.r * Math.cos(b.a * 1.7), b.r, b.r * 2 * Math.cos(b.a * 1.7));
        g.restore();
      }
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

// ───── 與伺服器溝通 ─────
async function api(path, body, signal) {
  let res, data;
  try {
    res = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal } : { signal });
    data = await res.json();
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw Object.assign(new Error("連不上 V5 服務，請確認啟動視窗還開著。"), { status: 0 });
  }
  if (!res.ok) throw Object.assign(new Error(data.error || `伺服器回應 ${res.status}`), { status: res.status });
  return data;
}
// 送出一次需要模型計算的請求。owner 是發出請求的狀態，同時只能等一個回應。
// check 確認回應屬於目前的局面；重新開始、停止等待之後才到的回應都會被丟掉。
// typed 在 V5 多寫了一段文字時呼叫，只更新說明卡，不重畫棋盤。
async function ask(owner, path, body, check, apply, redraw, typed) {
  const wait = { id: uid(), start: Date.now(), control: new AbortController(), queued: false };
  const live = () => owner.wait === wait;
  owner.wait = wait;
  owner.failed = null;
  wait.timer = setInterval(() => {
    if (Date.now() - wait.start >= GIVE_UP * 1000) stopWait(owner, `等了 ${GIVE_UP} 秒沒有回應，已停止等待。棋局沒有改變。`);
    redraw();
  }, 1000);
  redraw();
  follow(wait, live, typed);
  try {
    for (;;) {
      try {
        const data = await api(path, { ...body, request_id: wait.id }, wait.control.signal);
        if (!live()) return;
        if (data.request_id !== wait.id || !check(data)) throw new Error("回應與目前的局面不符，沒有套用。");
        endWait(owner);
        apply(data);
        break;
      } catch (e) {
        if (!live()) return;
        if (e.status !== 409) throw e;
        wait.queued = true; // V5 還在載入或計算別的局面，稍後再問，不會重複排入計算
        await new Promise((r) => setTimeout(r, 700));
        if (!live()) return;
      }
    }
  } catch (e) {
    if (!live()) return;
    endWait(owner);
    owner.failed = e.message;
    if (e.status === 0) { // 斷線時立刻更新右上角的狀態，不等下一次詢問
      service = { phase: "down" };
      showService();
    }
  }
  redraw();
}
// 每 0.1 秒問一次 V5 寫到哪裡。這裡失敗也不影響棋局，落子仍以正式的回應為準
async function follow(wait, live, typed) {
  while (live()) {
    await new Promise((r) => setTimeout(r, 100));
    if (!live()) return;
    try {
      const { text } = await api("/api/writing", { request_id: wait.id }, wait.control.signal);
      if (live() && text && text !== wait.text) {
        wait.text = text;
        typed(wait);
      }
    } catch { /* 下一次再問 */ }
  }
}
function endWait(owner) {
  if (owner.wait) clearInterval(owner.wait.timer);
  owner.wait = null;
}
function stopWait(owner, message) {
  if (!owner.wait) return;
  owner.wait.control.abort();
  endWait(owner);
  owner.failed = message || null;
}
// 等待中的狀態列。秒數不讓螢幕閱讀器每秒重念
function waiting(owner, redraw) {
  const s = Math.floor((Date.now() - owner.wait.start) / 1000), clock = h("span", "", `${s} 秒`);
  clock.setAttribute("aria-hidden", "true");
  const dots = h("span", "dots", h("i"), h("i"), h("i"));
  const out = [owner.wait.queued ? "等 V5 準備好" : "V5 思考中", dots, clock,
    button("停止等待", () => { stopWait(owner, "已停止等待。棋局沒有改變。"); redraw(); }),
    h("small", "", s >= SLOW ? "仍在計算。可以繼續等，或先看「精彩棋局」。" : owner.wait.text ? "V5 正在邊想邊寫，寫完就作答" : "V5 正在看棋盤，通常 6 秒左右就會下")];
  return out;
}
function showError(box, message, ...actions) {
  box.hidden = !message;
  box.replaceChildren(...(message ? [h("span", "", message), ...actions] : []));
}
// 內容沒變就不更新，避免等待中的按鈕每秒重建而點不到
function setStatus(box, kids) {
  const next = h("div", "", ...kids);
  const stop = box.querySelector("button"), again = next.querySelector("button");
  if (stop && again && stop.textContent === again.textContent && box.childNodes.length === next.childNodes.length) {
    [...next.childNodes].forEach((node, i) => { if (node !== again && box.childNodes[i].textContent !== node.textContent) box.childNodes[i].replaceWith(node.cloneNode(true)); });
  } else if (box.innerHTML !== next.innerHTML) box.replaceChildren(...next.childNodes);
}

// ───── 服務狀態 ─────
let service = { phase: "offline" };
function showService() {
  const text = { loading: "V5 載入中", warming: "V5 暖身中", ready: "V5 已就緒", down: "連不上 V5" }[service.phase];
  const box = $("service"), label = SAVED ? "離線備援" : service.test ? "測試模式（沒有 V5）" : text;
  if (box.textContent !== label) box.textContent = label;
  box.classList.toggle("on", service.phase === "ready" && !service.test);
  box.classList.toggle("bad", service.phase === "down" || Boolean(service.test));
}
async function poll() {
  const before = service.phase;
  try { service = await api("/api/info"); } catch { service = { phase: "down" }; }
  showService();
  if (service.phase !== before) { renderPlay(); renderPuzzle(); }
  setTimeout(poll, service.phase === "ready" ? 3000 : 1000);
}

// ───── 挑戰 V5 ─────
// turns：已完成的每一手 { side, cells, by, info }。pending：這一手已選但還沒下滿的子。
const newGame = (mode, human) => ({ id: uid(), mode, human, turns: [], pending: [], winner: null, line: [], wait: null, failed: null, review: null, fresh: false, card: false });
let G = null, setupOpen = true, broken = null, resume = false, storageOK = true;
const toMove = () => (G.turns.length % 2 ? "white" : "black");
const need = () => (G.turns.length ? 2 : 1);
const myTurn = () => Boolean(G && !G.wait && !G.failed && !G.winner && G.review === null && !resume && toMove() === G.human);

function save() {
  try {
    if (G) localStorage.setItem(STORE, JSON.stringify({ v: 1, id: G.id, mode: G.mode, human: G.human, turns: G.turns, pending: G.pending }));
    else localStorage.removeItem(STORE);
  } catch {
    storageOK = false;
    notice();
  }
}
function notice() {
  $("notice").hidden = storageOK;
  $("notice").textContent = storageOK ? "" : "瀏覽器無法儲存棋局。可以繼續下，但重新整理後棋局會消失。";
}
const history = () => G.turns.map((t) => ({ side: t.side, cells: t.cells }));
function modelTurn() {
  const game = G, count = G.turns.length;
  resume = false;
  return ask(game, "/api/play", { game_id: game.id, human: game.human, mode: game.mode, turns: history() },
    (d) => G === game && d.game_id === game.id && d.mode === game.mode && game.turns.length === count && (!d.move || d.side === toMove()),
    (d) => {
      if (d.move) game.turns.push({ side: d.side, cells: d.move, by: "v5", info: d });
      game.winner = d.winner;
      game.line = d.line;
      game.fresh = Boolean(d.winner); // 剛分出勝負才播放慶祝效果
      save();
    }, renderPlay, (wait) => { if (G === game) showWriting($("game-card"), wait); });
}
// 下子。整批檢查通過才放上棋盤，錯誤時回傳原因且局面不變
function place(cells) {
  if (!myTurn()) return "現在不能下子。";
  const left = need() - G.pending.length;
  if (cells.length > left) return `這一手只能再下 ${left} 顆，你輸入了 ${cells.length} 個座標。`;
  const used = new Set(G.turns.flatMap((t) => t.cells).concat(G.pending));
  for (const n of cells) {
    if (!CELL.test(n)) return `${n} 不是棋盤上的座標（A1 到 S19）。`;
    if (used.has(n)) return `${n} 已經有棋子。`;
    used.add(n);
  }
  G.pending.push(...cells);
  if (G.pending.length === need()) {
    G.turns.push({ side: G.human, cells: G.pending, by: "human" });
    G.pending = [];
    save();
    modelTurn();
  } else {
    save();
    renderPlay();
  }
  return "";
}
function undo() {
  if (!G || G.wait || G.review !== null) return;
  if (G.pending.length) G.pending.pop();
  else {
    // 退回到人上一手之前：V5 的回應與那一手一起拿掉。V5 執黑的第一手會保留
    const at = G.turns.findLastIndex((t) => t.side === G.human);
    if (at < 0) return;
    G.turns.length = at;
    Object.assign(G, { winner: null, line: [], failed: null, fresh: false, card: false });
    resume = false;
  }
  $("coord-error").textContent = "";
  save();
  renderPlay();
}
const canUndo = () => Boolean(G && !G.wait && G.review === null && (G.pending.length || G.turns.some((t) => t.side === G.human)));

// 開始前的棋盤：用一盤很短的棋示範規則，播三次後停在最後一手
const INTRO = [["J10"], ["J12", "K12"], ["K10", "L10"], ["K9", "H11"], ["M10", "K11"], ["L12", "M12"], ["I10", "N10"]];
const intro = { at: 0, round: 0, timer: null };
function showIntro() {
  const on = view === "play" && !G && !SAVED;
  if (!on) {
    clearTimeout(intro.timer);
    Object.assign(intro, { at: 0, round: 0, timer: null });
    $("caption").hidden = true;
    return;
  }
  if (calm.matches) intro.at = INTRO.length;
  const { at } = intro, end = at === INTRO.length;
  const turns = INTRO.slice(0, at).map((cells, i) => ({ side: i % 2 ? "white" : "black", cells }));
  playBoard.draw({ ...stonesOf(turns), locked: true, line: end ? ["I10", "J10", "K10", "L10", "M10", "N10"] : [], celebrate: true });
  $("caption").hidden = !at;
  $("caption").textContent = at < 2 ? "黑棋先下 1 顆" : end ? "先連成 6 顆的人獲勝！" : "之後每人每次下 2 顆";
  if (intro.timer || (end && (calm.matches || intro.round >= 2))) return;
  intro.timer = setTimeout(() => {
    intro.timer = null;
    if (end) Object.assign(intro, { at: 0, round: intro.round + 1 }); else intro.at++;
    if (!G && view === "play") showIntro();
  }, end ? 4500 : at < 2 ? 1300 : 1000);
}

function start(mode, human) {
  if (service.phase !== "ready") return;
  if (G) stopWait(G);
  G = newGame(mode, human);
  setupOpen = resume = false;
  broken = null;
  $("coord").value = $("coord-error").textContent = "";
  notice();
  save();
  if (G.human === "white") modelTurn(); else renderPlay();
}

// 對局結果的卡片。放在棋盤上離獲勝連線較遠的那一半
let endTimer = null, resultKey = "";
function renderResult() {
  const box = $("result"), on = Boolean(view === "play" && G && !setupOpen && G.winner && G.card && G.review === null);
  if (!on) {
    box.hidden = true;
    resultKey = "";
    return;
  }
  if (resultKey === G.id) return;
  resultKey = G.id;
  const won = G.winner === G.human, draw = G.winner === "draw", mine = G.turns.filter((t) => t.info);
  const mean = mine.length ? mine.reduce((sum, t) => sum + t.info.seconds, 0) / mine.length : 0, swaps = mine.filter((t) => t.info.override).length;
  const row = G.line.reduce((sum, n) => sum + Number(n.slice(1)), 0) / (G.line.length || 1);
  box.className = `${draw ? "draw" : won ? "win" : "lose"}${G.pop ? " pop" : ""}`;
  G.pop = false;
  box.dataset.at = row >= 10 ? "bottom" : "top";
  const again = button("再來一盤", () => start(G.mode, G.human), "primary big");
  box.replaceChildren(face("v5", draw ? "idle" : won ? "sad" : "cool"),
    h("div", "", h("h2", "", draw ? "平手！" : won ? "你贏了！" : "V5 贏了！"),
      h("p", "", draw ? "棋盤下滿了，不分勝負。" : won ? "你先連成 6 顆，打敗了 V5！" : "V5 先連成 6 顆。要不要再挑戰一次？"),
      h("p", "meta", `共 ${G.turns.length} 手・V5 平均想 ${mean.toFixed(1)} 秒${G.mode === "V5-assisted" ? `・軍師出手 ${swaps} 次` : ""}`)),
    h("div", "row", again, button("換對手", () => { setupOpen = true; renderPlay(); }), button("看棋盤", () => { G.card = false; renderPlay(); })));
  box.hidden = false;
}

let hints = true; // 是否畫出兩顆以內就能連成的線
function look(to) { // 回看棋譜。最後一手就是目前的局面
  if (!G || G.wait) return;
  G.review = to >= G.turns.length ? null : Math.max(1, to);
  renderPlay();
}
function renderPlay() {
  const setup = setupOpen || !G;
  $("setup").hidden = view !== "play" || !setup;
  $("game").hidden = view !== "play" || setup;
  const ready = service.phase === "ready", active = G && G.turns.length && !G.winner;
  $("start").disabled = !ready;
  $("start").textContent = ready || service.phase === "down" ? "開始對弈" : "V5 準備中……";
  $("back-game").hidden = !G;
  $("setup-note").textContent = service.phase === "down" ? "連不上 V5，請確認啟動視窗還開著。" : active ? "開始新對局後，目前這一局會清除。" : "";
  if (setup || !G.winner || G.review !== null || view !== "play") {
    clearTimeout(endTimer);
    endTimer = null;
    stopFx();
  }
  showIntro();
  renderResult();
  if (!G) return;

  const at = G.review === null ? G.turns.length : G.review, turn = G.turns[at - 1], latest = at === G.turns.length;
  let stones = stonesOf(G.turns.slice(0, at));
  if (latest && G.pending.length) stones = add(stones, G.human, G.pending);
  const v5 = other(G.human), mine = survey(stones, G.human), his = survey(stones, v5), over = latest && G.winner, fresh = Boolean(over && G.fresh);
  playBoard.draw({ ...stones, last: turn ? turn.cells : [], lastMine: Boolean(turn && turn.by === "human"), ...(over ? {} : shiftMarks(turn && turn.info)), locked: !(latest && myTurn()),
    line: latest ? G.line : [], celebrate: fresh, pending: latest ? G.pending : [],
    ...(hints && !over ? { chances: mine.hot.map((w) => w.cells), threats: his.hot.map((w) => w.cells) } : {}) });
  if (fresh) {
    G.fresh = false;
    const game = G, show = () => {
      endTimer = null;
      if (G !== game || !game.winner) return;
      game.card = game.pop = true;
      celebrate(game.winner === game.human || game.winner === "draw" ? "win" : "lose");
      renderPlay();
    };
    clearTimeout(endTimer);
    if (view === "play") endTimer = setTimeout(show, calm.matches ? 0 : 1250); // 先讓六顆依序亮起
    else game.card = true;
  }

  // 名牌：V5 在上，你在下
  const turnNow = over || !latest ? null : toMove();
  player($("play-v5"), { kind: "v5", name: "V5", tag: G.mode === "V5" ? "AI 單獨上場" : "AI ＋ 軍師", side: v5, left: his.left, active: turnNow === v5,
    mood: over ? (G.winner === v5 ? "happy" : G.winner === "draw" ? "idle" : "sad") : G.wait ? "thinking" : mine.hot.length ? "worry" : "idle" });
  player($("play-you"), { kind: "you", name: "你", tag: SIDE_TEXT[G.human] + (at ? `・第 ${at} 手` : ""), side: G.human, left: mine.left, active: turnNow === G.human,
    mood: over ? (G.winner === G.human ? "happy" : G.winner === "draw" ? "idle" : "sad") : his.hot.length ? "worry" : "idle" });

  const chip = (side) => h("i", `stone ${side}`), left = need() - G.pending.length;
  const tell = (cls, text) => h("small", cls, text);
  let status;
  if (G.review !== null) status = [`回看第 ${at} 手`, button("回到最新一手", () => look(G.turns.length)), tell("", `共 ${G.turns.length} 手`)];
  else if (G.wait) status = waiting(G, renderPlay);
  else if (G.failed) status = ["對局暫停"];
  else if (G.winner === "draw") status = ["平手", tell("", "棋盤下滿了，不分勝負")];
  else if (G.winner) status = [chip(G.winner), G.winner === G.human ? "你贏了！" : "V5 贏了！", tell(G.winner === G.human ? "go" : "danger", `${SIDE_TEXT[G.winner]}先連成 6 顆`)];
  else if (toMove() !== G.human) status = [chip(v5), "輪到 V5", button("繼續 V5 的回合", modelTurn)];
  else status = [chip(G.human), `輪到你，${G.pending.length ? "再下" : "請下"} ${left} 顆${SIDE_TEXT[G.human]}`,
    mine.left <= left ? tell("go", `機會來了！再 ${mine.left} 顆就贏`)
      : his.hot.length ? tell("danger", toBlock(his.hot) > left ? "V5 的連線太多，這一手擋不完了" : `小心！V5 再 ${his.left} 顆就贏，快擋住`)
        : tell("", G.turns.length ? "點棋盤上的交叉點，把自己的棋連起來" : "點棋盤上任何一個交叉點")];
  setStatus($("game-status"), status);
  showError($("game-error"), G.failed, button("再試一次", modelTurn), button("先看精彩棋局", () => go("replay")));

  // 說明卡：回看時顯示那一手，否則顯示 V5 最近一手
  const shown = G.review === null ? G.turns.findLastIndex((t) => t.by === "v5") : at - 1, t = G.turns[shown];
  const card = $("game-card"), key = `${G.id}/${shown}/${G.turns.length > shown}`;
  if (G.wait && G.wait.text) showWriting(card, G.wait);
  else if (card.dataset.key !== key) {
    card.dataset.key = key;
    if (!t) card.replaceChildren(h("ol", "steps", h("li", "", h("i", "", "1"), h("span", "", h("b", "", "輪流下棋"), "，黑棋第一手 1 顆，之後每次 2 顆")),
      h("li", "", h("i", "", "2"), h("span", "", h("b", "", "先連成 6 顆就贏"), "，橫、直、斜都可以")), h("li", "", h("i", "", "3"), h("span", "", "V5 下完，會在這裡", h("b", "", "說明它的想法")))));
    else {
      const act = describe(stonesOf(G.turns.slice(0, shown)), t.side, t.cells, t.by === "v5" ? "你" : " V5 "), title = actLine(act);
      if (t.by !== "v5") card.replaceChildren(title, h("p", "meta", "這一手是你下的：", ...chips(t.cells)));
      else if (!t.info) card.replaceChildren(title, h("p", "meta", "V5 下了 ", ...chips(t.cells), "，這一手沒有保存說明。"));
      else card.replaceChildren(title, decision(t.info, G.mode, `第 ${shown + 1} 手・用時 ${t.info.seconds} 秒（模型 ${t.info.generate_seconds}，檢查 ${t.info.search_seconds}）`));
    }
    card.scrollTop = 0;
  }

  card.classList.toggle("old", Boolean(G.wait && !G.wait.text)); // V5 還在想，先把上一手的說明變淡

  const list = $("history"), stamp = `${G.id}/${G.turns.length}/${G.review}`;
  if (list.dataset.key !== stamp) {
    list.dataset.key = stamp;
    list.replaceChildren(...G.turns.map((x, i) => {
      const b = button("", () => look(i + 1));
      b.append(h("span", "n", `${i + 1}`), h("i", `stone ${x.side}`), h("span", "", x.cells.join(" ")), h("span", "flag", x.info && x.info.override ? "軍師" : ""));
      b.setAttribute("aria-label", `回看第 ${i + 1} 手，${SIDE_TEXT[x.side]} ${x.cells.join("、")}`);
      b.setAttribute("aria-current", String(i + 1 === G.review));
      return h("li", "", b);
    }));
    if (G.review === null) list.scrollTop = list.scrollHeight;
  }
  $("coord").disabled = $("coord-go").disabled = !myTurn();
  $("undo").disabled = !canUndo();
  $("back-one").disabled = Boolean(G.wait) || at <= 1;
  $("ahead-one").disabled = Boolean(G.wait) || latest;
}

// 只接受格式完整的說明。內容不對就不顯示，棋局本身仍由伺服器檢查
function cleanInfo(info, cells) {
  const list = (x) => Array.isArray(x) && x.length && x.every((n) => CELL.test(n));
  const ok = info && typeof info === "object" && list(info.proposal) && list(info.move) && sameCells(info.move, cells) && ["seconds", "generate_seconds", "search_seconds"].every((k) => Number.isFinite(info[k]));
  return ok ? { ...info, reason: String(info.reason || ""), model_text: String(info.model_text || "") } : null;
}
function readSave() {
  let raw;
  try { raw = localStorage.getItem(STORE); } catch { storageOK = false; notice(); return null; }
  if (!raw) return null;
  const okSide = (x) => x === "black" || x === "white";
  let s;
  try { s = JSON.parse(raw); } catch { throw new Error("存檔內容損壞"); }
  if (!s || s.v !== 1 || typeof s.id !== "string" || !(s.mode in MODE_TEXT) || !okSide(s.human) || !Array.isArray(s.turns) || !Array.isArray(s.pending)) throw new Error("存檔格式不符");
  const g = Object.assign(newGame(s.mode, s.human), { id: s.id });
  g.turns = s.turns.map((t) => {
    if (!t || !okSide(t.side) || !Array.isArray(t.cells) || !t.cells.every((n) => typeof n === "string")) throw new Error("棋譜格式不符");
    const by = t.side === s.human ? "human" : "v5";
    return { side: t.side, cells: t.cells, by, info: by === "v5" ? cleanInfo(t.info, t.cells) : undefined };
  });
  return [g, s.pending];
}
// 重新整理後恢復棋局：先由伺服器檢查整份棋譜，不會自動請模型下子
async function restore() {
  broken = null;
  try {
    const found = readSave();
    if (!found) return;
    const [g, pending] = found;
    const state = await api("/api/validate", { human: g.human, mode: g.mode, turns: g.turns.map((t) => ({ side: t.side, cells: t.cells })) });
    Object.assign(g, { winner: state.winner, line: state.line, card: Boolean(state.winner) });
    G = g;
    setupOpen = false;
    const used = new Set(g.turns.flatMap((t) => t.cells));
    if (!g.winner && state.side === g.human && pending.length < state.need && pending.every((n) => CELL.test(n) && !used.has(n))) g.pending = pending;
    resume = !g.winner && state.side !== g.human;
  } catch (e) {
    broken = e;
  }
  renderPlay();
  if (broken) {
    const lost = broken.status === 0;
    $("notice").hidden = false;
    $("notice").replaceChildren(lost ? "還不能恢復上次的棋局：連不上 V5 服務。" : `上次保存的棋局無法使用（${broken.message}）。`, " ",
      lost ? button("再試一次", () => { notice(); restore(); }) : button("捨棄並重新開始", () => { G = null; setupOpen = true; save(); notice(); renderPlay(); }));
  }
}

// ───── 解題對照 ─────
// 每一題各自保存題目、觀眾選的兩點與結果。切換模式只重畫，不會再計算
const P = { id: "t304", items: {} };
const PUZZLE_TEXT = { t304: "第 1 題：一步獲勝", t404: "第 2 題：讓對手擋不完" };
const DUEL = { A: "微調前", V5: "微調後 V5", "V5-assisted": "V5 ＋ 軍師" };
const PUZZLE_ASK = { t304: ["白棋下 2 顆，怎麼直接獲勝？", "win"], t404: ["白棋下 2 顆，怎麼讓黑棋擋不完？", "force"] };
const Q = () => P.items[P.id];
async function openPuzzle(id) {
  P.id = id;
  if (!P.items[id]) {
    const q = (P.items[id] = { data: null, picks: [], result: null, mode: "V5", defend: false, wait: null, failed: null });
    try { q.data = SAVED ? SAVED.puzzles[id] : await api(`/api/puzzles/${id}`); } catch (e) { delete P.items[id]; q.failed = e.message; }
  }
  renderPuzzle();
}
function setResult(q, result) { Object.assign(q, { result, mode: "V5", defend: false, failed: null }); }
function compareNow() {
  const q = Q(), id = P.id;
  if (!q || q.wait) return;
  q.result = null;
  ask(q, "/api/compare", { id }, (d) => d.id === id && !d.recorded, (d) => setResult(q, d), renderPuzzle,
    (wait) => { if (Q() === q) showWriting($("puzzle-card"), wait); });
}
async function showRecorded() {
  const q = Q(), id = P.id;
  stopWait(q);
  try { setResult(q, SAVED ? SAVED.recorded[id] : await api(`/api/recorded/${id}`)); } catch (e) { q.failed = e.message; }
  renderPuzzle();
}
function pickPuzzle(n) { // 觀眾猜的兩點，只做標記，不送給模型。再點一次就取消
  const q = Q();
  if (q.picks.includes(n)) q.picks = q.picks.filter((x) => x !== n);
  else if (q.picks.length < 2) q.picks.push(n);
  else q.picks = [q.picks[1], n];
  renderPuzzle();
}
function renderPuzzle() {
  if (!$("puzzle-tabs").children.length) for (const id in PUZZLE_TEXT) {
    const b = button(PUZZLE_TEXT[id], () => openPuzzle(id));
    b.dataset.key = id;
    $("puzzle-tabs").append(b);
  }
  press($("puzzle-tabs"), P.id);
  const q = Q(), card = $("puzzle-card");
  $("compare").hidden = Boolean(SAVED);
  $("compare").disabled = !q || Boolean(q.wait) || service.phase !== "ready";
  $("recorded").disabled = !q;
  $("recorded").classList.toggle("primary", Boolean(SAVED));
  $("hide-answer").hidden = !q || !q.result;
  $("mode-tabs").hidden = $("totals").hidden = !q || !q.result;
  showError($("puzzle-error"), q ? q.failed : "題目還沒載入。", ...(q ? [] : [button("再試一次", () => openPuzzle(P.id))]));
  if (!q || !q.data) { puzzleBoard.draw({ black: [], white: [], locked: true }); return; }

  const { side } = q.data, start = { black: [...q.data.black], white: [...q.data.white] }, me = SIDE_TEXT[side], foe = SIDE_TEXT[other(side)], [asking, goal] = PUZZLE_ASK[P.id];
  $("compare").hidden = Boolean(SAVED || q.result);
  $("recorded").hidden = Boolean(q.result && q.result.recorded);
  if (!q.result) {
    puzzleBoard.draw({ ...add(start, side, q.picks), pending: q.picks, locked: Boolean(q.wait) });
    setStatus($("puzzle-status"), q.wait ? waiting(q, renderPuzzle) : [asking, h("small", "", q.picks.length ? `你們選了 ${q.picks.join("、")}` : "你們先猜，在棋盤上點 2 個位置")]);
    if (q.wait && q.wait.text) return showWriting(card, q.wait);
    delete card.dataset.key;
    const step = (n, title, text) => h("li", "", h("i", "", n), h("span", "", h("b", "", title), text));
    card.replaceChildren(h("ol", "steps", step("1", "大家先猜", "：點棋盤上的 2 個交叉點"), step("2", SAVED ? "看 V5 的答案" : "換 V5 作答", SAVED ? "：這裡是之前的作答紀錄" : "：它看不到你們的答案"), step("3", "比一比", "：微調前、微調後，差在哪裡？")));
    return;
  }
  const r = q.result, one = r.results[q.mode], pic = one.picture, after = add(start, side, one.move);
  puzzleBoard.draw({ ...(q.defend && pic.defense ? add(after, other(side), pic.defense) : after), locked: true, last: one.move, line: pic.line, threats: pic.threats.map((t) => t.cells), defense: q.defend ? pic.defense : [], ...shiftMarks(one) });
  delete card.dataset.key;
  setStatus($("puzzle-status"), [asking, q.mode === BASE ? h("small", "record", "微調前的答案是事先錄好的，不是現場計算") : h("small", "", r.recorded ? "這是之前的作答紀錄，不是現場計算" : `V5 現場作答，用了 ${r.seconds} 秒`)]);
  $("mode-tabs").replaceChildren(...Object.keys(r.results).map((mode) => {
    const x = r.results[mode], b = button("", () => { q.mode = mode; q.defend = false; renderPuzzle(); });
    b.append(h("span", "faces", face(mode === BASE ? "base" : "v5"), mode === "V5-assisted" ? face("aide") : null), h("span", "", h("b", "", DUEL[mode]), h("span", x.solved ? "good" : "wrong", x.solved ? "✓ 答對了" : "✗ 沒答對")));
    b.dataset.key = mode;
    return b;
  }));
  press($("mode-tabs"), q.mode);
  if (!$("totals").children.length) $("totals").append(h("p", "", `同樣 ${r.totals.count} 題，各答對幾題`),
    ...Object.keys(DUEL).map((mode, i) => {
      const bar = h("i", mode === BASE ? "base" : mode === "V5" ? "v5" : "aide");
      bar.style.width = `${(r.totals[mode] / r.totals.count) * 100}%`;
      bar.style.setProperty("--i", i);
      return h("div", "", h("span", "", DUEL[mode]), h("span", "track", bar), h("b", "", String(r.totals[mode])));
    }), h("p", "meta", "前兩條是微調的效果，第三條多了搜尋程式幫忙"));
  const act = describe(start, side, one.move, foe);
  const missed = act.kind === "oops"; // 已經錯過獲勝或漏擋，再看對手怎麼擋沒有意義
  if (pic.winner) act.sub = `${me}直接連成 6 顆。`;
  else if (pic.need > 2) act.sub = `${me}有 ${pic.lines} 條線快連成了。${foe}要 ${pic.need} 顆才擋得完，但一次只能下 2 顆。`;
  else if (pic.defense && !missed) act.sub = `可惜，${foe}下 ${pic.defense.join("、")} 就全部擋住了。`;
  card.replaceChildren(actLine(act));
  if (pic.defense && !missed) card.append(button(q.defend ? "收起防守" : `看${foe}怎麼擋`, () => { q.defend = !q.defend; renderPuzzle(); }));
  if (q.picks.length === 2) {
    const right = describe(start, side, q.picks, foe).kind === goal;
    card.append(h("p", right ? "good" : "", right ? "✓ 你們也答對了！" : "你們的答案沒有達成目標：", ...(right ? [" "] : []), ...chips(q.picks)));
  }
  card.append(q.mode === BASE ? beforeTuning(one) : decision(one, q.mode, r.recorded ? `紀錄用時 ${r.seconds} 秒` : `現場計算 ${r.seconds} 秒，兩種模式共用同一次生成`));
}

// ───── 棋譜重播 ─────
const R = { games: null, i: 0, at: 0, failed: null };
async function openReplay() { // 開啟網頁時就先載入，之後服務中斷仍能播放
  if (!R.games) {
    R.failed = null;
    try { R.games = SAVED ? SAVED.games : await api("/api/replays"); R.at = R.games[0].start; } catch (e) { R.failed = e.message; }
  }
  renderReplay();
}
function step(to) {
  if (!R.games) return;
  R.at = Math.max(0, Math.min(R.games[R.i].turns.length, to));
  if (R.at === R.games[R.i].turns.length) autoplay(false);
  renderReplay();
}
let autoTimer = null;
function autoplay(on) { // 每 3 秒播一手，留時間看 V5 的說明
  clearInterval(autoTimer);
  autoTimer = null;
  if (on && R.games) {
    if (R.at === R.games[R.i].turns.length) R.at = 0;
    autoTimer = setInterval(() => step(R.at + 1), 3000);
  }
  $("auto").setAttribute("aria-pressed", String(Boolean(autoTimer)));
  $("auto").textContent = autoTimer ? "暫停" : "自動播放";
}
function renderReplay() {
  const g = R.games && R.games[R.i];
  if (!g) {
    replayBoard.draw({ black: [], white: [], locked: true });
    $("replay-status").textContent = R.failed ? "棋譜載入失敗，請開啟 A10_Replay.html。" : "載入棋譜中……";
    return;
  }
  const turn = g.turns[R.at - 1], end = R.at === g.turns.length, stones = stonesOf(g.turns.slice(0, R.at)), bot = other(g.side);
  const v5 = survey(stones, g.side), foe = survey(stones, bot);
  replayBoard.draw({ ...stones, locked: true, last: turn ? turn.cells : [], line: end ? g.line : [], ...shiftMarks(turn && turn.info),
    ...(end ? {} : { threats: v5.hot.map((w) => w.cells), chances: foe.hot.map((w) => w.cells) }) });
  if (!$("game-tabs").children.length) R.games.forEach((x, i) => {
    const b = button(x.title, () => { autoplay(false); R.i = i; R.at = x.start; $("key-turns").replaceChildren(); renderReplay(); });
    b.dataset.key = i;
    $("game-tabs").append(b);
  });
  if (!$("key-turns").children.length) $("key-turns").append(...Object.keys(g.notes).map((n) => {
    const b = button(`第 ${n} 手`, () => { autoplay(false); step(Number(n)); });
    b.dataset.key = n;
    return b;
  }));
  press($("game-tabs"), R.i);
  press($("key-turns"), R.at);
  const next = R.at % 2 ? "white" : "black", name = (t) => (t.by === "v5" ? "V5" : t.by === "opening" ? "隨機開局" : g.opponent);
  player($("replay-v5"), { kind: "v5", name: "V5", tag: g.mode === "V5" ? "AI 單獨上場" : "AI ＋ 軍師", side: g.side, left: v5.left, active: !end && next === g.side, mood: end ? "happy" : foe.hot.length ? "worry" : "idle" });
  player($("replay-foe"), { kind: "bot", name: g.opponent, tag: "電腦對手", side: bot, left: foe.left, active: !end && next === bot, mood: end ? "sad" : v5.hot.length ? "worry" : "idle" });
  const source = h("small", "record", `之前保存的棋局，不是現場對弈・第 ${R.at} 手，共 ${g.turns.length} 手`), note = g.notes[R.at];
  setStatus($("replay-status"), !turn ? ["按「下一手」開始看", source] : end ? [h("i", `stone ${g.winner}`), "V5 贏了！", source]
    : [h("i", `stone ${turn.side}`), `${name(turn)}${turn.by === "v5" ? " " : ""}下了 ${turn.cells.join("、")}`, source]);
  const card = $("replay-card");
  if (!turn) card.replaceChildren(h("p", "meta", `V5 下${SIDE_TEXT[g.side]}，對手是${g.opponent}。先連成 6 顆的一方獲勝。`));
  else {
    const act = describe(stonesOf(g.turns.slice(0, R.at - 1)), turn.side, turn.cells, turn.by === "v5" ? "對手" : " V5 ");
    if (note) act.sub = note;
    card.replaceChildren(actLine(act), turn.info ? decision(turn.info, g.mode, `${g.id}・${turn.info.seconds === null ? "沿用相同局面的既有回答，沒有另外計時" : `紀錄用時 ${turn.info.seconds} 秒`}`)
      : h("p", "meta", turn.by === "opening" ? "開局的位置由程式隨機決定。" : `這一手是${g.opponent}下的。`));
  }
  card.scrollTop = 0;
  $("prev").disabled = R.at === 0;
  $("next").disabled = end;
}

// ───── 切換畫面與按鈕 ─────
const VIEWS = SAVED ? ["replay", "puzzle"] : ["play", "puzzle", "replay"];
let view = VIEWS.includes(location.hash.slice(1)) ? location.hash.slice(1) : VIEWS[0];
const playBoard = new BoardView($("board-play"), (n) => { $("coord-error").textContent = place([n]); });
const puzzleBoard = new BoardView($("board-puzzle"), pickPuzzle);
const replayBoard = new BoardView($("board-replay"), () => {});

function go(next) {
  view = next;
  window.history.replaceState(null, "", `#${view}`);
  for (const b of document.querySelectorAll("[data-view]")) {
    b.hidden = !VIEWS.includes(b.dataset.view);
    if (b.dataset.view === view) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current");
  }
  for (const v of ["play", "puzzle", "replay"]) $(`board-${v}`).hidden = v !== view;
  $("puzzle").hidden = view !== "puzzle";
  $("replay").hidden = view !== "replay";
  autoplay(false);
  renderPlay();
  if (view === "puzzle") openPuzzle(P.id);
  if (view === "replay") openReplay();
}
for (const b of document.querySelectorAll("[data-view]")) b.addEventListener("click", () => go(b.dataset.view));
$("setup").addEventListener("submit", (e) => {
  e.preventDefault();
  const form = new FormData(e.target);
  start(form.get("mode"), form.get("human"));
});
$("new-game").addEventListener("click", () => { setupOpen = true; renderPlay(); });
$("back-game").addEventListener("click", () => { setupOpen = false; renderPlay(); });
$("undo").addEventListener("click", undo);
$("back-one").addEventListener("click", () => look((G.review === null ? G.turns.length : G.review) - 1));
$("ahead-one").addEventListener("click", () => look(G.review + 1));
$("hint").addEventListener("click", () => {
  hints = !hints;
  $("hint").setAttribute("aria-pressed", String(hints));
  renderPlay();
});
$("keys").addEventListener("click", () => { // 座標輸入平常收起來，需要用鍵盤下棋時再打開
  const open = $("coord-form").hidden;
  $("coord-form").hidden = !open;
  $("keys").setAttribute("aria-expanded", String(open));
  if (open) $("coord").focus(); else $("coord-error").textContent = "";
});
$("help").addEventListener("click", () => $("rules").showModal());
$("rules").addEventListener("click", (e) => { if (e.target === $("rules")) $("rules").close(); }); // 點視窗外面也能關閉
$("hero-face").append(face("v5", "cool"));
for (const box of document.querySelectorAll("[data-faces]")) box.append(...box.dataset.faces.split(" ").map((kind) => face(kind)));
$("coord-form").addEventListener("submit", (e) => {
  e.preventDefault();
  // 接受全形字、逗號、頓號或直接相連的座標，例如「Ｋ10、L11」「K10L11」
  const cells = $("coord").value.normalize("NFKC").toUpperCase().replace(/(\d)(?=[A-Z])/g, "$1 ").split(/[\s,、]+/).filter(Boolean);
  const err = cells.length ? place(cells) : "請輸入座標，例如 K10 L11。";
  $("coord-error").textContent = err;
  if (!err) $("coord").value = "";
});
$("compare").addEventListener("click", compareNow);
$("recorded").addEventListener("click", showRecorded);
$("hide-answer").addEventListener("click", () => { Object.assign(Q(), { result: null, picks: [], failed: null }); renderPuzzle(); });
$("prev").addEventListener("click", () => { autoplay(false); step(R.at - 1); });
$("next").addEventListener("click", () => { autoplay(false); step(R.at + 1); });
$("restart").addEventListener("click", () => { autoplay(false); step(0); });
$("auto").addEventListener("click", () => { autoplay(!autoTimer); renderReplay(); });
document.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.target.matches("input") || $("rules").open) return;
  const by = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
  if (view === "replay" && by) { autoplay(false); step(R.at + by); }
  if (view !== "play" || !G || setupOpen) return;
  if (by === -1 && !$("back-one").disabled || by === 1 && !$("ahead-one").disabled) look((G.review === null ? G.turns.length : G.review) + by);
  if (e.key === "Escape" && G.card) { G.card = false; renderPlay(); }
});

showService();
go(view);
if (!SAVED) { poll(); restore(); openReplay(); }
