const NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs = {}, parent) => {
  const node = document.createElementNS(NS, tag);
  for (const key in attrs) node.setAttribute(key, attrs[key]);
  parent?.append(node);
  return node;
};
const move = (node, x, y, extra = "") => (node.style.transform = `translate(${x}px, ${y}px) ${extra}`);

const RANK = DIMS.length;
const CELL = 18;
const X0 = 340, Y0 = 70;
const BAR_X = X0 + ITEMS.length * CELL + 44, BAR_W = 40;
const ANCHORS = [[290, 200], [910, 200], [600, 300], [600, 530]];
const STOPS = ["#15122b", "#3f2470", "#8c6bb1", "#bfd3e6", "#f7fcfd"].map((hex) =>
  [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16))
);

function shade(value) {
  const t = Math.min(0.999, Math.max(0, value)) * (STOPS.length - 1);
  const a = STOPS[Math.floor(t)], b = STOPS[Math.floor(t) + 1], f = t % 1;
  return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * f)).join(",")})`;
}

const n = ITEMS.length;
const truth = ITEMS.map((item) => item[1]);
const S = similarity(7, 0.06);
const full = fit(S, null, RANK, 1, 400, 8);
const order = matchOrder(full.W, truth);
const W = reorder(full.W, order);
const snaps = full.snaps.map((snap) => reorder(snap, order));
const M = holdout(n, 0.5, mulberry(3));
const partial = fit(S, M, RANK, 1, 600).W;
const Wm = reorder(partial, matchOrder(partial, truth));
const predicted = gram(Wm);
const ranks = [1, 2, 3, 4, 5, 6, 7, 8];
const curve = cvCurve(S, ranks, 11);
const maxW = Math.max(...W.flat());

const ranked = (row) => row.map((w, k) => [w, k]).sort((a, b) => b[0] - a[0]);
const rand = mulberry(5);
const shuffled = [...Array(n).keys()].sort(() => rand() - 0.5);
const sorted = [...Array(n).keys()].sort((a, b) => ranked(W[a])[0][1] - ranked(W[b])[0][1] || a - b);
const rowOf = (list) => list.reduce((rows, item, row) => ((rows[item] = row), rows), []);
const ROWS = { shuffled: rowOf(shuffled), sorted: rowOf(sorted) };

const cloud = [];
while (cloud.length < n) {
  const p = [130 + rand() * 880, 60 + rand() * 500];
  if (cloud.every((q) => Math.hypot(p[0] - q[0], p[1] - q[1]) > 82)) cloud.push(p);
}
const seen = {};
const community = W.map((row) => {
  const [first, second] = ranked(row);
  const total = row.reduce((a, b) => a + b);
  const key = first[1] + (second[0] > 0.3 * maxW ? "-" + second[1] : "");
  const i = (seen[key] = (seen[key] ?? -1) + 1);
  const radius = 42 * Math.sqrt(i + 0.4), angle = i * 2.4 + first[1];
  return [0, 1].map((d) => row.reduce((s, w, k) => s + w * ANCHORS[k][d], 0) / total + radius * (d ? Math.sin(angle) : Math.cos(angle)));
});

const svg = document.querySelector("#scene");
const layer = (name) => el("g", { class: name }, svg);

const halos = layer("halos");
DIMS.forEach((dim, k) => {
  el("circle", { cx: ANCHORS[k][0], cy: ANCHORS[k][1], r: 128, fill: dim.color }, halos);
  const y = ANCHORS[k][1] + (k === 3 ? 150 : -140);
  el("text", { x: ANCHORS[k][0], y, fill: dim.color, "text-anchor": "middle" }, halos).textContent = dim.name;
});

for (const [name, points] of [["edges cloud", cloud], ["edges community", community]]) {
  const group = layer(name);
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++)
      if (S[i][j] > 0.25)
        el("line", { x1: points[i][0], y1: points[i][1], x2: points[j][0], y2: points[j][1], "stroke-opacity": S[i][j] * 0.55 }, group);
}

const cellLayer = layer("cells");
const cells = [];
for (let i = 0; i < n; i++)
  for (let j = 0; j < n; j++)
    cells.push({ i, j, held: !M[i][j], node: el("rect", { width: CELL - 1, height: CELL - 1, rx: 2 }, cellLayer) });

const barLayer = layer("bars");
DIMS.forEach((dim, k) => {
  const label = el("text", { x: BAR_X + k * BAR_W, y: Y0 - 12, fill: dim.color }, barLayer);
  label.textContent = dim.name;
});
const bars = W.map((row, i) =>
  row.map((_, k) => {
    const bar = el("rect", { width: BAR_W - 8, height: CELL - 5, rx: 2, fill: DIMS[k].color }, barLayer);
    bar.dataset.at = `${BAR_X + k * BAR_W},${Y0 + ROWS.sorted[i] * CELL + 2}`;
    return bar;
  })
);
function setBars(weights) {
  bars.forEach((row, i) => row.forEach((bar, k) => move(bar, ...bar.dataset.at.split(","), `scaleX(${Math.min(1, weights[i][k] / maxW)})`)));
}

const dotLayer = layer("dots");
const dots = ITEMS.map(([word], i) => {
  const [first, second] = ranked(W[i]);
  const group = el("g", { class: "dot" }, dotLayer);
  const drift = el("g", { class: "drift", style: `animation-delay:${-rand() * 9}s` }, group);
  el("circle", { r: 9, style: `--dim:${DIMS[first[1]].color}; --ring:${second[0] > 0.3 * maxW ? DIMS[second[1]].color : "transparent"}` }, drift);
  el("text", { x: 15, y: 4 }, drift).textContent = word;
  return group;
});

const chart = layer("chart");
const CX = 330, CY = 110, CW = 540, CH = 360;
const ceiling = Math.max(...curve) * 1.08;
const px = (rank) => CX + ((rank - 1) / (ranks.length - 1)) * CW;
const py = (error) => CY + CH - (error / ceiling) * CH;
el("path", { class: "axis", d: `M${CX} ${CY} V${CY + CH} H${CX + CW}` }, chart);
ranks.forEach((rank) => (el("text", { x: px(rank), y: CY + CH + 28, "text-anchor": "middle" }, chart).textContent = rank));
el("text", { x: CX + CW / 2, y: CY + CH + 62, "text-anchor": "middle", class: "title" }, chart).textContent = "Number of dimensions";
el("text", { x: CX - 24, y: CY + CH / 2, "text-anchor": "middle", class: "title", transform: `rotate(-90 ${CX - 24} ${CY + CH / 2})` }, chart).textContent = "Held-out error";
el("path", { class: "curve", pathLength: 1, d: "M" + ranks.map((rank, i) => `${px(rank)} ${py(curve[i])}`).join(" L") }, chart);
const best = ranks[curve.indexOf(Math.min(...curve))];
el("line", { class: "best", x1: px(best), x2: px(best), y1: py(Math.min(...curve)) - 14, y2: CY + 40 }, chart);
el("circle", { class: "best", cx: px(best), cy: py(Math.min(...curve)), r: 8 }, chart);
el("text", { class: "best", x: px(best), y: CY + 26, "text-anchor": "middle" }, chart).textContent = `${best} dimensions`;

document.querySelector("#r2").textContent = heldout(S, M, Wm).r2.toFixed(2);
document.querySelector("#best").textContent = best;

const LAYOUT = ["cloud", "cloud", "shuffled", "sorted", "community", "sorted", "sorted", "sorted"];
const captions = [...document.querySelectorAll(".caption")];
const story = document.querySelector(".story");
let state = -1, timer;

function apply(next) {
  state = next;
  story.dataset.state = next;
  captions.forEach((caption, i) => caption.classList.toggle("active", i === next));
  const layout = LAYOUT[next];
  const rows = ROWS[layout] ?? ROWS.shuffled;

  dots.forEach((dot, i) => {
    if (layout === "cloud") move(dot, ...cloud[i]);
    else if (layout === "community") move(dot, ...community[i]);
    else move(dot, X0 - 96, Y0 + rows[i] * CELL + CELL / 2, "scale(0.62)");
  });
  cells.forEach(({ i, j, held, node }) => {
    move(node, X0 + rows[j] * CELL, Y0 + rows[i] * CELL);
    node.style.fill = shade(next === 6 && held ? predicted[i][j] : S[i][j]);
    node.style.opacity = next === 5 && held ? 0.04 : 1;
    node.style.transitionDelay = next === 6 && held ? `${((i * 7 + j * 13) % 40) * 20}ms` : "0ms";
  });

  clearInterval(timer);
  if (next === 3) {
    let frame = 0;
    setBars(snaps[0]);
    timer = setInterval(() => (frame < snaps.length ? setBars(snaps[frame++]) : clearInterval(timer)), 45);
  } else setBars(next === 6 ? Wm : W);
}

function onScroll() {
  const box = story.getBoundingClientRect();
  const progress = -box.top / (box.height - innerHeight);
  const next = Math.min(LAYOUT.length - 1, Math.max(0, Math.floor(progress * LAYOUT.length)));
  if (next !== state) apply(next);
}
addEventListener("scroll", onScroll, { passive: true });
onScroll();
requestAnimationFrame(() => story.classList.add("ready"));

document.querySelectorAll("[data-copy]").forEach((button) =>
  button.addEventListener("click", () => {
    navigator.clipboard.writeText(document.querySelector(button.dataset.copy).textContent);
    button.textContent = "Copied";
    setTimeout(() => (button.textContent = "Copy"), 1400);
  })
);
