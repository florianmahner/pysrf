const DIMS = [
  { name: "animal", color: "#e0788a" },
  { name: "food", color: "#e3cf74" },
  { name: "round", color: "#5cc2ad" },
  { name: "vehicle", color: "#8fc8ee" },
];

const ITEMS = [
  ["lion", [1, 0, 0, 0]], ["dog", [1, 0, 0, 0]], ["cow", [1, 0, 0, 0]], ["owl", [1, 0, 0, 0]],
  ["horse", [1, 0, 0, 0]], ["hedgehog", [1, 0, 0.5, 0]], ["pufferfish", [1, 0, 0.7, 0]],
  ["ladybug", [1, 0, 0.5, 0]], ["bread", [0, 1, 0, 0]], ["cheese", [0, 1, 0, 0]],
  ["pasta", [0, 1, 0, 0]], ["soup", [0, 1, 0, 0]], ["apple", [0, 1, 0.6, 0]],
  ["orange", [0, 1, 0.8, 0]], ["pea", [0, 0.8, 0.8, 0]], ["meatball", [0, 1, 0.7, 0]],
  ["ball", [0, 0, 1, 0]], ["marble", [0, 0, 1, 0]], ["globe", [0, 0, 1, 0]], ["coin", [0, 0, 0.8, 0]],
  ["wheel", [0, 0, 0.8, 0.7]], ["car", [0, 0, 0, 1]], ["train", [0, 0, 0, 1]],
  ["boat", [0, 0, 0, 1]], ["plane", [0, 0, 0, 1]], ["bike", [0, 0, 0, 1]],
];

function mulberry(a) {
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const gram = (W) => W.map((a) => W.map((b) => a.reduce((s, v, k) => s + v * b[k], 0)));

function similarity(seed, noise) {
  const rand = mulberry(seed);
  const S = gram(ITEMS.map((item) => item[1]));
  const n = S.length;
  let max = 0;
  for (let i = 0; i < n; i++)
    for (let j = i; j < n; j++) {
      const jitter = (rand() + rand() + rand() - 1.5) * 2 * noise;
      S[i][j] = S[j][i] = Math.max(0, S[i][j] + jitter);
      max = Math.max(max, S[i][j]);
    }
  return S.map((row) => row.map((v) => v / max));
}

// Symmetric NMF by multiplicative updates on observed entries; PySRF itself uses a BSUM solver.
function fit(S, M, rank, seed, iters = 400, every = 0) {
  const rand = mulberry(seed);
  const n = S.length;
  const mean = S.flat().reduce((a, b) => a + b) / (n * n);
  let W = S.map(() => Array.from({ length: rank }, () => rand() * Math.sqrt(mean / rank) * 2));
  const snaps = [];
  for (let it = 0; it < iters; it++) {
    if (every && it % every === 0) snaps.push(W.map((row) => [...row]));
    const P = gram(W);
    W = W.map((row, i) =>
      row.map((w, k) => {
        let num = 0, den = 0;
        for (let j = 0; j < n; j++) {
          if (M && !M[i][j]) continue;
          num += S[i][j] * W[j][k];
          den += P[i][j] * W[j][k];
        }
        return w * (0.5 + (0.5 * num) / (den + 1e-9));
      })
    );
  }
  snaps.push(W);
  return { W, snaps };
}

function holdout(n, fraction, rand) {
  const M = Array.from({ length: n }, () => Array(n).fill(1));
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) if (rand() < fraction) M[i][j] = M[j][i] = 0;
  return M;
}

function heldout(S, M, W) {
  const P = gram(W);
  const held = [];
  S.forEach((row, i) => row.forEach((v, j) => M[i][j] || held.push([v, P[i][j]])));
  const mean = held.reduce((s, h) => s + h[0], 0) / held.length;
  const sse = held.reduce((s, h) => s + (h[0] - h[1]) ** 2, 0);
  const sst = held.reduce((s, h) => s + (h[0] - mean) ** 2, 0);
  return { mse: sse / held.length, r2: 1 - sse / sst };
}

function cvCurve(S, ranks, seed, folds = 5) {
  const rand = mulberry(seed);
  const masks = Array.from({ length: folds }, () => holdout(S.length, 0.25, rand));
  return ranks.map(
    (rank) => masks.reduce((s, M, f) => s + heldout(S, M, fit(S, M, rank, seed + f).W).mse, 0) / folds
  );
}

function matchOrder(W, truth) {
  const column = (A, k) => A.map((row) => row[k]);
  const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
  const cosine = (a, b) => dot(a, b) / Math.sqrt(dot(a, a) * dot(b, b) + 1e-12);
  const free = new Set(W[0].map((_, k) => k));
  return truth[0].map((_, t) => {
    const best = [...free].sort((a, b) => cosine(column(W, b), column(truth, t)) - cosine(column(W, a), column(truth, t)))[0];
    free.delete(best);
    return best;
  });
}

const reorder = (W, order) => W.map((row) => order.map((k) => row[k]));

if (typeof module !== "undefined")
  module.exports = { DIMS, ITEMS, mulberry, gram, similarity, fit, holdout, heldout, cvCurve, matchOrder, reorder };
