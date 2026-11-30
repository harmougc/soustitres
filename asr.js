// Transcription Whisper dans le navigateur (module worker, ou import direct en secours)
import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.5/dist/transformers.min.js';

const inWorker = typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope;
let post = m => self.postMessage(m);
export function setPost(f) { post = f; }

// Bibliothèque et modèle chargés depuis leurs serveurs publics, puis gardés en cache par le navigateur
env.allowRemoteModels = true;
env.allowLocalModels = false;
env.useBrowserCache = true;
env.backends.onnx.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.5/dist/';

// Suivi du téléchargement pour la barre de progression
const rawFetch = globalThis.fetch.bind(globalThis);
globalThis.fetch = async (input, init) => {
  const url = typeof input === 'string' ? input : (input && input.url) || String(input);
  const r = await rawFetch(input, init);
  if (!r.ok || !r.body || !/\.(onnx|wasm|json)(\?|$)/.test(url)) return r;
  const total = +r.headers.get('content-length') || 0; let loaded = 0, last = 0;
  const ts = new TransformStream({ transform(chunk, ctl) { loaded += chunk.length; if (loaded - last > 400000) { last = loaded; post({ type: 'dl', url, loaded, total: Math.max(total, loaded) }); } ctl.enqueue(chunk); }, flush() { post({ type: 'dl', url, loaded, total: loaded }); } });
  return new Response(r.body.pipeThrough(ts), { status: r.status, statusText: r.statusText, headers: r.headers });
};

const pipes = {};
async function load(model) {
  if (pipes[model]) return pipes[model];
  post({ type: 'status', text: 'Chargement du modèle de reconnaissance vocale…' });
  pipes[model] = await pipeline('automatic-speech-recognition', model, { dtype: 'q8', device: 'wasm' });
  return pipes[model];
}

// Détection de la voix : on repère, par tranches de 20 ms, les moments où quelqu'un parle
function voiced(a, sr) {
  const F = Math.round(sr * 0.02), n = Math.floor(a.length / F), rms = new Float32Array(n);
  for (let i = 0; i < n; i++) { let e = 0; for (let j = i * F; j < (i + 1) * F; j++) e += a[j] * a[j]; rms[i] = Math.sqrt(e / F); }
  const sorted = Array.from(rms).sort((x, y) => x - y), lo = sorted[Math.floor(n * 0.15)] || 0, hi = sorted[Math.floor(n * 0.97)] || 0;
  const thr = lo + (hi - lo) * 0.12;
  const v = new Uint8Array(n); for (let i = 0; i < n; i++) v[i] = rms[i] > thr ? 1 : 0;
  // bouche les petits trous (< 150 ms) et enlève les bruits isolés (< 60 ms)
  const fill = (val, max) => { let i = 0; while (i < n) { if (v[i] === val) { let j = i; while (j < n && v[j] === val) j++; if (j - i <= max && i > 0 && j < n) for (let k = i; k < j; k++) v[k] = 1 - val; i = j; } else i++; } };
  fill(0, 7); fill(1, 3);
  const iv = []; let i = 0;
  while (i < n) { if (v[i]) { let j = i; while (j < n && v[j]) j++; iv.push([i * 0.02, j * 0.02]); i = j; } else i++; }
  return iv;
}
function clipIv(iv, lo, hi) { const out = []; for (const [a, b] of iv) { const x = Math.max(a, lo), y = Math.min(b, hi); if (y - x > 0.01) out.push([x, y]); } return out; }
// Place chaque mot sur les moments où la voix est réellement présente :
// chaque bloc de voix est rattaché à la phrase du modèle qui le recouvre le plus.
function alignWindow(segs, iv, winLen) {
  const out = [], parts = segs.map(() => []);
  if (!segs.length) return out;
  const ov = (a, b, g) => Math.max(0, Math.min(b, g.e) - Math.max(a, g.s));
  let minIdx = 0;
  for (const [a, b] of iv) {
    const ovs = segs.map(g => ov(a, b, g)), big = ovs.map((o, i) => o > 0.25 ? i : -1).filter(i => i >= minIdx);
    if (big.length >= 2) {
      // parole continue sur plusieurs phrases : on coupe le bloc aux frontières annoncées
      for (let k = 0; k < big.length; k++) {
        const i = big[k], x = k === 0 ? a : Math.max(a, (segs[big[k - 1]].e + segs[i].s) / 2), y = k === big.length - 1 ? b : Math.min(b, (segs[i].e + segs[big[k + 1]].s) / 2);
        if (y > x) parts[i].push([x, y]);
      }
      minIdx = big[big.length - 1];
      continue;
    }
    let best = -1, bo = 0; ovs.forEach((o, i) => { if (i >= minIdx && o > bo) { bo = o; best = i; } });
    if (best < 0) { let bd = Infinity; segs.forEach((g, i) => { if (i < minIdx) return; const d = Math.min(Math.abs(a - g.e), Math.abs(b - g.s)); if (d < bd) { bd = d; best = i; } }); if (bd > 1.5) continue; }
    parts[best].push([a, b]); minIdx = best;
  }
  segs.forEach((g, i) => {
    let P = parts[i];
    if (!P.length) { const prevEnd = out.length ? out[out.length - 1].e : 0; const x = Math.max(prevEnd, g.s); P = [[x, Math.max(x + 0.3, g.e)]]; }
    const ws = g.t.split(/\s+/).filter(Boolean), L = ws.reduce((a, w) => a + w.length + 1, 0) || 1, V = P.reduce((a, [x, y]) => a + y - x, 0);
    const at = f => { let r = f * V; for (const [x, y] of P) { if (r <= y - x + 1e-9) return x + r; r -= y - x; } return P[P.length - 1][1]; };
    let acc = 0;
    for (const w of ws) { const s0 = at(acc / L); acc += w.length + 1; out.push({ t: w, s: s0, e: Math.max(s0 + 0.05, at((acc - 1) / L)) }); }
  });
  return out;
}

function cleanSegs(chunks, off, maxT) {
  const segs = [];
  for (const c of chunks || []) {
    const txt = (c.text || '').trim(); if (!txt) continue;
    let [s, e] = c.timestamp || [0, null];
    s = (s ?? 0) + off; e = e == null ? Math.min(maxT, s + 2) : Math.min(e + off, maxT);
    if (s >= maxT - 0.05) continue; // texte inventé après la fin du son
    const norm = txt.toLowerCase().replace(/[^\p{L}\p{N} ]/gu, '');
    if (segs.length && segs[segs.length - 1].n === norm) continue; // répétition inventée par le modèle
    segs.push({ t: txt, n: norm, s, e: Math.max(e, s + 0.2) });
  }
  return segs;
}
async function transcribe(t, a, language) {
  // découpage automatique en morceaux de 30 s qui se chevauchent : toute la durée est transcrite
  return t(a, { language, task: 'transcribe', return_timestamps: true, chunk_length_s: 30, stride_length_s: 5 });
}
async function run({ audio, language, model }) {
  const t = await load(model || 'Xenova/whisper-small');
  const sr = 16000, total = audio.length / sr;
  post({ type: 'status', text: 'Écoute de la vidéo…' });
  post({ type: 'listen', total });
  let segs = cleanSegs((await transcribe(t, audio, language)).chunks, 0, total);
  const iv = voiced(audio, sr);
  // Vérification : des passages où l'on parle mais sans texte ? On les retranscrit à part.
  const covered = (a, b) => segs.some(g => Math.min(b, g.e + 0.5) - Math.max(a, g.s - 0.5) > 0);
  const holes = []; for (const [a, b] of iv) if (!covered(a, b)) { const h = holes[holes.length - 1]; if (h && a - h[1] < 1.5) h[1] = b; else holes.push([a, b]); }
  for (const [a, b] of holes) {
    if (b - a < 1.2) continue;
    post({ type: 'status', text: 'Vérification des passages manqués…' });
    const x = Math.max(0, a - 0.3), y = Math.min(total, b + 0.3);
    const extra = cleanSegs((await transcribe(t, audio.subarray(Math.floor(x * sr), Math.ceil(y * sr)), language)).chunks, x, y);
    segs = segs.concat(extra).sort((p, q) => p.s - q.s);
  }
  const words = alignWindow(segs, iv, total);
  post({ type: 'done', words });
}

export async function handle(m) {
  try {
    if (m.type === 'run') await run(m);
    else if (m.type === 'warm') { await load(); post({ type: 'ready' }); }
  } catch (e) {
    post({ type: 'error', message: String(e && e.message || e) });
  }
}
if (inWorker) self.onmessage = e => handle(e.data);
