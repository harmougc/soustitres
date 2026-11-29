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

let asr = null;
async function load() {
  if (asr) return asr;
  post({ type: 'status', text: 'Chargement du modèle de reconnaissance vocale…' });
  asr = await pipeline('automatic-speech-recognition', 'Xenova/whisper-base', { dtype: 'q8', device: 'wasm' });
  return asr;
}

// Coupe l'audio en fenêtres de 20 à 28 s, au moment le plus silencieux
function windows(a, sr) {
  const out = []; let start = 0;
  const minL = 20 * sr, maxL = 28 * sr, hop = Math.floor(sr * 0.05);
  while (a.length - start > maxL) {
    let best = start + maxL, bestE = Infinity;
    for (let i = start + minL; i < start + maxL - hop; i += hop) {
      let e = 0; for (let j = i; j < i + hop; j++) e += a[j] * a[j];
      if (e < bestE) { bestE = e; best = i + (hop >> 1); }
    }
    out.push([start, best]); start = best;
  }
  out.push([start, a.length]);
  return out;
}

async function run({ audio, language }) {
  const t = await load();
  const sr = 16000, wins = windows(audio, sr), words = [];
  post({ type: 'status', text: 'Écoute de la vidéo…' });
  post({ type: 'progress', done: 0, total: wins.length });
  for (let k = 0; k < wins.length; k++) {
    const [a, b] = wins[k], off = a / sr;
    const seg = audio.subarray(a, b);
    // Horodatage par phrase (le mode mot par mot de ce modèle est instable) ;
    // les mots sont ensuite répartis dans chaque phrase.
    const res = await t(seg, { language, task: 'transcribe', return_timestamps: true });
    res.phrases = true;
    for (const c of res.chunks || []) {
      const txt = (c.text || '').trim(); if (!txt) continue;
      let [s, e] = c.timestamp || [0, null];
      s = (s ?? 0) + off; e = e == null ? Math.min(b / sr, s + 0.6) : e + off;
      words.push({ t: txt, s, e, phrase: !!res.phrases });
    }
    post({ type: 'progress', done: k + 1, total: wins.length });
  }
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
