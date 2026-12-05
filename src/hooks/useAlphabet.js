import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import ASL_SEED from '../data/aslSeed.json';
import { drawLandmarks, estimateFps, extractPoseAndHands, loadEngine, nextTs, seekTo } from './useIslRecogniser.js';

/* Alphabets.
   Letters are recognised by nearest-neighbour matching on the shape of the hand (21 landmarks, normalised).
   Two sources: (1) starter shapes for the ASL fingerspelling alphabet, read from a chart photo, and
   (2) letters the user records with the camera (Teach letters panel). A letter the user has recorded
   replaces its starter shape. Everything lives in this browser's localStorage and never leaves the device. */

const KEY = 'signsphere.alphabet.v2';
const SEED_KEY = 'signsphere.alphabet.seed';
export const LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('');
const HAND_FROM = 33;      // feature slice used: both normalised hand shapes (126 numbers), independent of where the hand is
const SAMPLES_PER_TAKE = 40;
const K = 5;

const load = () => { try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch { return {}; } };
const hasHands = (f) => { for (let i = HAND_FROM; i < f.length; i++) if (f[i] !== 0) return true; return false; };
const vec = (f) => Float32Array.from(f.subarray(HAND_FROM));

const rotXY = (v, th) => {
  const out = Float32Array.from(v); const c = Math.cos(th), sn = Math.sin(th);
  for (let i = 0; i < out.length; i += 3) { const x = v[i], y = v[i + 1]; out[i] = c * x - sn * y; out[i + 1] = sn * x + c * y; }
  return out;
};
const mirror = (v) => { const out = Float32Array.from(v); for (let i = 0; i < out.length; i += 3) out[i] = -out[i]; return out; };

/** Starter shapes: one photo per letter, expanded with small rotations and a mirrored (left-hand) copy. */
function seedPoints() {
  const pts = [];
  for (const [letter, base] of Object.entries(ASL_SEED)) {
    const v = new Float32Array(126); v.set(base); // one hand in the first slot, second slot empty
    for (const flip of [false, true]) for (const deg of [-20, -10, 0, 10, 20]) {
      const w = flip ? mirror(v) : v;
      pts.push({ letter, v: rotXY(w, (deg * Math.PI) / 180), seed: true });
    }
  }
  return pts;
}
const SEED_POINTS = seedPoints();
export const SEED_LETTERS = new Set(Object.keys(ASL_SEED));

/** Build a matcher from the user's recordings {letter: [[...126 numbers], ...]} plus (optionally) the starter shapes. */
export function buildModel(samples, useSeed = true) {
  const pts = [];
  for (const [letter, list] of Object.entries(samples)) for (const v of list) pts.push({ letter, v: Float32Array.from(v) });
  const taught = new Set(pts.map((p) => p.letter));
  if (useSeed) for (const p of SEED_POINTS) if (!taught.has(p.letter)) pts.push(p);
  const letters = new Set(pts.map((p) => p.letter));
  const dist = (a, b) => { let d = 0; for (let i = 0; i < a.length; i++) { const x = a[i] - b[i]; d += x * x; } return Math.sqrt(d); };
  return { pts, letters, dist, ready: letters.size >= 2 };
}

// distances are in normalised hand units: ~0.5 = clearly the same shape, ~1.4 = a different letter, 2.4+ = not a letter
const REACH = 2.4;

/** Per-letter scores (0–1) for one frame vector. */
export function classify(model, v) {
  if (!model.ready) return null;
  const near = model.pts.map((p) => ({ letter: p.letter, d: model.dist(p.v, v) })).sort((a, b) => a.d - b.d).slice(0, K);
  const closeness = Math.max(0, Math.min(1, 1.15 - near[0].d / REACH));
  const votes = {};
  let tot = 0;
  for (const n of near) { const w = 1 / (n.d + 0.05); votes[n.letter] = (votes[n.letter] || 0) + w; tot += w; }
  return Object.entries(votes).map(([label, w]) => ({ label, p: (w / tot) * closeness })).sort((a, b) => b.p - a.p);
}

export function useAlphabetStore() {
  const [samples, setSamples] = useState(load);
  const [useSeed, setUseSeedState] = useState(() => localStorage.getItem(SEED_KEY) !== 'off');
  const setUseSeed = (on) => { setUseSeedState(on); try { localStorage.setItem(SEED_KEY, on ? 'on' : 'off'); } catch { /* ignore */ } };
  const model = useMemo(() => buildModel(samples, useSeed), [samples, useSeed]);
  const save = (next) => { setSamples(next); try { localStorage.setItem(KEY, JSON.stringify(next)); } catch { /* storage full */ } };
  const add = useCallback((letter, list) => setSamples((cur) => {
    const next = { ...cur, [letter]: [...(cur[letter] || []), ...list].slice(-120) };
    try { localStorage.setItem(KEY, JSON.stringify(next)); } catch { /* storage full */ }
    return next;
  }), []);
  const clear = (letter) => { const n = { ...samples }; delete n[letter]; save(n); };
  const clearAll = () => save({});
  const counts = Object.fromEntries(Object.entries(samples).map(([k, v]) => [k, v.length]));
  return { samples, counts, add, clear, clearAll, taught: Object.keys(samples).length, useSeed, setUseSeed, model, ready: model.letters.size };
}

const IDLE = { conf: 0, held: 0, status: 'idle', label: null, alts: [], modelReady: false, error: '' };

/** Live alphabet recogniser (camera). Same output contract as useIslRecogniser. */
export function useAlphabetRecogniser({ enabled, active, videoRef, canvasRef, model: liveModel, threshold, holdSec, onCommit }) {
  const [out, setOut] = useState(IDLE);
  const [rec, setRec] = useState(null); // { letter, got, total } while recording
  const recRef = useRef(null);
  const cfg = useRef({});
  cfg.current = { threshold, holdSec, onCommit };
  const modelRef = useRef(liveModel);
  useEffect(() => { modelRef.current = liveModel; }, [liveModel]);

  useEffect(() => {
    if (!enabled) return;
    let alive = true;
    loadEngine().then(() => alive && setOut((o) => ({ ...o, modelReady: true, error: '' })))
      .catch((e) => alive && setOut((o) => ({ ...o, error: e?.message || 'Could not load the hand tracker' })));
    return () => { alive = false; };
  }, [enabled]);

  const startRecording = useCallback((letter, onDone) => {
    recRef.current = { letter, list: [], onDone, until: performance.now() + 1200 }; // 1.2 s to get the hand in place
    setRec({ letter, got: 0, total: SAMPLES_PER_TAKE, getReady: true });
  }, []);
  const cancelRecording = useCallback(() => { recRef.current = null; setRec(null); }, []);

  useEffect(() => {
    if (!enabled || !active) {
      setOut((o) => ({ ...IDLE, modelReady: o.modelReady, error: o.error }));
      const c = canvasRef?.current; c?.getContext('2d')?.clearRect(0, 0, c.width, c.height);
      return;
    }
    let raf = 0, lastTime = -1, prev = performance.now();
    let candidate = null, held = 0, committed = false, ema = {};

    // loadEngine() is cached, so resolve it once and then run the loop synchronously
    let stopped = false;
    loadEngine().then((eng) => {
      if (stopped) return;
      const loop = (now) => {
        raf = requestAnimationFrame(loop);
        const dt = Math.min(0.1, (now - prev) / 1000); prev = now;
        const video = videoRef?.current;
        if (!video || video.readyState < 2 || video.currentTime === lastTime) return;
        lastTime = video.currentTime;
        const ts = nextTs();
        const hRes = eng.hand.detectForVideo(video, ts);
        const pRes = eng.pose.detectForVideo(video, ts);
        drawLandmarks(canvasRef?.current, video, hRes, pRes);
        const f = extractPoseAndHands(hRes, pRes);
        const seen = f && hasHands(f);

        // recording a letter
        const r = recRef.current;
        if (r && now >= r.until) {
          if (seen) { r.list.push(Array.from(vec(f), (x) => +x.toFixed(3))); setRec({ letter: r.letter, got: r.list.length, total: SAMPLES_PER_TAKE }); }
          if (r.list.length >= SAMPLES_PER_TAKE) { recRef.current = null; setRec(null); r.onDone?.(r.letter, r.list); }
        } else if (r) setRec({ letter: r.letter, got: 0, total: SAMPLES_PER_TAKE, getReady: true });

        const model = modelRef.current;
        if (!model.ready) { setOut((o) => ({ ...o, status: 'waiting', modelReady: true, label: null, conf: 0, held: 0, alts: [], needTeach: true })); return; }
        if (!seen || r) {
          candidate = null; held = 0; committed = false; ema = {};
          setOut((o) => (o.status === 'waiting' && !o.needTeach ? o : { conf: 0, held: 0, status: 'waiting', label: null, alts: [], modelReady: true, error: '' }));
          return;
        }
        const raw = classify(model, vec(f)) || [];
        const next = {};
        for (const { label, p } of raw) next[label] = p;
        for (const k of new Set([...Object.keys(ema), ...Object.keys(next)])) ema[k] = 0.6 * (ema[k] || 0) + 0.4 * (next[k] || 0);
        const ranked = Object.entries(ema).map(([label, p]) => ({ label, p })).sort((a, b) => b.p - a.p);
        const top = ranked[0];
        if (!top) return;
        const { threshold: thr, holdSec: hold, onCommit } = cfg.current;
        let status = 'reading';
        if (top.p >= thr) {
          if (candidate !== top.label) { candidate = top.label; held = 0; committed = false; }
          held += dt;
          if (held >= hold) { status = 'locked'; if (!committed) { committed = true; onCommit?.(top.label, top.p); } } else status = 'holding';
        } else {
          held = Math.max(0, held - dt * 2);
          if (held === 0) { candidate = null; committed = false; }
          status = top.p > 0.3 ? 'unsure' : 'reading';
        }
        setOut({ conf: top.p, held, status, label: top.label, alts: ranked.slice(1, 4), modelReady: true, error: '' });
      };
      raf = requestAnimationFrame(loop);
    }).catch(() => {});
    return () => { stopped = true; cancelAnimationFrame(raf); };
  }, [enabled, active, videoRef, canvasRef]);

  return { ...out, recording: rec, startRecording, cancelRecording };
}

/** Analyse an uploaded video for alphabet letters. Same result shape as analyseVideo. */
export async function analyseAlphabet(video, model, { threshold = 0.5, onProgress, isCancelled = () => false } = {}) {
  const eng = await loadEngine();
  if (!model.ready) throw new Error('No letters available. Turn on the ASL starter letters or teach at least two letters, then upload again.');
  video.pause();
  if (!video.videoWidth || !video.videoHeight) {
    throw new Error('This browser cannot decode this video (unsupported format). Try an MP4 (H.264) or WebM file.');
  }
  const dur = video.duration;
  const FPS = await estimateFps(video);
  video.playbackRate = 1;
  const total = Math.max(1, Math.floor(dur * FPS));
  const frames = []; // { t, label|null, p }
  let ema = {};
  for (let f = 0; f < total; f++) {
    if (isCancelled()) return null;
    const t = Math.min(dur - 0.001, (f + 0.5) / FPS);
    await seekTo(video, t);
    let hRes = null, pRes = null;
    try { const ts = nextTs(); hRes = eng.hand.detectForVideo(video, ts); pRes = eng.pose.detectForVideo(video, ts); } catch { /* skip frame */ }
    drawLandmarks(document.querySelector('.viewer__frame canvas'), video, hRes, pRes);
    const feat = extractPoseAndHands(hRes, pRes);
    if (feat && hasHands(feat)) {
      const raw = classify(model, vec(feat)) || [];
      const next = {}; for (const { label, p } of raw) next[label] = p;
      for (const k of new Set([...Object.keys(ema), ...Object.keys(next)])) ema[k] = 0.6 * (ema[k] || 0) + 0.4 * (next[k] || 0);
      const top = Object.entries(ema).sort((a, b) => b[1] - a[1])[0];
      frames.push({ t, label: top[0], p: top[1] });
    } else { frames.push({ t, label: null, p: 0 }); ema = {}; }
    if (f % 3 === 0) onProgress?.(Math.round(((f + 1) / total) * 100));
  }
  onProgress?.(100);
  video.currentTime = 0;

  // runs of the same confident letter, tolerating short flickers
  const minFrames = Math.max(3, Math.round(FPS * 0.35));
  const segs = [];
  let cur = null, gap = 0;
  for (const fr of frames) {
    const ok = fr.label && fr.p >= threshold * 0.8;
    if (ok && cur && cur.label === fr.label) { cur.end = fr.t; cur.n++; cur.sum += fr.p; gap = 0; }
    else if (!ok && cur && ++gap <= 2) { /* tolerate */ }
    else { if (cur) segs.push(cur); cur = ok ? { label: fr.label, start: fr.t, end: fr.t, n: 1, sum: fr.p } : null; gap = 0; }
  }
  if (cur) segs.push(cur);
  const found = [];
  for (const s of segs.filter((x) => x.n >= minFrames)) {
    const last = found.at(-1);
    // the same letter split by a brief flicker is one letter; a real repeat needs a pause
    if (last && last.label === s.label && s.start - last.end < 0.5) { last.end = s.end; last.conf = (last.conf * last.n + s.sum) / (last.n + s.n); last.n += s.n; }
    else found.push({ label: s.label, start: s.start, end: s.end, conf: s.sum / s.n, n: s.n });
  }

  const tally = {};
  for (const fr of frames) if (fr.label) tally[fr.label] = (tally[fr.label] || 0) + fr.p;
  const sum = Object.values(tally).reduce((a, b) => a + b, 0);
  const overall = Object.entries(tally).map(([label, v]) => ({ label, p: v / sum })).sort((a, b) => b.p - a.p).slice(0, 4);
  return { segments: found, overall, duration: dur, windows: frames.length };
}
