import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import ASL_SEED from '../data/aslSeed.json';
import { drawLandmarks, knownDuration, loadEngine, nextTs, seekTo } from './useIslRecogniser.js';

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

const load = () => { try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch { return {}; } };
/** Hand shapes from a HandLandmarker result: 2 slots × 21 points × 3, wrist-relative and scaled by hand size. */
function handVec(hRes) {
  const hands = hRes?.landmarks || [];
  if (!hands.length) return null;
  const out = new Float32Array(126);
  [...hands].sort((a, b) => a[0].x - b[0].x).slice(0, 2).forEach((c, h) => {
    const w = c[0];
    const raw = Math.hypot(c[9].x - w.x, c[9].y - w.y, (c[9].z || 0) - (w.z || 0));
    const sc = raw > 1e-4 ? raw : 1;
    for (let i = 0; i < 21; i++) {
      out[h * 63 + i * 3] = (c[i].x - w.x) / sc;
      out[h * 63 + i * 3 + 1] = (c[i].y - w.y) / sc;
      out[h * 63 + i * 3 + 2] = ((c[i].z || 0) - (w.z || 0)) / sc;
    }
  });
  return out;
}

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
  // thumb points and depth (z) vary most between people and cameras, so they count for less
  const wt = new Float32Array(126);
  for (let i = 0; i < 126; i++) { const pt = Math.floor(i / 3) % 21; wt[i] = (pt >= 1 && pt <= 4 ? 0.6 : 1) * (i % 3 === 2 ? 0.5 : 1); }
  const dist = (a, b) => { let d = 0; for (let i = 0; i < a.length; i++) { const x = (a[i] - b[i]) * wt[i]; d += x * x; } return Math.sqrt(d); };
  return { pts, letters, dist, ready: letters.size >= 2 };
}

// Distances are in normalised hand units: ~0.5 = clearly the same shape, ~1.4 = a different letter, 2.8+ = not a letter.
const SURE = 1.8;   // at or below this distance a match counts as fully close
const GONE = 3.6;   // at or above this distance nothing is a letter
const TAU = 0.5;    // how quickly confidence falls when a second letter is nearly as close

/** Scores (0–1) per letter for one hand-shape vector: how clearly one letter is nearest, times how close it is. */
export function classify(model, v) {
  if (!model.ready) return null;
  const best = new Map();
  for (const p of model.pts) {
    const d = model.dist(p.v, v);
    const cur = best.get(p.letter);
    if (cur === undefined || d < cur) best.set(p.letter, d);
  }
  const arr = [...best].map(([label, d]) => ({ label, d })).sort((x, y) => x.d - y.d).slice(0, 5);
  const d0 = arr[0].d;
  const gate = Math.max(0, Math.min(1, (GONE - d0) / (GONE - SURE)));
  const w = arr.map((x) => Math.exp(-(x.d - d0) / TAU));
  const tot = w.reduce((a2, b2) => a2 + b2, 0);
  return arr.slice(0, 4).map((x, i) => ({ label: x.label, p: (w[i] / tot) * gate, d: x.d }));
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
        const hRes = eng.hand.detectForVideo(video, nextTs());
        drawLandmarks(canvasRef?.current, video, hRes, null);
        const f = handVec(hRes);
        const seen = !!f;

        // recording a letter
        const r = recRef.current;
        if (r && now >= r.until) {
          if (seen) { r.list.push(Array.from(f, (x) => +x.toFixed(3))); setRec({ letter: r.letter, got: r.list.length, total: SAMPLES_PER_TAKE }); }
          if (r.list.length >= SAMPLES_PER_TAKE) { recRef.current = null; setRec(null); r.onDone?.(r.letter, r.list); }
        } else if (r) setRec({ letter: r.letter, got: 0, total: SAMPLES_PER_TAKE, getReady: true });

        const model = modelRef.current;
        if (!model.ready) { setOut((o) => ({ ...o, status: 'waiting', modelReady: true, label: null, conf: 0, held: 0, alts: [], needTeach: true })); return; }
        if (!seen || r) {
          candidate = null; held = 0; committed = false; ema = {};
          setOut((o) => (o.status === 'waiting' && !o.needTeach ? o : { conf: 0, held: 0, status: 'waiting', label: null, alts: [], modelReady: true, error: '' }));
          return;
        }
        const raw = classify(model, f) || [];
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

/** Analyse an uploaded video for alphabet letters. Same result shape as analyseVideo.
 *  Letters are still hand shapes, so only the hand tracker runs, on a downscaled copy of about 12 frames a second. */
export async function analyseAlphabet(video, model, { threshold = 0.5, onProgress, isCancelled = () => false } = {}) {
  if (!model.ready) throw new Error('No letters available. Turn on the ASL starter letters or teach at least two letters, then upload again.');
  const eng = await loadEngine();
  video.pause();
  if (!video.videoWidth || !video.videoHeight) {
    throw new Error('This browser cannot decode this video (unsupported format). Try an MP4 (H.264) or WebM file.');
  }
  const dur = await knownDuration(video);
  if (!dur) throw new Error('Could not read the length of this video.');
  const FPS = 12;
  const total = Math.max(1, Math.floor(dur * FPS));
  const sc = Math.min(1, 384 / Math.max(video.videoWidth, video.videoHeight));
  const cv = document.createElement('canvas');
  cv.width = Math.round(video.videoWidth * sc); cv.height = Math.round(video.videoHeight * sc);
  const ctx = cv.getContext('2d', { willReadFrequently: false });
  const overlay = document.querySelector('.viewer__frame canvas');
  const frames = []; // { t, label|null, p }
  let ema = {};
  for (let f = 0; f < total; f++) {
    if (isCancelled()) return null;
    const t = Math.min(dur - 0.001, (f + 0.5) / FPS);
    await seekTo(video, t);
    ctx.drawImage(video, 0, 0, cv.width, cv.height);
    let hRes = null;
    try { hRes = eng.hand.detectForVideo(cv, nextTs()); } catch { /* skip a frame the tracker cannot read */ }
    drawLandmarks(overlay, video, hRes, null);
    const v = handVec(hRes);
    if (v) {
      const raw = classify(model, v) || [];
      const next = {}; for (const { label, p } of raw) next[label] = p;
      for (const k of new Set([...Object.keys(ema), ...Object.keys(next)])) ema[k] = 0.5 * (ema[k] || 0) + 0.5 * (next[k] || 0);
      const top = Object.entries(ema).sort((a, b) => b[1] - a[1])[0];
      frames.push({ t, label: top[0], p: top[1] });
    } else { frames.push({ t, label: null, p: 0 }); ema = {}; }
    onProgress?.(Math.round(((f + 1) / total) * 100));
  }
  onProgress?.(100);
  video.currentTime = 0;

  // runs of the same confident letter, tolerating short flickers
  const minFrames = Math.max(2, Math.round(FPS * 0.3));
  const segs = [];
  let cur = null, gap = 0;
  for (const fr of frames) {
    const ok = fr.label && fr.p >= threshold * 0.8;
    if (ok && cur && cur.label === fr.label) { cur.end = fr.t; cur.n++; cur.sum += fr.p; gap = 0; }
    else if (!ok && cur && ++gap <= 1) { /* tolerate one bad frame */ }
    else { if (cur) segs.push(cur); cur = ok ? { label: fr.label, start: fr.t, end: fr.t, n: 1, sum: fr.p } : null; gap = 0; }
  }
  if (cur) segs.push(cur);
  const found = [];
  for (const s2 of segs.filter((x) => x.n >= minFrames)) {
    const last = found.at(-1);
    // the same letter split by a brief flicker is one letter; a real repeat needs a pause
    if (last && last.label === s2.label && s2.start - last.end < 0.5) { last.end = s2.end; last.conf = (last.conf * last.n + s2.sum) / (last.n + s2.n); last.n += s2.n; }
    else found.push({ label: s2.label, start: s2.start, end: s2.end, conf: s2.sum / s2.n, n: s2.n });
  }

  // best guesses over the whole video: average confidence of each letter over the frames where it led
  const tally = {};
  for (const fr of frames) if (fr.label) { const e = tally[fr.label] || (tally[fr.label] = { sum: 0, n: 0 }); e.sum += fr.p; e.n++; }
  const overall = Object.entries(tally).map(([label, e]) => ({ label, p: e.sum / e.n, n: e.n })).sort((a, b) => b.n - a.n).slice(0, 4);
  return { segments: found, overall, duration: dur, windows: frames.length };
}
