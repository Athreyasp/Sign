import { useEffect, useRef, useState } from 'react';
import { FilesetResolver, HandLandmarker, PoseLandmarker } from '@mediapipe/tasks-vision';
import * as ort from 'onnxruntime-web';

const IDLE = { conf: 0, held: 0, status: 'idle', label: null, alts: [], modelReady: false, error: '' };
const SEQ_LEN = 60;
const IDLE_LABEL = '__idle__';
const MIN_FRAMES = 30;
const FEAT_DIM = 159;
const POSE_IDX = [0, 11, 12, 13, 14, 15, 16, 23, 24];

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

// Single-threaded WASM works in Vite without COOP/COEP headers
ort.env.wasm.numThreads = 1;

function normalizeHand(coords) {
  const wrist = coords[0];
  const dx = coords[9].x - wrist.x;
  const dy = coords[9].y - wrist.y;
  const dz = (coords[9].z || 0) - (wrist.z || 0);
  const raw = Math.hypot(dx, dy, dz);
  const scale = raw > 1e-4 ? raw : 1.0;
  const out = new Float32Array(63);
  for (let i = 0; i < 21; i++) {
    out[i * 3] = (coords[i].x - wrist.x) / scale;
    out[i * 3 + 1] = (coords[i].y - wrist.y) / scale;
    out[i * 3 + 2] = ((coords[i].z || 0) - (wrist.z || 0)) / scale;
  }
  return out;
}

export function extractPoseAndHands(hRes, pRes) {
  const handsList = hRes?.landmarks || [];
  const poseList = pRes?.landmarks || [];
  if (handsList.length === 0 && poseList.length === 0) return null;

  const feat = new Float32Array(FEAT_DIM);
  let midX = 0.5, midY = 0.5, midZ = 0.0;
  let shoulderWidth = 0.25;

  if (poseList.length > 0) {
    const plms = poseList[0];
    const lSh = plms[11];
    const rSh = plms[12];
    midX = (lSh.x + rSh.x) / 2;
    midY = (lSh.y + rSh.y) / 2;
    midZ = ((lSh.z || 0) + (rSh.z || 0)) / 2;
    const sw = Math.hypot(lSh.x - rSh.x, lSh.y - rSh.y, (lSh.z || 0) - (rSh.z || 0));
    if (sw > 1e-4) shoulderWidth = sw;

    for (let i = 0; i < POSE_IDX.length; i++) {
      const p = plms[POSE_IDX[i]];
      feat[i * 3] = (p.x - midX) / shoulderWidth;
      feat[i * 3 + 1] = (p.y - midY) / shoulderWidth;
      feat[i * 3 + 2] = ((p.z || 0) - midZ) / shoulderWidth;
    }
  }

  if (handsList.length > 0) {
    const sorted = [...handsList].sort((a, b) => a[0].x - b[0].x);
    for (let h = 0; h < Math.min(2, sorted.length); h++) {
      const coords = sorted[h];
      feat[27 + h * 3] = (coords[0].x - midX) / shoulderWidth;
      feat[27 + h * 3 + 1] = (coords[0].y - midY) / shoulderWidth;
      feat[27 + h * 3 + 2] = ((coords[0].z || 0) - midZ) / shoulderWidth;
      feat.set(normalizeHand(coords), 33 + h * 63);
    }
  }

  return feat;
}

export function drawLandmarks(canvas, video, hRes, pRes) {
  if (!canvas || !video || !video.videoWidth || !video.videoHeight) return;
  if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
  }
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const w = canvas.width;
  const h = canvas.height;

  const pose = pRes?.landmarks?.[0];
  if (pose) {
    ctx.fillStyle = 'rgba(139, 92, 246, 0.8)';
    for (const idx of POSE_IDX) {
      const p = pose[idx];
      ctx.beginPath();
      ctx.arc(p.x * w, p.y * h, 4, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  const hands = hRes?.landmarks || [];
  for (const hand of hands) {
    ctx.strokeStyle = 'rgba(192, 79, 224, 0.9)';
    ctx.lineWidth = 2.5;
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.beginPath();
      ctx.moveTo(hand[a].x * w, hand[a].y * h);
      ctx.lineTo(hand[b].x * w, hand[b].y * h);
      ctx.stroke();
    }
    ctx.fillStyle = '#ffffff';
    for (const pt of hand) {
      ctx.beginPath();
      ctx.arc(pt.x * w, pt.y * h, 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function softmax(logits) {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const v = Math.exp(logits[i] - max);
    exps[i] = v;
    sum += v;
  }
  for (let i = 0; i < exps.length; i++) exps[i] /= sum;
  return exps;
}

// The model was trained on consecutive frames at ~25 fps. A browser may process far fewer frames per
// second, so the live window is built by TIME: the last WIN_SEC seconds, re-sampled to SEQ_LEN frames
// by interpolating between the frames that were actually processed.
const TARGET_FPS = 25;
/** Frames per second the hand/body models are actually keeping up with (shown next to the camera rate). */
export const liveStats = { fps: 0 };
const WIN_SEC = SEQ_LEN / TARGET_FPS;
const MIN_SPAN_MS = 1000;
function timeWindow(entries) {
  if (entries.length < 6) return null;
  const tEnd = entries[entries.length - 1].t;
  const span = Math.min(WIN_SEC * 1000, tEnd - entries[0].t);
  if (span < MIN_SPAN_MS) return null;
  const out = [];
  let j = 0;
  for (let k = 0; k < SEQ_LEN; k++) {
    const target = tEnd - span + (span * k) / (SEQ_LEN - 1);
    while (j < entries.length - 2 && entries[j + 1].t < target) j++;
    const a = entries[j], b = entries[Math.min(j + 1, entries.length - 1)];
    const w = b.t > a.t ? Math.min(1, Math.max(0, (target - a.t) / (b.t - a.t))) : 0;
    const f = new Float32Array(FEAT_DIM);
    for (let i = 0; i < FEAT_DIM; i++) f[i] = a.f[i] + (b.f[i] - a.f[i]) * w;
    out.push(f);
  }
  return out;
}

// Resamples buffer (length >= MIN_FRAMES) to exactly SEQ_LEN frames + velocity
function buildInputTensor(buffer) {
  const n = buffer.length;
  const resampled = new Array(SEQ_LEN);
  for (let t = 0; t < SEQ_LEN; t++) {
    const srcIdx = n >= SEQ_LEN ? n - SEQ_LEN + t : Math.floor((t * (n - 1)) / (SEQ_LEN - 1));
    resampled[t] = buffer[srcIdx];
  }

  const data = new Float32Array(SEQ_LEN * FEAT_DIM * 2);
  for (let t = 0; t < SEQ_LEN; t++) {
    const cur = resampled[t];
    const prev = t > 0 ? resampled[t - 1] : cur;
    const base = t * FEAT_DIM * 2;
    data.set(cur, base);
    for (let f = 0; f < FEAT_DIM; f++) {
      data[base + FEAT_DIM + f] = t > 0 ? cur[f] - prev[f] : 0;
    }
  }
  return new ort.Tensor('float32', data, [1, SEQ_LEN, FEAT_DIM * 2]);
}

async function createLandmarkers(vision) {
  try {
    return await Promise.all([
      HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: '/models/hand_landmarker.task', delegate: 'GPU' },
        runningMode: 'VIDEO',
        numHands: 2,
        minHandDetectionConfidence: 0.4,
      }),
      PoseLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: '/models/pose_landmarker_lite.task', delegate: 'GPU' },
        runningMode: 'VIDEO',
        numPoses: 1,
        minPoseDetectionConfidence: 0.4,
      }),
    ]);
  } catch {
    return await Promise.all([
      HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: '/models/hand_landmarker.task', delegate: 'CPU' },
        runningMode: 'VIDEO',
        numHands: 2,
        minHandDetectionConfidence: 0.4,
      }),
      PoseLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: '/models/pose_landmarker_lite.task', delegate: 'CPU' },
        runningMode: 'VIDEO',
        numPoses: 1,
        minPoseDetectionConfidence: 0.4,
      }),
    ]);
  }
}

let tsCounter = 0;
export const nextTs = () => { tsCounter = Math.max(tsCounter + 1, Math.round(performance.now())); return tsCounter; };

// Models are loaded once per page load and shared (survives StrictMode double-effects and page switches)
let engine = null;
let enginePromise = null;
let engineError = '';

export function loadEngine() {
  if (engine) return Promise.resolve(engine);
  if (!enginePromise) {
    enginePromise = (async () => {
      const [classes, session, vision] = await Promise.all([
        fetch('/models/isl_video_classes.json').then((r) => {
          if (!r.ok) throw new Error('Missing /models/isl_video_classes.json');
          return r.json();
        }),
        ort.InferenceSession.create('/models/isl_pose_hands_gru.onnx', { executionProviders: ['wasm'] }),
        FilesetResolver.forVisionTasks('/wasm/mediapipe'),
      ]);
      const [hand, pose] = await createLandmarkers(vision);
      engine = { session, classes, hand, pose };
      engineError = '';
      return engine;
    })().catch((err) => {
      enginePromise = null;
      engineError = err?.message || 'Failed to load ISL model';
      throw err;
    });
  }
  return enginePromise;
}

export default function useIslRecogniser({ enabled, active, keepOnPause, resetKey, videoRef, canvasRef, threshold, holdSec, onCommit }) {
  const [out, setOut] = useState(IDLE);
  const cfg = useRef({});
  cfg.current = { threshold, holdSec, onCommit };

  // Preload models as soon as the recogniser is enabled
  useEffect(() => {
    if (!enabled) return;
    let alive = true;
    loadEngine()
      .then(() => { if (alive) setOut((o) => ({ ...o, modelReady: true, error: '' })); })
      .catch(() => { if (alive) setOut((o) => ({ ...o, modelReady: false, error: engineError })); });
    return () => { alive = false; };
  }, [enabled]);

  // Reset output when switching video/source
  useEffect(() => {
    setOut(() => ({ ...IDLE, modelReady: !!engine, error: engineError }));
  }, [resetKey]);

  // Real-time inference loop
  useEffect(() => {
    if (!enabled || !active) {
      if (!keepOnPause) {
        setOut(() => ({ ...IDLE, modelReady: !!engine, error: engineError }));
        const c = canvasRef?.current;
        c?.getContext('2d')?.clearRect(0, 0, c.width, c.height);
      }
      return;
    }

    let raf = 0, poseTick = 0, lastPose = null, frames = 0, fpsAt = performance.now();
    let lastVideoTime = -1;
    let lastInferAt = 0;
    let inferring = false;
    const buffer = [];
    let lastSeen = performance.now();
    let smooth = null;

    let candidate = null;
    let held = 0;
    let committedForHold = false;
    let prevStepTime = performance.now();

    const step = (now) => {
      raf = requestAnimationFrame(step);
      const dt = Math.min(0.1, (now - prevStepTime) / 1000);
      prevStepTime = now;

      const eng = engine;
      const video = videoRef?.current;
      if (!eng) {
        setOut((o) => (o.status === 'waiting' && !o.modelReady ? o : { ...o, status: 'waiting', modelReady: false }));
        return;
      }
      if (!video || video.readyState < 2) return;

      if (video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime;
        const ts = nextTs();

        // hands change fast, the body slowly: track hands on every frame and the body on every 3rd (reused in between)
        const hRes = eng.hand.detectForVideo(video, ts);
        if (poseTick++ % 3 === 0) lastPose = eng.pose.detectForVideo(video, ts);
        const pRes = lastPose;
        drawLandmarks(canvasRef?.current, video, hRes, pRes);
        frames++;
        if (now - fpsAt >= 1000) { liveStats.fps = Math.round((frames * 1000) / (now - fpsAt)); frames = 0; fpsAt = now; }

        const feat = extractPoseAndHands(hRes, pRes);
        if (feat) {
          lastSeen = now;
          buffer.push({ t: now, f: feat });
          while (buffer.length > 2 && now - buffer[0].t > WIN_SEC * 1000 + 600) buffer.shift();
        } else if (now - lastSeen > 600) {
          buffer.length = 0; // nobody in view: drop stale frames
        }
      }

      const win = timeWindow(buffer);
      if (!win) {
        setOut((o) => (o.status === 'reading' ? o : { ...o, conf: 0, held: 0, status: 'reading', label: null, alts: [], modelReady: true }));
        return;
      }

      if (!inferring && now - lastInferAt >= 120) {
        inferring = true;
        lastInferAt = now;
        const inputTensor = buildInputTensor(win);
        eng.session.run({ sequence: inputTensor }).then((results) => {
          inferring = false;
          const raw = softmax(results.logits.data);
          // smooth over the last few inferences so one noisy frame can't flip the answer
          smooth = smooth && smooth.length === raw.length ? smooth.map((v, i) => 0.55 * v + 0.45 * raw[i]) : Float32Array.from(raw);
          const ranked = Array.from(smooth, (p, i) => ({ label: eng.classes[i], p }))
            .sort((a, b) => b.p - a.p);

          const idleP = ranked.find((r) => r.label === IDLE_LABEL)?.p ?? 0;
          const signs = ranked.filter((r) => r.label !== IDLE_LABEL);
          const top = signs[0];
          const alts = signs.slice(1, 4);
          if (idleP > top.p) {
            // model thinks nobody is signing
            held = 0; candidate = null; committedForHold = false;
            setOut({ conf: 0, held: 0, status: 'waiting', label: null, alts: [], modelReady: true, error: '' });
            return;
          }
          const { threshold: thr, holdSec: hold, onCommit } = cfg.current;

          let status = 'reading';
          if (top.p >= thr) {
            if (candidate !== top.label) {
              candidate = top.label;
              held = 0;
              committedForHold = false;
            }
            held += dt + 0.12;
            // uploaded clips can end before the hold time passes: accept the final confident sign
            const nearEnd = Number.isFinite(video.duration) && video.duration - video.currentTime < 0.5;
            if (held >= hold || nearEnd) {
              status = 'locked';
              if (!committedForHold) {
                committedForHold = true;
                onCommit?.(top.label, top.p);
              }
            } else {
              status = 'holding';
            }
          } else {
            held = Math.max(0, held - dt * 2);
            if (held === 0) {
              candidate = null;
              committedForHold = false;
            }
            status = top.p > 0.25 ? 'unsure' : 'reading';
          }

          setOut({
            conf: top.p,
            held,
            status,
            label: top.label,
            alts,
            modelReady: true,
            error: '',
          });
        }).catch((err) => {
          inferring = false;
          setOut((o) => ({ ...o, error: err?.message || 'Inference error' }));
        });
      }
    };

    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [enabled, active, keepOnPause, videoRef, canvasRef]);

  return out;
}

/** Duration of a video, also for files (e.g. recorded WebM) whose header does not state it. */
export async function knownDuration(video) {
  if (Number.isFinite(video.duration) && video.duration > 0) return video.duration;
  await new Promise((resolve) => {
    const done = () => { video.removeEventListener('durationchange', onChange); resolve(); };
    const onChange = () => { if (Number.isFinite(video.duration)) { video.currentTime = 0; done(); } };
    video.addEventListener('durationchange', onChange);
    video.currentTime = 1e7;
    setTimeout(done, 3000);
  });
  return Number.isFinite(video.duration) ? video.duration : 0;
}

export const seekTo = (video, t) => new Promise((resolve) => {
  if (Math.abs(video.currentTime - t) < 1e-3) return resolve();
  const done = () => { video.removeEventListener('seeked', done); resolve(); };
  video.addEventListener('seeked', done);
  video.currentTime = t;
});

// Find the video's real frame rate by letting it play briefly and counting presented frames.
export async function estimateFps(video) {
  if (!video.requestVideoFrameCallback) return 30;
  return new Promise((resolve) => {
    const times = [];
    let stop = false;
    const cb = (_now, meta) => {
      if (stop) return;
      times.push(meta.mediaTime);
      if (times.length >= 12) return finish();
      video.requestVideoFrameCallback(cb);
    };
    const finish = () => {
      if (stop) return;
      stop = true;
      video.pause();
      const diffs = [];
      for (let i = 1; i < times.length; i++) if (times[i] > times[i - 1]) diffs.push(times[i] - times[i - 1]);
      diffs.sort((a, b) => a - b);
      const d = diffs[Math.floor(diffs.length / 2)];
      const fps = d ? 1 / d : 30;
      resolve(Math.min(60, Math.max(10, Math.round(fps))));
    };
    video.currentTime = 0;
    video.playbackRate = 0.5;
    video.play().then(() => { video.requestVideoFrameCallback(cb); setTimeout(finish, 2500); }).catch(() => resolve(30));
  });
}

/** Analyse a whole uploaded video, frame by frame, and return what was signed.
 *  Returns { segments: [{label, start, end, conf}], overall: [{label, p}] } or null if cancelled. */
export async function analyseVideo(video, { threshold = 0.5, onProgress, isCancelled = () => false } = {}) {
  const eng = await loadEngine();
  video.pause();
  if (!video.videoWidth || !video.videoHeight) {
    throw new Error('This browser cannot decode this video (unsupported format). Try an MP4 (H.264) or WebM file.');
  }
  const dur = await knownDuration(video);
  if (!dur) throw new Error('Could not read the length of this video.');
  // Read at the model's own rate (25 frames per second of video time), whatever the file's rate (24, 30, 60 fps...),
  // so the 60-frame window always spans the same 2.4 s it was trained on.
  const FPS = TARGET_FPS;
  video.playbackRate = 1;
  const STEP = 3;
  const total = Math.max(1, Math.floor(dur * FPS));
  const minBuf = Math.min(SEQ_LEN, Math.max(8, Math.round(total * 0.8)));
  const buffer = [];
  const preds = [];
  let smooth = null;

  for (let f = 0; f < total; f++) {
    if (isCancelled()) return null;
    const t = Math.min(dur - 0.001, (f + 0.5) / FPS);
    await seekTo(video, t);
    const ts = nextTs();
    let hRes = null, pRes = null;
    if (video.videoWidth > 0 && video.videoHeight > 0) {
      try {
        hRes = eng.hand.detectForVideo(video, ts);
        pRes = eng.pose.detectForVideo(video, ts);
      } catch { /* skip a frame MediaPipe cannot read */ }
    }
    drawLandmarks(document.querySelector('.viewer__frame canvas'), video, hRes, pRes);
    const feat = extractPoseAndHands(hRes, pRes);
    if (feat) {
      buffer.push(feat);
      if (buffer.length > SEQ_LEN) buffer.shift();
    }
    // only judge well-filled windows (for short clips that means almost the whole clip)
    if (buffer.length >= minBuf && (f % STEP === 0 || f === total - 1)) {
      const r = await eng.session.run({ sequence: buildInputTensor(buffer) });
      const raw = softmax(r.logits.data);
      smooth = smooth ? smooth.map((v, i) => 0.5 * v + 0.5 * raw[i]) : Float32Array.from(raw);
      preds.push({ t, p: Float32Array.from(smooth) });
    }
    if (f % 3 === 0) onProgress?.(Math.round(((f + 1) / total) * 100));
  }
  onProgress?.(100);
  video.currentTime = 0;

  const idleIdx = eng.classes.indexOf(IDLE_LABEL);
  const labelOf = (p) => {
    let best = -1;
    for (let i = 0; i < p.length; i++) if (i !== idleIdx && (best < 0 || p[i] > p[best])) best = i;
    return p[idleIdx] > p[best] ? null : best;
  };

  // group consecutive windows that agree into segments
  const segments = [];
  let cur = null;
  for (const { t, p } of preds) {
    const k = labelOf(p);
    if (k !== null && cur && cur.k === k) { cur.end = t; cur.sum += p[k]; cur.n++; }
    else {
      if (cur) segments.push(cur);
      cur = k === null ? null : { k, start: t, end: t, sum: p[k], n: 1 };
    }
  }
  if (cur) segments.push(cur);
  const found = segments
    .filter((s) => s.n >= Math.min(3, preds.length) && s.sum / s.n >= threshold)
    .map((s) => ({ label: eng.classes[s.k], start: s.start, end: s.end, conf: s.sum / s.n }));

  // overall best guesses: mean probability over every non-idle window
  const mean = new Float32Array(eng.classes.length);
  let used = 0;
  for (const { p } of preds) if (labelOf(p) !== null) { used++; for (let i = 0; i < p.length; i++) mean[i] += p[i]; }
  const overall = !used ? [] : Array.from(mean, (v, i) => ({ label: eng.classes[i], p: used ? v / used : 0 }))
    .filter((r) => r.label !== IDLE_LABEL)
    .sort((a, b) => b.p - a.p)
    .slice(0, 4);

  // A clip is usually one sentence. If no stretch is confident but one sentence clearly leads on average
  // (well ahead of the runner-up), report it instead of nothing; it is marked as a best match.
  if (!found.length && overall.length) {
    const [a, b2] = overall;
    if (a.p >= 0.2 && a.p >= 2.5 * (b2?.p || 0)) found.push({ label: a.label, start: 0, end: dur, conf: a.p, weak: true });
  }

  return { segments: found, overall, duration: dur, windows: preds.length };
}
