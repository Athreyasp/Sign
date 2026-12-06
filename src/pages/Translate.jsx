import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { canDecode, toWebm } from '../lib/transcode.js';
import Icon from '../components/Icon.jsx';
import useIslRecogniser, { analyseVideo, liveStats } from '../hooks/useIslRecogniser.js';
import { analyseAlphabet, LETTERS, useAlphabetRecogniser } from '../hooks/useAlphabet.js';
import { MODE_LABEL, spokenLine } from '../data/signs.js';

const fmtTime = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;

export default function Translate({ app }) {
  const { source, mode, settings: baseSettings, history, setHistory, sentence, setSentence, target, setTarget, speech, alphabet } = app;
  const [camLive, setCamLive] = useState(false);
  const [filePlaying, setFilePlaying] = useState(false);
  const [fileKey, setFileKey] = useState(0);
  const [timeline, setTimeline] = useState([]);
  const [autoSpeak, setAutoSpeak] = useState(true);
  const fileRef = useRef(null);
  const camRef = useRef(null);
  const canvasRef = useRef(null);
  const [analysis, setAnalysis] = useState(null); // upload analysis: { running, pct, segments, overall }
  const runId = useRef(0);
  const isAlpha = mode === 'alphabet';
  // a single hand shape is easier to judge than a sentence, so letters accept sooner
  const settings = useMemo(() => (isAlpha
    ? { ...baseSettings, threshold: Math.min(baseSettings.threshold, 0.4), holdSec: Math.min(baseSettings.holdSec, 0.6) }
    : baseSettings), [isAlpha, baseSettings]);

  // Analyse the whole uploaded video as soon as it is ready
  const analyse = useCallback(async (video) => {
    const id = ++runId.current;
    setAnalysis({ running: true, pct: 0, segments: [], overall: [] });
    try {
      const opts = {
        threshold: settings.threshold,
        onProgress: (pct) => runId.current === id && setAnalysis((a) => (a ? { ...a, pct } : a)),
        isCancelled: () => runId.current !== id,
      };
      const res = isAlpha ? await analyseAlphabet(video, alphabet.model, opts) : await analyseVideo(video, opts);
      if (!res || runId.current !== id) return;
      setAnalysis({ running: false, pct: 100, ...res });
      const at = Date.now();
      res.segments.forEach((sg, i) => {
        setHistory((h) => [...h.slice(-20), { id: at + i + Math.random(), label: sg.label, conf: sg.conf, at: at + i }]);
        setSentence((sn) => [...sn, sg.label]);
      });
      setTimeline(res.segments.map((sg, i) => ({ id: at + i, label: sg.label, at: sg.start })));
      const best = res.segments.length ? res.segments.map((x) => x.label) : (res.overall[0] ? [res.overall[0].label] : []);
      if (autoSpeak && best.length) speech.speak(best.length === 1 ? spokenLine(best[0]) : isAlpha ? `${best.join(', ')}.` : best.join('. '));
    } catch (err) {
      if (runId.current === id) setAnalysis({ running: false, pct: 0, segments: [], overall: [], error: err?.message || 'Could not analyse this video.' });
    }
  }, [isAlpha, alphabet.model, settings.threshold, autoSpeak, speech, setHistory, setSentence]);

  // switching Alphabets/Phrases with a video loaded: read it again in the new mode
  const analyseRef = useRef(analyse);
  analyseRef.current = analyse;
  useEffect(() => {
    runId.current++; setAnalysis(null); setTimeline([]);
    const v = fileRef.current;
    if (source === 'upload' && v && v.videoWidth) analyseRef.current(v);
  }, [mode]); // eslint-disable-line react-hooks/exhaustive-deps

  const onCommit = useCallback((label, conf) => {
    setHistory((h) => [...h.slice(-20), { id: Date.now() + Math.random(), label, conf, at: Date.now() }]);
    setSentence((s) => [...s, label]);
    if (autoSpeak) speech.speak(spokenLine(label));
  }, [autoSpeak, speech, setHistory, setSentence]);

  const live = camLive;
  const phraseRec = useIslRecogniser({
    enabled: !isAlpha,
    active: !isAlpha && live && source === 'camera',
    resetKey: `${source}-${fileKey}`,
    videoRef: camRef,
    canvasRef,
    threshold: settings.threshold,
    holdSec: settings.holdSec,
    onCommit,
  });
  const alphaRec = useAlphabetRecogniser({
    enabled: isAlpha,
    active: isAlpha && live && source === 'camera',
    videoRef: camRef,
    canvasRef,
    model: alphabet.model,
    threshold: settings.threshold,
    holdSec: settings.holdSec,
    onCommit,
  });
  const analysisRec = (() => {
    const base = { status: 'idle', label: null, conf: 0, held: 0, alts: [], modelReady: true, error: analysis?.error || '' };
    if (!analysis) return base;
    if (analysis.running) return { ...base, status: 'reading', note: `Analysing video… ${analysis.pct}%` };
    const top = analysis.segments.at(-1);
    const ov = analysis.overall;
    if (top) {
      const alts = ov.filter((o) => o.label !== top.label).slice(0, 3);
      return { ...base, status: 'locked', label: top.label, conf: top.conf, held: settings.holdSec, alts, note: top.weak ? 'Best match for this video (not fully sure)' : `Found ${analysis.segments.length} sign${analysis.segments.length === 1 ? '' : 's'} in the video` };
    }
    if (ov[0]) return { ...base, status: 'unsure', label: ov[0].label, conf: ov[0].p, alts: ov.slice(1, 4), note: `No confident sign. Best guess: “${ov[0].label}”` };
    return { ...base, note: 'No signing found in this video.' };
  })();
  const camRec = isAlpha
    ? (alphaRec.needTeach && live ? { ...alphaRec, note: 'Turn on the ASL starter letters or teach two letters below, then sign.' } : alphaRec)
    : phraseRec;
  const rec = source === 'upload' ? analysisRec : camRec;
  const current = history.at(-1)?.label ?? null;

  const avg = history.filter((h) => h.conf != null);
  const avgConf = avg.length ? Math.round((avg.reduce((a, h) => a + h.conf, 0) / avg.length) * 100) : null;
  const state = analysis?.running ? `Analysing ${analysis.pct}%` : source === 'upload' ? (analysis ? 'Video read' : 'Add a video') : camLive ? 'Live' : 'Camera off';
  const stats = [
    { k: 'Status', v: state, sub: isAlpha ? 'Alphabets' : 'Phrases', tone: camLive || analysis?.running ? 'on' : '' },
    { k: 'Signs read', v: history.length, sub: 'this session' },
    { k: 'Average confidence', v: avgConf === null ? '—' : `${avgConf}%`, sub: `needs ${Math.round(settings.threshold * 100)}% to accept` },
    isAlpha
      ? { k: 'Letters ready', v: `${alphabet.ready}/26`, sub: alphabet.taught ? `${alphabet.taught} recorded by you` : alphabet.useSeed ? 'ASL starter shapes' : 'none yet', bar: alphabet.ready / 26 }
      : { k: 'Phrases covered', v: '100', sub: 'ISL-CSLRT sentences', bar: 1 },
  ];

  return (
    <div className={`dash${isAlpha ? ' dash--teach' : ''}`}>
      <div className="stats" role="list" aria-label="Session summary">
        {stats.map((t) => (
          <div key={t.k} role="listitem" className={`stat${t.tone ? ` stat--${t.tone}` : ''}`}>
            <span className="stat__k">{t.k}</span>
            <b className="stat__v">{t.tone === 'on' && <i aria-hidden="true" />}{t.v}</b>
            <span className="stat__sub">{t.sub}</span>
            {t.bar !== undefined && <span className="stat__bar" aria-hidden="true"><i style={{ width: `${Math.round(t.bar * 100)}%` }} /></span>}
          </div>
        ))}
      </div>
    <div className="stage">
      <Viewer
        source={source} camLive={camLive} setCamLive={setCamLive}
        camRef={camRef} canvasRef={canvasRef}
        fileRef={fileRef} setFilePlaying={setFilePlaying} onNewFile={() => { setFileKey((k) => k + 1); runId.current++; setAnalysis(null); }}
        onVideoReady={analyse} analysing={!!analysis?.running} progress={analysis?.running ? analysis.pct : null}
        timeline={timeline} setTimeline={setTimeline}
        locked={rec.status === 'locked'}
      />
      <ResultCard mode={mode} rec={rec} history={history} settings={settings} target={target} setTarget={setTarget} />
      <SentenceCard sentence={sentence} setSentence={setSentence} speech={speech} history={history} />
      <VoiceCard speech={speech} current={current} autoSpeak={autoSpeak} setAutoSpeak={setAutoSpeak} />
    </div>
      {isAlpha && <TeachCard alphabet={alphabet} rec={alphaRec} camLive={camLive && source === 'camera'} />}
    </div>
  );
}

/* ---------------- Teach letters ---------------- */
function TeachCard({ alphabet, rec, camLive }) {
  const [letter, setLetter] = useState('A');
  const rcd = rec.recording;
  const record = () => rec.startRecording(letter, (l, list) => alphabet.add(l, list));
  const n = alphabet.counts[letter] || 0;
  return (
    <article className="card card--teach">
      <header className="card__head">
        <span className="eyebrow">Teach letters <span className="count">· {alphabet.taught} recorded by you</span></span>
        <div className="actions">
          <button type="button" className="btn btn--primary" disabled={!camLive || !!rcd} onClick={record}>
            <Icon name="camera" />{rcd ? (rcd.getReady ? 'Get ready…' : `Recording ${rcd.got}/${rcd.total}`) : `Record “${letter}”`}
          </button>
          <button type="button" className="btn btn--ghost" disabled={!n} onClick={() => alphabet.clear(letter)}>Reset “{letter}”</button>
          <button type="button" className="btn btn--danger" disabled={!alphabet.taught} onClick={() => { if (confirm('Delete every recorded letter?')) alphabet.clearAll(); }}><Icon name="trash" />Reset all</button>
        </div>
      </header>
      <label className="toggle toggle--sm teach__seed">
        <input type="checkbox" checked={alphabet.useSeed} onChange={(e) => alphabet.setUseSeed(e.target.checked)} />
        <span className="toggle__ui" aria-hidden="true" />
        <span>ASL starter letters <small>(a chart photo per letter; letters you record replace them)</small></span>
      </label>
      <p className="teach__hint">
        {camLive
          ? 'Pick a letter, press Record, and hold that sign steady in view for about two seconds. Record each letter once or twice, moving the hand slightly. Your recordings stay on this device.'
          : 'Start the camera (Live) to record letters. Recordings stay on this device.'}
      </p>
      <div className="letters" role="group" aria-label="Letters">
        {LETTERS.map((l) => (
          <button key={l} type="button" aria-pressed={l === letter} className={alphabet.counts[l] ? 'is-taught' : alphabet.useSeed ? 'is-seed' : undefined} onClick={() => setLetter(l)}>
            {l}{alphabet.counts[l] ? <i aria-label="recorded" /> : alphabet.useSeed ? <i className="seed" aria-label="starter shape" /> : null}
          </button>
        ))}
      </div>
    </article>
  );
}

/* ---------------- Viewer (left half) ---------------- */
function Viewer({ source, camLive, setCamLive, camRef, canvasRef, fileRef, setFilePlaying, onNewFile, onVideoReady, analysing, progress, timeline, setTimeline, locked }) {
  const streamRef = useRef(null);
  const [error, setError] = useState('');
  const [mirror, setMirror] = useState(true);
  const [points, setPoints] = useState(true);
  const [fileUrl, setFileUrl] = useState('');
  const [over, setOver] = useState(false);
  const [fps, setFps] = useState(0);
  const [procFps, setProcFps] = useState(0);
  useEffect(() => { const id = setInterval(() => setProcFps(liveStats.fps), 1000); return () => clearInterval(id); }, []);
  const [converting, setConverting] = useState('');

  const stop = useCallback(() => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (camRef.current) camRef.current.srcObject = null;
    setCamLive(false);
  }, [setCamLive]);

  const start = async () => {
    setError('');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } }, audio: false });
      streamRef.current = stream;
      camRef.current.srcObject = stream;
      await camRef.current.play();
      setCamLive(true);
    } catch (err) {
      setError(err?.name === 'NotAllowedError'
        ? 'Camera access was blocked. Allow it in your browser’s address bar, then try again.'
        : 'No camera found. You can upload a video instead.');
    }
  };

  // stop camera when leaving camera mode or the page
  useEffect(() => { if (source !== 'camera' && streamRef.current) stop(); }, [source, stop]);
  useEffect(() => () => streamRef.current?.getTracks().forEach((t) => t.stop()), []);
  useEffect(() => () => fileUrl && URL.revokeObjectURL(fileUrl), [fileUrl]);

  // fps meter: real camera frames delivered per second (not the screen refresh rate)
  useEffect(() => {
    const v = camRef.current;
    let id = 0, last = performance.now(), n = 0, stopped = false;
    const tick = (now) => {
      if (stopped) return;
      n++;
      if (now - last >= 1000) { setFps(Math.round((n * 1000) / (now - last))); n = 0; last = now; }
      id = v.requestVideoFrameCallback(tick);
    };
    if (camLive && v?.requestVideoFrameCallback) id = v.requestVideoFrameCallback(tick);
    return () => {
      stopped = true; setFps(0);
      if (id && v?.cancelVideoFrameCallback) v.cancelVideoFrameCallback(id);
      const c = canvasRef.current; c?.getContext('2d').clearRect(0, 0, c.width, c.height);
    };
  }, [camLive]);

  const loadFile = (file) => {
    if (!file) return;
    const isVideo = file.type.startsWith('video/') || /\.(mp4|mov|webm|m4v|avi|mkv)$/i.test(file.name);
    if (!isVideo) return;
    setTimeline([]);
    setFilePlaying(false);
    onNewFile?.();
    setError('');
    (async () => {
      let use = file;
      if (!(await canDecode(file))) {
        try { setConverting('Checking video…'); use = await toWebm(file, setConverting); }
        catch (e) { setConverting(''); setError(e?.message || 'This video could not be read. Try an MP4 (H.264) or WebM file.'); return; }
        setConverting('');
      }
      setFileUrl(URL.createObjectURL(use));
    })();
  };

  const isCam = source === 'camera';
  const live = isCam ? camLive : !!fileUrl;
  const frameClass = ['viewer__frame', isCam && mirror && 'is-mirrored', live && 'is-live', locked && 'is-locked'].filter(Boolean).join(' ');

  return (
    <section className="viewer" aria-label={isCam ? 'Camera' : 'Uploaded video'}>
      <div className={frameClass}>
        <video ref={camRef} className="cam" playsInline muted hidden={!isCam} />
        {!isCam && fileUrl && (
          <video
            ref={fileRef} className="file" src={fileUrl} playsInline controls={!analysing} muted
            onLoadedData={(e) => onVideoReady?.(e.currentTarget)} onPlay={() => setFilePlaying(true)} onPause={() => setFilePlaying(false)} onEnded={() => setFilePlaying(false)}
          />
        )}
        <canvas ref={canvasRef} aria-hidden="true" style={{ opacity: points ? 1 : 0 }} />
        <div className="scan" aria-hidden="true" />
        <span className="corner corner--tl" /><span className="corner corner--tr" />
        <span className="corner corner--bl" /><span className="corner corner--br" />

        {isCam && !camLive && (
          <div className="idle">
            <div className="idle__orb" aria-hidden="true"><i /><i /><i /></div>
            <h1 className="idle__title">Sign in front of the camera. <span>We’ll read it aloud.</span></h1>
            <p className="idle__sub">Keep both hands and your shoulders in frame, with light in front of you.</p>
            <button type="button" className="btn btn--light btn--lg" onClick={start}><Icon name="camera" />Start camera</button>
            <p className="idle__err" role="alert">{error}</p>
          </div>
        )}

        {!isCam && !fileUrl && (
          <label
            className={`idle idle--drop${over ? ' is-over' : ''}`}
            onDragOver={(e) => { e.preventDefault(); setOver(true); }}
            onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); loadFile(e.dataTransfer.files[0]); }}
          >
            <div className="drop__icon" aria-hidden="true"><Icon name="upload" /></div>
            <span className="idle__title idle__title--sm">Drop a signing video here</span>
            <span className="idle__sub" role="status">{converting || 'MP4, MOV or WebM. It never leaves your device.'}</span>
            {error && <span className="idle__err" role="alert">{error}</span>}
            <span className="btn btn--ghost" aria-disabled={!!converting}>{converting ? 'Please wait…' : 'Choose a file'}</span>
            <input type="file" accept="video/*,.mp4,.mov,.webm,.avi,.mkv" className="sr-only" onChange={(e) => { loadFile(e.target.files[0]); e.target.value = ''; }} />
          </label>
        )}

        {isCam && camLive && (
          <>
            <div className="hud hud--tl">
              <span className="chip chip--live"><i />Live</span>
              <span className="chip" title="Camera frames per second"><b>{fps}</b> fps</span>
              {procFps > 0 && <span className="chip" title="Frames the hand and body models are reading each second"><b>{procFps}</b> read/s</span>}
            </div>
            <div className="hud hud--tr">
              <button type="button" className="tool" aria-pressed={points} aria-label="Show tracking points" onClick={() => setPoints((p) => !p)}><Icon name="points" /></button>
              <button type="button" className="tool" aria-pressed={mirror} aria-label="Mirror preview" onClick={() => setMirror((m) => !m)}><Icon name="mirror" /></button>
              <button type="button" className="tool tool--stop" aria-label="Stop camera" onClick={stop}><Icon name="stop" /></button>
            </div>
          </>
        )}
      </div>

      {!isCam && fileUrl && (
        <div className="timeline">
          <span className="timeline__label">Found in video</span>
          <div className="timeline__chips">
            {timeline.length === 0 && <span className="timeline__empty">{progress !== null && progress !== undefined ? `Analysing video… ${progress}%` : 'No signs found yet.'}</span>}
            {timeline.map((t) => (
              <button key={t.id} type="button" onClick={() => { fileRef.current.currentTime = Math.max(0, t.at - 1); fileRef.current.play(); }}>
                <b>{fmtTime(t.at)}</b>{t.label}
              </button>
            ))}
          </div>
          <button type="button" className="btn btn--ghost btn--sm" onClick={() => { setFileUrl(''); setFilePlaying(false); onNewFile?.(); }}>New video</button>
        </div>
      )}
    </section>
  );
}

/* ---------------- Detected sign ---------------- */
const C = 2 * Math.PI * 50;
const TICKS = 34;

function ResultCard({ mode, rec, history, settings, target, setTarget }) {
  const recent = history.slice(-3);
  const roles = ['prev2', 'prev', 'now'].slice(3 - recent.length);
  const frac = Math.min(1, rec.held / settings.holdSec);
  const on = Math.round((rec.status === 'locked' ? 1 : frac) * TICKS);
  const current = history.at(-1)?.label;
  const match = target && current === target && rec.status === 'locked';

  const label = rec.error
    ? rec.error
    : rec.note
    ? rec.note
    : rec.notTrained
    ? `${MODE_LABEL[mode]} recognition isn’t trained yet. Switch to Phrases.`
    : (!rec.modelReady && rec.status !== 'idle'
      ? 'Loading AI model…'
      : {
          idle: 'Waiting for a sign', waiting: 'Ready for the next sign', reading: 'Reading…',
          unsure: `Best guess: “${rec.label ?? '…'}” — hold steady`, holding: `Holding “${rec.label}”…`,
          locked: match ? `Match! That was “${rec.label}”.` : `Locked: ${rec.label}`,
        }[rec.status]);

  const alts = rec.alts.length ? rec.alts : [{ label: '—', p: 0 }, { label: '—', p: 0 }, { label: '—', p: 0 }];

  return (
    <article className={`card card--result${match ? ' is-match' : ''}`}>
      <header className="card__head">
        <span className="eyebrow">Detected sign</span>
        <div className="card__head-end">
          {target && (
            <span className="target">
              <Icon name="target" />Practising <b>{target}</b>
              <button type="button" aria-label="Stop practising" onClick={() => setTarget(null)}><Icon name="close" /></button>
            </span>
          )}
          <span className="tag">{MODE_LABEL[mode]}</span>
        </div>
      </header>

      <div className="result">
        <div className="wheel" aria-live="polite" aria-atomic="true">
          {recent.length === 0 && <span className="wheel__item wheel__item--now wheel__item--pending">{rec.label && rec.conf > 0.05 ? rec.label : 'Waiting…'}</span>}
          {recent.map((h, i) => (
            <span key={h.id} className={`wheel__item wheel__item--${roles[i]}`} aria-hidden={roles[i] !== 'now'}>{h.label}</span>
          ))}
        </div>
        <div className={`gauge${rec.conf >= settings.threshold ? ' is-pass' : ''}${rec.conf < 0.01 ? ' is-zero' : ''}`}>
          <svg viewBox="0 0 120 120" aria-hidden="true">
            <defs>
              <linearGradient id="gaugeGrad" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0" stopColor="#C04FE0" /><stop offset=".52" stopColor="#8B5CF6" /><stop offset="1" stopColor="#6366F1" />
              </linearGradient>
            </defs>
            <circle className="gauge__track" cx="60" cy="60" r="50" />
            <circle className="gauge__val" cx="60" cy="60" r="50" style={{ strokeDashoffset: C * (1 - rec.conf) }} />
            <circle className="gauge__thr" cx="60" cy="60" r="50" style={{ strokeDashoffset: -C * settings.threshold }} />
          </svg>
          <div className="gauge__num" aria-label={`Confidence ${Math.round(rec.conf * 100)} percent`}>
            <b>{Math.round(rec.conf * 100)}</b><small>%</small>
          </div>
          <span className="gauge__label">confidence</span>
        </div>
      </div>

      <div className="steady">
        <div className="steady__row">
          <span className={`steady__label${rec.status === 'locked' ? ' is-done' : ''}`}>{label}</span>
          <span className="steady__time">{rec.held.toFixed(1)} s</span>
        </div>
        <div className={`ticks${rec.status === 'locked' ? ' is-done' : ''}`} aria-hidden="true">
          {Array.from({ length: TICKS }, (_, i) => <i key={i} className={i < on ? 'on' : undefined} />)}
        </div>
      </div>

      <ul className="alts" aria-label="Other possible signs">
        {alts.map((a, i) => (
          <li key={i}>
            <span className="alt__top"><span className="alt__name">{a.label}</span><span className="alt__pct">{Math.round(a.p * 100)}%</span></span>
            <span className="alt__bar"><i style={{ width: `${Math.round(a.p * 100)}%` }} /></span>
          </li>
        ))}
      </ul>
    </article>
  );
}

/* ---------------- Voice ---------------- */
const WAVE = Array.from({ length: 42 }, (_, i) => ({ h: 6 + Math.round(Math.abs(Math.sin(i * 1.7)) * 16), d: (i % 7) * 70 }));

function VoiceCard({ speech, current, autoSpeak, setAutoSpeak }) {
  return (
    <article className="card card--voice">
      <header className="card__head">
        <span className="eyebrow">Voice</span>
        <label className="toggle toggle--sm">
          <input type="checkbox" checked={autoSpeak} onChange={(e) => setAutoSpeak(e.target.checked)} />
          <span className="toggle__ui" aria-hidden="true" />
          <span>Auto-speak</span>
        </label>
      </header>
      <div className="voice">
        <button
          type="button" className={`speak${speech.speaking ? ' is-speaking' : ''}`} aria-label="Speak the detected sign"
          onClick={() => speech.speak(current ? spokenLine(current) : 'No sign has been detected yet.')}
        >
          <span className="speak__ring" aria-hidden="true" />
          <Icon name="speaker" />
        </button>
        <div className="voice__body">
          <p className="quote">
            {current ? <><b>“{current}”</b> is being shown.</> : <span className="quote__muted">The spoken line will appear here.</span>}
          </p>
          <div className={`wave${speech.speaking ? ' is-on' : ''}`} aria-hidden="true">
            {WAVE.map((w, i) => <i key={i} style={{ '--h': `${w.h}px`, animationDelay: `${w.d}ms` }} />)}
          </div>
        </div>
      </div>
      <div className="voice__opts">
        <label className="select">
          <span className="sr-only">Voice</span>
          <select value={speech.voiceURI} onChange={(e) => speech.setVoiceURI(e.target.value)}>
            {speech.voices.length === 0 && <option value="">Default voice</option>}
            {speech.voices.map((v) => <option key={v.voiceURI} value={v.voiceURI}>{v.name} · {v.lang}</option>)}
          </select>
        </label>
        <label className="rate">
          <span>Speed</span>
          <input type="range" min="0.6" max="1.4" step="0.1" value={speech.rate} onChange={(e) => speech.setRate(+e.target.value)} />
        </label>
      </div>
    </article>
  );
}

/* ---------------- Sentence ---------------- */
// letters join into a word; words and phrases are separated by spaces
const toText = (parts) => parts.reduce((acc, w, i) => acc + (i === 0 ? '' : w.length === 1 && parts[i - 1].length === 1 ? '' : ' ') + w, '');

const clock = (t) => new Date(t).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });

function SentenceCard({ sentence, setSentence, speech, history }) {
  const box = useRef(null);
  useEffect(() => { if (box.current) box.current.scrollTop = box.current.scrollHeight; }, [sentence]);
  const n = sentence.length;
  const recent = history.slice(-5).reverse();
  return (
    <article className="card card--sentence">
      <header className="card__head">
        <span className="eyebrow">Sentence <span className="count">· {n} {n === 1 ? 'sign' : 'signs'}</span></span>
        <div className="actions">
          <button type="button" className="btn btn--primary" disabled={!n} onClick={() => speech.speak(toText(sentence))}><Icon name="speakerSm" />Speak</button>
          <button type="button" className="btn btn--ghost" disabled={!n} onClick={() => setSentence((s) => s.slice(0, -1))}><Icon name="undo" />Undo</button>
          <button type="button" className="btn btn--danger" disabled={!n} onClick={() => setSentence([])}><Icon name="trash" />Clear</button>
        </div>
      </header>
      <div className="sentence__body">
        <p className="caption" ref={box} aria-live="polite">
          {n === 0 && <span className="caption__empty">Recognised signs build a sentence here.</span>}
          {sentence.map((w, i) => <span key={i} className={i === n - 1 ? 'caption__last' : undefined}>{w} </span>)}
          <i className="caret" aria-hidden="true" />
        </p>
        <div className="recent">
          <span className="recent__title">Recent signs</span>
          {recent.length === 0 && <span className="recent__empty">None yet</span>}
          <ol>
            {recent.map((h) => (
              <li key={h.id}>
                <span className="recent__label">{h.label}</span>
                {h.conf != null && <span className="recent__conf">{Math.round(h.conf * 100)}%</span>}
                {h.at && <time>{clock(h.at)}</time>}
              </li>
            ))}
          </ol>
        </div>
      </div>
    </article>
  );
}
