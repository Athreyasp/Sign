/* Ambient background, loader and brand — the frame around every page. */

// faint network lines, as in the reference
const MESH = 'M-50 180 L260 90 L470 260 L760 120 L1040 300 L1500 160 M260 90 L330 -40 M470 260 L420 520 L700 640 L1040 300 M700 640 L640 960 M1040 300 L1180 610 L1500 560 M420 520 L80 700 L-40 640 M1180 610 L1260 960';

export function Ambient() {
  return (
    <div className="ambient" aria-hidden="true">
      <span className="glow glow--b" />
      <span className="glow glow--c" />
      <span className="glow glow--a" />
      <svg className="mesh" viewBox="0 0 1440 900" preserveAspectRatio="xMidYMid slice"><path d={MESH} /></svg>
    </div>
  );
}

const WORDS = ['Sign it.', 'See it.', 'Hear it.'];

export function Loader({ done }) {
  return (
    <div className={`loader${done ? ' is-done' : ''}`} role="status" aria-label="Loading SignSphere" aria-hidden={done}>
      <div className="loader__line" aria-hidden="true">
        {WORDS.map((w, i) => <span key={w} style={{ animationDelay: `${0.25 + i * 0.45}s` }}>{w}</span>)}
      </div>
      <div className="loader__brand" aria-hidden="true">
        <span className="logo" /><b>SignSphere</b>
      </div>
      <div className="loader__bar" aria-hidden="true"><i /></div>
    </div>
  );
}

export function Brand() {
  return (
    <a className="brand" href="#/" aria-label="SignSphere home">
      <span className="logo" aria-hidden="true" />
      <span className="brand__name">Sign<em>Sphere</em></span>
    </a>
  );
}
