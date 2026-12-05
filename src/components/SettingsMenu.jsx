import { useEffect, useId, useRef, useState } from 'react';
import Icon from './Icon.jsx';

export default function SettingsMenu({ settings, setSettings }) {
  const [open, setOpen] = useState(false);
  const btn = useRef(null);
  const pop = useRef(null);
  const id = useId();

  useEffect(() => {
    if (!open) return;
    const onDown = (e) => {
      if (!pop.current?.contains(e.target) && !btn.current?.contains(e.target)) setOpen(false);
    };
    const onKey = (e) => { if (e.key === 'Escape') { setOpen(false); btn.current?.focus(); } };
    document.addEventListener('pointerdown', onDown);
    document.addEventListener('keydown', onKey);
    return () => { document.removeEventListener('pointerdown', onDown); document.removeEventListener('keydown', onKey); };
  }, [open]);

  const set = (k) => (e) => setSettings((s) => ({ ...s, [k]: e.target.type === 'checkbox' ? e.target.checked : +e.target.value }));

  return (
    <>
      <button ref={btn} type="button" className="icon-btn" aria-label="Recognition settings" aria-expanded={open} aria-controls={id} onClick={() => setOpen((o) => !o)}>
        <Icon name="sliders" />
      </button>
      {open && (
        <div className="popover" id={id} ref={pop}>
          <p className="popover__title">Recognition</p>
          <label className="field">
            <span className="field__row"><span>Minimum confidence</span><output>{Math.round(settings.threshold * 100)}%</output></span>
            <input type="range" min="0.5" max="0.95" step="0.05" value={settings.threshold} onChange={set('threshold')} />
          </label>
          <label className="field">
            <span className="field__row"><span>Hold steady for</span><output>{settings.holdSec.toFixed(1)} s</output></span>
            <input type="range" min="0.4" max="2" step="0.2" value={settings.holdSec} onChange={set('holdSec')} />
          </label>
        </div>
      )}
    </>
  );
}
