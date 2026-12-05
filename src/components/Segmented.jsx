import { useLayoutEffect, useRef } from 'react';
import Icon from './Icon.jsx';

/* Pill switch with a gliding highlight.
   nav=true renders page links (aria-current) instead of a radio group. */
export default function Segmented({ label, options, value, onChange, variant, compact, nav }) {
  const ref = useRef(null);
  const glide = useRef(null);

  useLayoutEffect(() => {
    const root = ref.current;
    const place = () => {
      const on = root.querySelector('[data-on="true"]');
      if (!on || !glide.current) return;
      glide.current.style.width = `${on.offsetWidth}px`;
      glide.current.style.transform = `translateX(${on.offsetLeft}px)`;
    };
    place();
    const ro = new ResizeObserver(place);
    ro.observe(root);
    document.fonts?.ready.then(place);
    return () => ro.disconnect();
  }, [value, options]);

  const onKeyDown = (e) => {
    if (nav || !['ArrowLeft', 'ArrowRight'].includes(e.key)) return;
    const i = options.findIndex((o) => o.value === value);
    const next = options[(i + (e.key === 'ArrowRight' ? 1 : -1) + options.length) % options.length];
    onChange(next.value);
    requestAnimationFrame(() => ref.current.querySelector('[data-on="true"]')?.focus());
  };

  return (
    <div
      ref={ref}
      className={`seg${variant ? ` seg--${variant}` : ''}`}
      role={nav ? undefined : 'radiogroup'}
      aria-label={label}
      data-compact={compact || undefined}
      onKeyDown={onKeyDown}
    >
      {options.map((o) => {
        const on = o.value === value;
        return (
          <button
            key={o.value}
            type="button"
            data-on={on}
            role={nav ? undefined : 'radio'}
            aria-checked={nav ? undefined : on}
            aria-current={nav && on ? 'page' : undefined}
            aria-label={compact ? o.label : undefined}
            tabIndex={nav || on ? 0 : -1}
            onClick={() => onChange(o.value)}
          >
            {o.icon && <Icon name={o.icon} />}
            <span>{o.label}</span>
          </button>
        );
      })}
      <i className="seg__glide" ref={glide} aria-hidden="true" />
    </div>
  );
}
