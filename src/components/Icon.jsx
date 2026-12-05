/* Stroke icon set — one source so every icon shares weight and caps. */
const PATHS = {
  camera: <><path d="M15 10l4.5-2.6a.6.6 0 0 1 .9.5v8.2a.6.6 0 0 1-.9.5L15 14" /><rect x="3" y="6" width="12" height="12" rx="2.5" /></>,
  upload: <><path d="M12 15V4" /><path d="M7.5 8.5 12 4l4.5 4.5" /><path d="M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" /></>,
  lock: <><rect x="5" y="11" width="14" height="9" rx="2" /><path d="M8 11V8a4 4 0 0 1 8 0v3" /></>,
  sliders: <><path d="M4 7h10" /><path d="M18 7h2" /><circle cx="16" cy="7" r="2" /><path d="M4 17h4" /><path d="M12 17h8" /><circle cx="10" cy="17" r="2" /></>,
  points: <><circle cx="6" cy="6" r="1.6" /><circle cx="18" cy="6" r="1.6" /><circle cx="12" cy="12" r="1.6" /><circle cx="6" cy="18" r="1.6" /><circle cx="18" cy="18" r="1.6" /><path d="M7.2 7.2l3.6 3.6M16.8 7.2l-3.6 3.6M7.2 16.8l3.6-3.6M16.8 16.8l-3.6-3.6" /></>,
  mirror: <><path d="M12 3v18" strokeDasharray="2 2.5" /><path d="M9 7 4 17h5z" /><path d="M15 7l5 10h-5z" /></>,
  stop: <rect x="6.5" y="6.5" width="11" height="11" rx="2.5" />,
  speaker: <><path d="M11 5 6.5 9H3v6h3.5L11 19z" /><path d="M15.5 8.8a4.5 4.5 0 0 1 0 6.4" /><path d="M18.4 6a8.5 8.5 0 0 1 0 12" /></>,
  speakerSm: <><path d="M11 5 6.5 9H3v6h3.5L11 19z" /><path d="M15.5 8.8a4.5 4.5 0 0 1 0 6.4" /></>,
  undo: <><path d="M9 14 4 9l5-5" /><path d="M4 9h10.5a5.5 5.5 0 0 1 0 11H11" /></>,
  trash: <><path d="M5 7h14" /><path d="M10 11v6M14 11v6" /><path d="M6.5 7l.8 12a2 2 0 0 0 2 1.8h5.4a2 2 0 0 0 2-1.8l.8-12" /><path d="M9.5 7V5a1 1 0 0 1 1-1h3a1 1 0 0 1 1 1v2" /></>,
  translate: <><circle cx="12" cy="12" r="8.5" /><ellipse cx="12" cy="12" rx="8.5" ry="3.2" /><ellipse cx="12" cy="12" rx="3.2" ry="8.5" /></>,
  library: <><rect x="4" y="4" width="6.5" height="6.5" rx="1.8" /><rect x="13.5" y="4" width="6.5" height="6.5" rx="1.8" /><rect x="4" y="13.5" width="6.5" height="6.5" rx="1.8" /><rect x="13.5" y="13.5" width="6.5" height="6.5" rx="1.8" /></>,
  search: <><circle cx="11" cy="11" r="6.5" /><path d="m20 20-4.2-4.2" /></>,
  play: <path d="M8 5.5v13a.6.6 0 0 0 .9.5l10.4-6.5a.6.6 0 0 0 0-1L8.9 5a.6.6 0 0 0-.9.5z" />,
  target: <><circle cx="12" cy="12" r="8.5" /><circle cx="12" cy="12" r="4.5" /><circle cx="12" cy="12" r="1" /></>,
  arrow: <><path d="M5 12h14" /><path d="m13 6 6 6-6 6" /></>,
  close: <><path d="M6 6l12 12" /><path d="M18 6 6 18" /></>,
  check: <path d="m5 12.5 4.5 4.5L19 7.5" />,
  hand: <><path d="M8 13V5.5a1.5 1.5 0 0 1 3 0V11" /><path d="M11 10V4.5a1.5 1.5 0 0 1 3 0V11" /><path d="M14 10.5V6a1.5 1.5 0 0 1 3 0v8a6 6 0 0 1-6 6h-.6a6 6 0 0 1-4.6-2.2L3.6 15a1.5 1.5 0 0 1 2.3-1.9L8 15" /></>,
};

export default function Icon({ name, size, className }) {
  return (
    <svg viewBox="0 0 24 24" className={className} width={size} height={size} aria-hidden="true">
      {PATHS[name]}
    </svg>
  );
}
