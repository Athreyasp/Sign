import { useEffect, useMemo, useRef } from 'react';
import Icon from '../components/Icon.jsx';
import { CATEGORIES, MODE_LABEL, SIGNS, spokenLine } from '../data/signs.js';

const GROUP_TITLE = { alphabet: 'Alphabets', phrase: 'Phrases' };

export default function Library({ app }) {
  const { category, query, setQuery, selectedId, setSelectedId, speech, practise, alphabet } = app;
  const searchRef = useRef(null);

  const visible = useMemo(() => {
    const q = query.trim().toLowerCase();
    return SIGNS.filter((s) => (category === 'all' || s.category === category) && (!q || s.label.toLowerCase().includes(q)));
  }, [category, query]);

  const groups = useMemo(() => ['alphabet', 'phrase']
    .map((c) => ({ id: c, items: visible.filter((s) => s.category === c) }))
    .filter((g) => g.items.length), [visible]);

  const selected = SIGNS.find((s) => s.id === selectedId) ?? visible[0] ?? SIGNS[0];
  const idx = visible.findIndex((s) => s.id === selected.id);
  const taught = selected.category === 'alphabet' ? (alphabet.counts[selected.label] || 0) : 0;

  const step = (d) => {
    if (!visible.length) return;
    const next = visible[(Math.max(0, idx) + d + visible.length) % visible.length];
    setSelectedId(next.id);
    requestAnimationFrame(() => document.getElementById(`tile-${next.id}`)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' }));
  };

  // "/" focuses search
  useEffect(() => {
    const onKey = (e) => {
      if (e.key === '/' && document.activeElement?.tagName !== 'INPUT') { e.preventDefault(); searchRef.current?.focus(); }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const catLabel = CATEGORIES.find((c) => c.id === category)?.label;

  return (
    <div className="library">
      {/* ---------- Catalogue ---------- */}
      <section className="card catalog" aria-labelledby="lib-title">
        <div className="catalog__head">
          <div>
            <span className="eyebrow">{catLabel} · {visible.length} signs</span>
            <h1 className="catalog__title" id="lib-title">Sign library. <span>Everything SignSphere understands.</span></h1>
          </div>
          <label className="search">
            <span className="sr-only">Search signs</span>
            <Icon name="search" />
            <input ref={searchRef} type="search" placeholder="Search signs" value={query} onChange={(e) => setQuery(e.target.value)} />
            {!query && <kbd aria-hidden="true">/</kbd>}
          </label>
        </div>

        <div className="catalog__scroll">
          {groups.length === 0 && (
            <div className="empty">
              <strong>No sign called “{query}”.</strong>
              <span>Check the spelling, or switch to All in the bar above.</span>
            </div>
          )}
          {groups.map((g) => (
            <div className="group" key={g.id}>
              <div className="group__head">
                <h3>{GROUP_TITLE[g.id]}</h3><span>{g.items.length}</span><i className="group__rule" aria-hidden="true" />
              </div>
              <div className={`tiles${g.id === 'alphabet' ? '' : ' tiles--wide'}`}>
                {g.items.map((s, i) => (
                  <button
                    key={s.id} id={`tile-${s.id}`} type="button"
                    className={`tile tile--${s.category}`} style={{ '--i': i }}
                    aria-pressed={s.id === selected.id}
                    aria-label={`${s.label}, ${MODE_LABEL[s.category]}`}
                    onClick={() => setSelectedId(s.id)}
                  >
                    <span className="tile__meta" aria-hidden="true"><i />{s.category === 'alphabet' ? '' : MODE_LABEL[s.category]}</span>
                    <span className="tile__label">{s.label}</span>
                  </button>
                ))}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* ---------- Detail ---------- */}
      <section className="card detail" aria-label={`${selected.label} details`}>
        <div className="ref">
          <span className={`ref__glyph${selected.label.length > 3 ? ' ref__glyph--long' : ''}`} aria-hidden="true">{selected.label}</span>
          <span className="corner corner--tl" /><span className="corner corner--tr" />
          <span className="corner corner--bl" /><span className="corner corner--br" />
        </div>

        <div className="detail__title" key={selected.id}>
          <div className="detail__row">
            <span className="eyebrow">{MODE_LABEL[selected.category]}</span>
            {idx >= 0 && <span className="pager">{idx + 1} / {visible.length}</span>}
          </div>
          <h2 className="detail__name">{selected.label}</h2>
          <p className="detail__spoken">Speaks as <b>“{selected.label}”</b> is being shown.</p>
        </div>

        <dl className="facts">
          <div><dt>Source</dt><dd>{selected.category === 'alphabet' ? 'You' : 'ISL-CSLRT'}</dd></div>
          <div><dt>Status</dt>
            {selected.category === 'alphabet'
              ? <dd className={taught || alphabet.useSeed ? undefined : 'is-pending'}>{taught ? `${taught} samples` : alphabet.useSeed ? 'ASL starter' : 'not taught'}</dd>
              : <dd>trained</dd>}
          </div>
        </dl>

        <div className="detail__actions">
          <button type="button" className="btn btn--accent" onClick={() => practise(selected)}>
            <Icon name="target" />Practise this sign
          </button>
          <button type="button" className="btn btn--ghost" onClick={() => speech.speak(spokenLine(selected.label))}>
            <Icon name="speakerSm" />Hear it
          </button>
          <span className="spacer" />
          <button type="button" className="round round--back" aria-label="Previous sign" onClick={() => step(-1)}><Icon name="arrow" /></button>
          <button type="button" className="round" aria-label="Next sign" onClick={() => step(1)}><Icon name="arrow" /></button>
        </div>
      </section>
    </div>
  );
}
