import { useEffect, useState } from 'react';
import { Ambient, Brand } from './components/Chrome.jsx';
import Icon from './components/Icon.jsx';
import Segmented from './components/Segmented.jsx';
import SettingsMenu from './components/SettingsMenu.jsx';
import useHashRoute from './hooks/useHashRoute.js';
import useSpeech from './hooks/useSpeech.js';
import { useAlphabetStore } from './hooks/useAlphabet.js';
import { CATEGORIES, SIGNS } from './data/signs.js';
import Translate from './pages/Translate.jsx';
import Library from './pages/Library.jsx';


const PAGES = [
  { value: 'translate', label: 'Translate', icon: 'translate' },
  { value: 'library', label: 'Library', icon: 'library' },
];
const SOURCES = [
  { value: 'camera', label: 'Live', icon: 'camera' },
  { value: 'upload', label: 'Upload', icon: 'upload' },
];
const MODES = [
  { value: 'alphabet', label: 'Alphabets' },
  { value: 'phrase', label: 'Phrases' },
];
const CATS = CATEGORIES.map((c) => ({ value: c.id, label: c.label }));

export default function App() {
  const [route, go] = useHashRoute();
  const speech = useSpeech();
  const alphabet = useAlphabetStore();

  // translate state (lives here so it survives page switches)
  const [source, setSource] = useState('camera');
  const [mode, setMode] = useState('phrase');
  const [settings, setSettings] = useState({ threshold: 0.65, holdSec: 0.8 });
  const [history, setHistory] = useState([]);
  const [sentence, setSentence] = useState([]);
  const [target, setTarget] = useState(null);

  // library state
  const [category, setCategory] = useState('all');
  const [query, setQuery] = useState('');
  const [selectedId, setSelectedId] = useState(SIGNS.find((s) => s.label === 'A')?.id);

  useEffect(() => { document.title = route === 'library' ? 'Sign library · SignSphere' : 'SignSphere'; }, [route]);

  const practise = (sign) => {
    setMode(sign.category);
    setSource('camera');
    setTarget(sign.label);
    go('translate');
  };

  const app = {
    source, mode, settings, history, setHistory, sentence, setSentence, target, setTarget, speech,
    category, query, setQuery, selectedId, setSelectedId, practise, alphabet,
  };
  const page = route === 'library' ? 'library' : 'translate';

  return (
    <>
      <Ambient />
      <div className={`app is-ready${page === 'translate' ? ' app--flow' : ''}`}>
        <header className="topbar">
          <Brand />
          <nav className="dock" aria-label="Main">
            <Segmented nav label="Pages" options={PAGES} value={page} onChange={go} compact />
            <span className="dock__sep" aria-hidden="true" />
            <div className="dock__ctx" key={page}>
              {page === 'translate' ? (
                <>
                  <Segmented label="Input source" options={SOURCES} value={source} onChange={setSource} compact variant="violet" />
                  <span className="dock__sep" aria-hidden="true" />
                  <Segmented label="What to recognise" options={MODES} value={mode} onChange={(m) => { setMode(m); setTarget(null); }} variant="grad" />
                </>
              ) : (
                <Segmented label="Sign category" options={CATS} value={category} onChange={setCategory} variant="grad" />
              )}
            </div>
          </nav>
          <div className="topbar__end">
            <span className="privacy" title="Video is processed on this device"><Icon name="lock" />On-device</span>
            <SettingsMenu settings={settings} setSettings={setSettings} />
          </div>
        </header>

        <main className="page" key={page}>
          {page === 'library' ? <Library app={app} /> : <Translate app={app} />}
        </main>
      </div>
    </>
  );
}
