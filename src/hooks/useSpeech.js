import { useCallback, useEffect, useState } from 'react';

/* Browser text-to-speech. Prefers an Indian English voice when the device has one. */
const isIndian = (v) => /^(en-IN|hi|ta|te|kn|ml|mr|bn|gu|pa)/i.test(v.lang);
/** Only two voices are offered: one Indian-English and one Hindi when the device has them, otherwise two Indian voices. */
function pickVoices(all) {
  const ind = all.filter(isIndian);
  const en = ind.find((v) => v.lang === 'en-IN');
  const hi = ind.find((v) => v.lang.toLowerCase().startsWith('hi'));
  const chosen = [en, hi].filter(Boolean);
  for (const v of ind) if (chosen.length < 2 && !chosen.includes(v)) chosen.push(v);
  return chosen.length ? chosen : all.slice(0, 2);
}

export default function useSpeech() {
  const synth = typeof window !== 'undefined' ? window.speechSynthesis : null;
  const [voices, setVoices] = useState([]);
  const [voiceURI, setVoiceURI] = useState('');
  const [rate, setRate] = useState(1);
  const [speaking, setSpeaking] = useState(false);

  useEffect(() => {
    if (!synth) return;
    const load = () => {
      const list = pickVoices([...synth.getVoices()]);
      setVoices(list);
      setVoiceURI((cur) => (list.some((v) => v.voiceURI === cur) ? cur : list[0]?.voiceURI || ''));
    };
    load();
    synth.addEventListener?.('voiceschanged', load);
    return () => synth.removeEventListener?.('voiceschanged', load);
  }, [synth]);

  const speak = useCallback((text) => {
    if (!synth || !text) return;
    synth.cancel();
    const u = new SpeechSynthesisUtterance(text);
    const v = voices.find((x) => x.voiceURI === voiceURI);
    if (v) { u.voice = v; u.lang = v.lang; }
    u.rate = rate;
    u.onstart = () => setSpeaking(true);
    u.onend = u.onerror = () => setSpeaking(false);
    synth.speak(u);
  }, [synth, voices, voiceURI, rate]);

  return { supported: !!synth, voices, voiceURI, setVoiceURI, rate, setRate, speaking, speak };
}
