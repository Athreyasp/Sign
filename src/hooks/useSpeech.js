import { useCallback, useEffect, useState } from 'react';

/* Browser text-to-speech. Prefers an Indian English voice when the device has one. */
const rank = (v) => (v.lang === 'en-IN' ? 0 : v.lang.startsWith('hi') ? 1 : v.lang.startsWith('en') ? 2 : 3);

export default function useSpeech() {
  const synth = typeof window !== 'undefined' ? window.speechSynthesis : null;
  const [voices, setVoices] = useState([]);
  const [voiceURI, setVoiceURI] = useState('');
  const [rate, setRate] = useState(1);
  const [speaking, setSpeaking] = useState(false);

  useEffect(() => {
    if (!synth) return;
    const load = () => {
      const list = [...synth.getVoices()].sort((a, b) => rank(a) - rank(b));
      setVoices(list);
      setVoiceURI((cur) => cur || list[0]?.voiceURI || '');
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
