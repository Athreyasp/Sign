import { useCallback, useEffect, useState } from 'react';

/* Tiny hash router: #/ → translate, #/library → library. No dependency needed. */
const parse = () => (location.hash.replace(/^#\/?/, '').split(/[/?]/)[0] || 'translate');

export default function useHashRoute() {
  const [route, setRoute] = useState(parse);
  useEffect(() => {
    const on = () => setRoute(parse());
    window.addEventListener('hashchange', on);
    return () => window.removeEventListener('hashchange', on);
  }, []);
  const go = useCallback((r) => { location.hash = r === 'translate' ? '/' : `/${r}`; }, []);
  return [route, go];
}
