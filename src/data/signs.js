import TRAINED_PHRASES from './phrases.json';
/* Sign catalogue: alphabets A–Z (recorded by the user) and the 100 trained ISL-CSLRT sentences. */

export const CATEGORIES = [
  { id: 'all', label: 'All' },
  { id: 'alphabet', label: 'Alphabets' },
  { id: 'phrase', label: 'Phrases' },
];

export const MODE_LABEL = { alphabet: 'Alphabet', phrase: 'Phrase' };

const letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('').map((l) => ({
  id: `a-${l}`, label: l, category: 'alphabet', hands: null, source: 'Recorded by you',
}));


const phrases = TRAINED_PHRASES.map((p) => ({
  id: `p-${p.toLowerCase().replace(/\s+/g, '-')}`, label: p, category: 'phrase', hands: 2, source: 'ISL-CSLTR', status: 'ready',
}));

export const SIGNS = [
  ...letters.map((s) => ({ ...s, status: 'planned' })),
  ...phrases,
];

export const vocabFor = (mode) => SIGNS.filter((s) => s.category === mode).map((s) => s.label);

export const spokenLine = (label) => `${label} is being shown.`;
