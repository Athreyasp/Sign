"""Draw the confusion matrix of the phrase model on held-out clips (clips the model was NOT trained on).
Run train.py without --final first; it writes heldout_predictions.json."""
import json, os, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
rows = json.load(open(os.path.join(HERE, 'heldout_predictions.json')))
true = [r['true'] for r in rows]; pred = [r['pred'] for r in rows]
labels = sorted(set(true) | set(pred)); ix = {l: i for i, l in enumerate(labels)}
m = np.zeros((len(labels), len(labels)), int)
for t, p in zip(true, pred): m[ix[t], ix[p]] += 1
acc = np.mean([t == p for t, p in zip(true, pred)])
rows_l = sorted(set(true))  # only classes that have a test clip
sub = m[[ix[l] for l in rows_l]]
fig, ax = plt.subplots(figsize=(max(14, len(labels) * 0.34), max(9, len(rows_l) * 0.32)))
im = ax.imshow(sub, cmap='Purples', vmin=0, vmax=max(1, sub.max()), aspect='auto')
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=90, fontsize=7)
ax.set_yticks(range(len(rows_l))); ax.set_yticklabels(rows_l, fontsize=8)
for i, l in enumerate(rows_l):
    for j in range(len(labels)):
        if sub[i, j]: ax.text(j, i, sub[i, j], ha='center', va='center', color='white' if sub[i, j] > .5 else 'black', fontsize=8)
    ax.add_patch(plt.Rectangle((ix[l] - .5, i - .5), 1, 1, fill=False, ec='#F59E0B', lw=1.2))  # correct cell
ax.set_xlabel('Predicted sentence'); ax.set_ylabel('True sentence')
ax.set_title(f'SignSphere phrase model: confusion matrix on {len(rows)} held-out clips\n'
             f'clip accuracy {acc:.1%} (chance 1%). Orange box = correct cell. Small test set: treat as a rough guide.')
plt.tight_layout(); plt.savefig(os.path.join(HERE, 'confusion_matrix.png'), dpi=150)
print('accuracy', round(acc, 3), 'clips', len(rows))
for t, p in zip(true, pred):
    if t != p: print(f'  {t!r} -> {p!r}')
