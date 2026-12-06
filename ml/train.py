"""Train the ISL phrase classifier on features from extract_features.py and export ONNX.
Input  'sequence' [1, SEQ, 318]  (159 features + 159 frame-to-frame deltas, as in the browser)
Output 'logits'   [1, n_classes]; the last class is '__idle__' (no signing).
Usage: python ml/train.py --seq 30 --epochs 60 [--final]   (--final trains on all clips and exports)
"""
import argparse, glob, json, os, numpy as np, torch, torch.nn as nn

p = argparse.ArgumentParser()
p.add_argument('--seq', type=int, default=30)
p.add_argument('--epochs', type=int, default=60)
p.add_argument('--final', action='store_true')
p.add_argument('--hidden', type=int, default=160)
p.add_argument('--aug', action='store_true')
p.add_argument('--tag', default='')
p.add_argument('--warp', action='store_true')
p.add_argument('--drop', type=float, default=0.3)
a = p.parse_args()
torch.set_num_threads(5); torch.manual_seed(0); np.random.seed(0)
HERE = os.path.dirname(os.path.abspath(__file__)); F = 159; SEQ = a.seq; MINF = 8

vids = []
for f in sorted(glob.glob(os.path.join(HERE, 'features', '*.npz'))):
    z = np.load(f); x = z['x']
    if len(x) >= MINF: vids.append((x, str(z['label'])))
labels = sorted({l for _, l in vids}); IDLE = len(labels); names = labels + ['__idle__']
cid = {l: i for i, l in enumerate(labels)}
# one held-out clip per sentence (no signer info exists in the corpus, so this is clip-level, not signer-level)
seen, train, test = {}, [], []
for x, l in vids:
    seen[l] = seen.get(l, 0) + 1
    (test if seen[l] == 3 else train).append((x, l))
if a.final: train, test = vids, test
print(len(labels), 'sentences,', len(train), 'train clips,', len(test), 'test clips')


def window(x, rng, train_mode):
    n = len(x)
    if train_mode and a.warp and n >= 12:
        sp = rng.uniform(0.7, 1.4)                      # signing speed varies between people
        span = (SEQ - 1) * sp + 1
        if span >= n: idx = np.linspace(0, n - 1, SEQ)
        else:
            s0 = rng.uniform(0, n - span); idx = s0 + np.arange(SEQ) * sp
        w = x[np.clip(np.round(idx).astype(int), 0, n - 1)]
    elif n < SEQ:  # same resampling as the browser for short buffers
        idx = [int(t * (n - 1) / (SEQ - 1)) for t in range(SEQ)]
        w = x[idx]
    else:
        stride = rng.choice([1, 1, 1, 2]) if train_mode else 1
        span = (SEQ - 1) * stride + 1
        if span > n: stride, span = 1, SEQ
        s = rng.integers(0, n - span + 1) if train_mode else max(0, (n - span) // 2)
        w = x[s:s + span:stride][:SEQ]
    if train_mode:
        w = w.copy()
        if a.aug:
            t3 = w.reshape(len(w), -1, 3)
            th = rng.uniform(-0.25, 0.25); c, s_ = np.cos(th), np.sin(th)
            xy = t3[:, :, :2].copy()
            t3[:, :, 0] = c * xy[:, :, 0] - s_ * xy[:, :, 1]; t3[:, :, 1] = s_ * xy[:, :, 0] + c * xy[:, :, 1]
            w = t3.reshape(len(w), -1)
            w *= rng.uniform(0.85, 1.15)
            if rng.random() < 0.15: w[:, 33:96] = 0   # lose one hand
            elif rng.random() < 0.15: w[:, 96:159] = 0
            w += rng.normal(0, 0.03, w.shape).astype(np.float32)
        else:
            w += rng.normal(0, 0.01, w.shape).astype(np.float32)
            w *= rng.uniform(0.92, 1.08)
    d = np.zeros_like(w); d[1:] = w[1:] - w[:-1]
    return np.concatenate([w, d], 1)


def idle_clips():
    out = []
    for x, _ in vids:
        no_hand = (np.abs(x[:, 27:]).sum(1) == 0)
        # runs of frames with hands down / not visible
        i = 0
        while i < len(x):
            if no_hand[i]:
                j = i
                while j < len(x) and no_hand[j]: j += 1
                if j - i >= MINF: out.append(x[i:j])
                i = j
            else: i += 1
    return out
idles = idle_clips(); print(len(idles), 'idle segments')


def sample(batch, rng, data, train_mode=True):
    X, Y = [], []
    for _ in range(batch):
        if rng.random() < 0.08 and idles:
            X.append(window(idles[rng.integers(len(idles))], rng, train_mode)); Y.append(IDLE)
        else:
            x, l = data[rng.integers(len(data))]
            # signing happens in the middle of a clip; drop leading/trailing hands-down frames sometimes
            X.append(window(x, rng, train_mode)); Y.append(cid[l])
    return torch.tensor(np.array(X)), torch.tensor(Y)


class Net(nn.Module):
    def __init__(s, n):
        super().__init__()
        s.inp = nn.Sequential(nn.Linear(2 * F, a.hidden), nn.LayerNorm(a.hidden), nn.GELU(), nn.Dropout(a.drop))
        s.gru = nn.GRU(a.hidden, a.hidden, num_layers=2, batch_first=True, dropout=a.drop, bidirectional=False)
        s.out = nn.Sequential(nn.Dropout(a.drop), nn.Linear(a.hidden * 2, n))
    def forward(s, sequence):
        h, _ = s.gru(s.inp(sequence))
        return s.out(torch.cat([h[:, -1], h.mean(1)], 1))


net = Net(len(names)); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
steps = 200; sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=a.epochs * steps)
rng = np.random.default_rng(1); lossf = nn.CrossEntropyLoss(label_smoothing=0.1)


def evaluate():
    net.eval(); r = np.random.default_rng(5); win_ok = win_n = clip_ok = 0
    with torch.no_grad():
        for x, l in test:
            ws = [window(x, r, True) for _ in range(40)]  # random windows, no noise-free guarantee
            pr = torch.softmax(net(torch.tensor(np.array(ws))), 1)
            win_ok += (pr.argmax(1) == cid[l]).sum().item(); win_n += len(ws)
            clip_ok += int(pr.mean(0).argmax().item() == cid[l])
    net.train(); return win_ok / max(1, win_n), clip_ok / max(1, len(test))


for ep in range(a.epochs):
    tot = 0
    for _ in range(steps):
        X, Y = sample(64, rng, train); loss = lossf(net(X), Y)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item()
    if (ep + 1) % 5 == 0 or ep == a.epochs - 1:
        w, c = evaluate(); print(f'epoch {ep+1} loss {tot/steps:.3f} held-out window acc {w:.3f} clip acc {c:.3f}', flush=True)

if not a.final:
    net.eval(); r = np.random.default_rng(5); rows = []
    with torch.no_grad():
        for x, l in test:
            ws = [window(x, r, True) for _ in range(40)]
            pr = torch.softmax(net(torch.tensor(np.array(ws))), 1).mean(0)
            rows.append({'true': l, 'pred': names[int(pr.argmax())], 'p': float(pr.max())})
    json.dump(rows, open(os.path.join(HERE, 'heldout_predictions.json'), 'w'), indent=1)
    print('saved heldout predictions', len(rows))

if a.final:
    net.eval(); out = os.path.join(HERE, '..', 'public', 'models')
    torch.onnx.export(net, torch.zeros(1, SEQ, 2 * F), os.path.join(out, 'isl_pose_hands_gru.onnx'),
                      input_names=['sequence'], output_names=['logits'], opset_version=17, dynamo=False)
    json.dump(names, open(os.path.join(out, 'isl_video_classes.json'), 'w'), indent=1)
    print('exported', len(names), 'classes, seq', SEQ)
