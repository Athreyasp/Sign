"""Extract per-frame pose+hand features from the ISL-CSLRT sentence videos.

The feature layout is an exact port of extractPoseAndHands() in
src/hooks/useIslRecogniser.js (159 numbers per frame), so training matches the browser.
Usage: python ml/extract_features.py <Videos_Sentence_Level dir> <out dir>
"""
import os, re, sys, numpy as np, cv2
from multiprocessing import Pool
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, '..', 'public', 'models')
POSE_IDX = [0, 11, 12, 13, 14, 15, 16, 23, 24]
FEAT_DIM = 159


def norm_hand(c):
    w = c[0]
    d = np.array([c[9].x - w.x, c[9].y - w.y, c[9].z - w.z])
    raw = np.linalg.norm(d)
    s = raw if raw > 1e-4 else 1.0
    out = np.zeros(63, np.float32)
    for i in range(21):
        out[i*3:i*3+3] = [(c[i].x - w.x)/s, (c[i].y - w.y)/s, (c[i].z - w.z)/s]
    return out


def extract(hands, poses):
    if not hands and not poses:
        return None
    f = np.zeros(FEAT_DIM, np.float32)
    mx, my, mz, sw = 0.5, 0.5, 0.0, 0.25
    if poses:
        p = poses[0]
        l, r = p[11], p[12]
        mx, my, mz = (l.x+r.x)/2, (l.y+r.y)/2, (l.z+r.z)/2
        d = np.linalg.norm([l.x-r.x, l.y-r.y, l.z-r.z])
        if d > 1e-4: sw = d
        for i, k in enumerate(POSE_IDX):
            q = p[k]
            f[i*3:i*3+3] = [(q.x-mx)/sw, (q.y-my)/sw, (q.z-mz)/sw]
    if hands:
        for h, c in enumerate(sorted(hands, key=lambda c: c[0].x)[:2]):
            f[27+h*3:27+h*3+3] = [(c[0].x-mx)/sw, (c[0].y-my)/sw, (c[0].z-mz)/sw]
            f[33+h*63:33+h*63+63] = norm_hand(c)
    return f


def make():
    hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=os.path.join(MODELS, 'hand_landmarker.task')),
        running_mode=vision.RunningMode.VIDEO, num_hands=2, min_hand_detection_confidence=0.4))
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=os.path.join(MODELS, 'pose_landmarker_lite.task')),
        running_mode=vision.RunningMode.VIDEO, num_poses=1, min_pose_detection_confidence=0.4))
    return hand, pose


def work(job):
    path, label, out = job
    if os.path.exists(out):
        return out, -1
    hand, pose = make()
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    feats, i = [], 0
    while True:
        ok, fr = cap.read()
        if not ok: break
        h, w = fr.shape[:2]
        sc = 480 / max(h, w)
        if sc < 1: fr = cv2.resize(fr, (int(w*sc), int(h*sc)))
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        ts = int(i * 1000 / fps); i += 1
        f = extract(hand.detect_for_video(img, ts).hand_landmarks, pose.detect_for_video(img, ts).pose_landmarks)
        if f is not None: feats.append(f)
    cap.release()
    np.savez_compressed(out, x=np.array(feats, np.float32).reshape(-1, FEAT_DIM), label=label, frames=i)
    return out, len(feats)


if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    jobs = []
    for d in sorted(os.listdir(src)):
        if not os.path.isdir(os.path.join(src, d)): continue
        for f in sorted(os.listdir(os.path.join(src, d))):
            stem = re.sub(r'\s*\(\d+\)', '', os.path.splitext(f)[0]).strip().lower()
            # keep whole-sentence clips only (skip the single-word clips filed in the same folder)
            if stem == d.strip().lower() or f.upper().startswith('MVI_'):
                jobs.append((os.path.join(src, d, f), d.strip().lower(), os.path.join(dst, f'{len(jobs):04d}.npz')))
    print(len(jobs), 'videos', flush=True)
    with Pool(10) as p:
        for n, (o, k) in enumerate(p.imap_unordered(work, jobs)):
            print(n+1, o, k, flush=True)
