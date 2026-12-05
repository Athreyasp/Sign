"""Build starter ASL letter shapes from an alphabet chart image (one photo per letter).
Usage: python ml/seed_asl.py <chart.png>  ->  src/data/aslSeed.json  (A..Z -> 126 hand-shape numbers)
Feature = the same normalised hand shape the browser uses (useAlphabet.js, 'hand shape only')."""
import json, os, sys, numpy as np, cv2, mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

HERE = os.path.dirname(os.path.abspath(__file__))
img = cv2.imread(sys.argv[1]); H, W = img.shape[:2]
rows = [("ABCDE", 93, 192), ("FGHIJ", 192, 288), ("KLMNO", 288, 398), ("PQRST", 398, 505), ("UVWXYZ", 505, 612)]
det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=mpp.BaseOptions(model_asset_path=os.path.join(HERE, '..', 'public', 'models', 'hand_landmarker.task')),
    running_mode=vision.RunningMode.IMAGE, num_hands=1, min_hand_detection_confidence=0.15, min_hand_presence_confidence=0.15))


def shape(c):
    w = c[0]; d = np.array([c[9].x - w.x, c[9].y - w.y, c[9].z - w.z]); s = np.linalg.norm(d) or 1.0
    return [v for p in c for v in ((p.x - w.x) / s, (p.y - w.y) / s, (p.z - w.z) / s)]


seed, missing = {}, []
for letters, y0, y1 in rows:
    n = len(letters); cw = W / n
    for i, L in enumerate(letters):
        # the hand sits in the upper-left of each cell; the printed letter is bottom-right
        x0, x1 = int(i * cw), int((i + 1) * cw)
        cell = img[y0:y1, x0:x1]
        found = None
        crops = (cell, cell[: int(cell.shape[0] * 0.9), : int(cell.shape[1] * 0.85)], cell[:, : int(cell.shape[1] * 0.7)],
                 cell[: int(cell.shape[0] * 0.85), :], cell[:, : int(cell.shape[1] * 0.55)])
        for crop in crops:
            for scale in (3, 4, 2):
                big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                # pad with the chart's background so a hand at the edge still has context
                big = cv2.copyMakeBorder(big, 60, 60, 60, 60, cv2.BORDER_REPLICATE)
                r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(big, cv2.COLOR_BGR2RGB)))
                if r.hand_landmarks:
                    found = r.hand_landmarks[0]
                    h2, w2 = big.shape[:2]
                    for q in found:  # map back to the cell, then to the chart, for the overlay
                        cv2.circle(img, (int(x0 + (q.x * w2 - 60) / scale), int(y0 + (q.y * h2 - 60) / scale)), 2, (0, 0, 255), -1)
                    break
            if found is not None: break
        if found is None: missing.append(L); continue
        seed[L] = [round(x, 3) for x in shape(found)]
cv2.imwrite(os.path.join(HERE, 'asl_overlay.png'), img)
json.dump(seed, open(os.path.join(HERE, '..', 'src', 'data', 'aslSeed.json'), 'w'))
print('letters found:', len(seed), 'missing:', missing)
