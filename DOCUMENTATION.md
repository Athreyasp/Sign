# SignSphere: how it works

SignSphere reads Indian Sign Language (ISL) from a webcam or an uploaded video, shows the result as text and speaks it ("Thank you is being shown"). Everything runs in the browser, so video never leaves the device.

This document explains **how a video becomes text**, **how the model was trained**, **which algorithms are used**, and **what is and is not done**.

---

## 1. What is done, and what is not

| Part | Status |
|---|---|
| **Phrases** (100 ISL-CSLRT sentences) | **Trained model.** Works live and on uploaded videos |
| **Alphabets A–Z** | Works, but with **ASL** starter shapes read from a chart photo, plus letters you record yourself. No trained ISL letter model, because the corpus has no letter recordings |
| **Words** | Not done (removed from the site). The corpus has only 4–5 still images per word |
| Accuracy on a new person | **Not measured.** The dataset has no signer labels |

Measured accuracy of the phrase model (one held-out clip per sentence, 100 classes, chance is 1%):

| | Per 60-frame window | Per whole clip |
|---|---|---|
| Final model (60-frame window + augmentation) | about 37% | about 44% |
| First attempt (30-frame window) | about 22% | about 31% |

These are numbers on clips the model did not train on, **not** on a new signer. Use them as a rough guide only.

---

## 2. From video to text: the pipeline

```
 video frame
     │
     ▼
 [1] MediaPipe Hand Landmarker  ──► 21 points per hand (up to 2 hands)
 [2] MediaPipe Pose Landmarker  ──► 33 body points, of which 9 are used
     │
     ▼
 [3] Feature vector, 159 numbers per frame (normalised, see §3)
     │
     ▼
 [4] Window of 60 frames (about 2.4 s), plus frame-to-frame change (velocity)  ──► 60 × 318 numbers
     │
     ▼
 [5] GRU neural network (ONNX Runtime Web)  ──► 101 scores  (100 sentences + "idle")
     │
     ▼
 [6] Softmax, smoothing, confidence + hold-steady rule
     │
     ▼
 text on screen  ──► sentence box  ──► text-to-speech ("X is being shown.")
```

The model never sees pixels. It sees only the **positions of the hands and body**, which is why it works on-device and across different backgrounds and lighting.

### Why landmarks and not raw video?

- Small input (159 numbers per frame), so it runs fast in the browser on a laptop.
- Not affected by background, clothes or lighting.
- Small datasets are enough: the corpus has only about 3 clips per sentence.

---

## 3. The features (159 numbers per frame)

The same code is written twice, in `src/hooks/useIslRecogniser.js` (browser) and `ml/extract_features.py` (training), so training and the live app see identical numbers.

| Numbers | What | How it is normalised |
|---|---|---|
| 27 | 9 body points: nose, shoulders, elbows, wrists, hips | Relative to the midpoint between the shoulders, divided by shoulder width. This removes distance to the camera and where the person stands |
| 6 | Wrist position of each hand | Same shoulder-based normalisation |
| 126 | Shape of each hand: 21 points × 3 for two hands | Relative to the wrist, divided by the wrist-to-middle-finger-base distance. This describes the finger shape only, whatever the hand size |

Hands are ordered left to right in the image, so "hand 1" is always the one on the left.

On top of this, each of the 60 frames gets **velocity** (the change from the previous frame), giving 318 numbers per frame. Signs are movements, so speed and direction matter.

---

## 4. The model: a GRU

A **GRU** (Gated Recurrent Unit) is a neural network built for sequences. It reads the 60 frames in order and keeps a memory of what has happened so far.

```
input  60 × 318
  │  Linear 318 → 160, LayerNorm, GELU, Dropout 0.3        (per frame)
  │  GRU, 2 layers, 160 hidden units, dropout 0.3
  │  take the last output and the average over time, join them (320 numbers)
  │  Dropout 0.3, Linear 320 → 101
output  101 scores (logits)
```

The 101 outputs are the 100 sentences plus one **"idle"** class meaning "nobody is signing". Without idle, the model would always name some sentence, even with hands down.

Size: about 1.6 MB as an ONNX file (`public/models/isl_pose_hands_gru.onnx`). It runs in the browser with **ONNX Runtime Web** (WebAssembly, single thread).

---

## 5. How it was trained

Scripts: `ml/extract_features.py` and `ml/train.py`.

### Data
- **ISL-CSLRT corpus:** 100 spoken sentences, performed by several signers.
- Only the **whole-sentence videos** were used: **339 clips** (about 3.4 per sentence). The single-word clips filed inside the sentence folders were skipped.
- Each video is read frame by frame with the same MediaPipe models used in the app. About 31,000 frames had a hand or body detected.
- **Idle examples:** stretches of video where no hand is visible (205 segments) became the "idle" class.

### Training windows
Each training example is a **random 60-frame window** from a clip, taken at the same ~25 fps the app uses. Short clips are stretched to 60 frames, as the app does. Sometimes every second frame is used, to cope with different frame rates.

### Augmentation (making the small dataset act bigger)
- Rotate the picture by up to ±14° (camera tilt)
- Scale by 0.85–1.15
- Randomly hide one hand (15% of the time)
- Add small noise
- 8% of examples are "idle"

### Settings
| | |
|---|---|
| Loss | Cross-entropy with label smoothing 0.1 |
| Optimiser | AdamW, weight decay 0.01 |
| Learning rate | One-cycle schedule, peak 0.003 |
| Batch size | 64 |
| Steps | 25 epochs × 200 steps |

### How accuracy was measured
For every sentence, the **third clip was held out** and the model trained on the rest (303 train, 36 test clips). For each held-out clip, many random windows were scored. "Per clip" averages the scores of all windows in the clip. The final exported model was then trained on **all** 339 clips.

### Confusion matrix
`CONFUSION_MATRIX.png` shows what the model predicted for each of the 36 held-out clips (rows = true sentence, columns = predicted, orange box = correct). Rebuild it with `python ml/train.py --epochs 25 --seq 60 --aug` then `python ml/confusion_matrix.py`. **16 of 36 are correct (44.4%)**; with one clip per sentence it is a rough guide, not a precise measurement.

| # | True Sentence | Predicted Sentence | Confidence | Match |
|---:|---|---|---:|:---:|
| 1 | he is going into the room | i am sitting in the class | 8.5% | ✗ |
| 2 | this place is beautiful | i am in dilemma what to do | 15.0% | ✗ |
| 3 | are you hiding something | are you hiding something | 16.5% | ✓ |
| 4 | bring water for me | bring water for me | 72.2% | ✓ |
| 5 | can you repeat that please | bring water for me | 51.7% | ✗ |
| 6 | congratulations | congratulations | 65.1% | ✓ |
| 7 | could you please talk slower | can you repeat that please | 21.8% | ✗ |
| 8 | do not worry | i really appreciate it | 23.7% | ✗ |
| 9 | help me | help me | 65.3% | ✓ |
| 10 | hi how are you | hi how are you | 28.1% | ✓ |
| 11 | how can i help you | i can not help you there | 61.6% | ✗ |
| 12 | how old are you | that is so kind of you | 28.6% | ✗ |
| 13 | i am (age) | i am crying | 39.9% | ✗ |
| 14 | i am crying | i am hungry | 31.0% | ✗ |
| 15 | i am hungry | i am (age) | 19.0% | ✗ |
| 16 | i am not really sure | i am afraid of that | 13.4% | ✗ |
| 17 | i am really grateful | nice to meet you | 24.3% | ✗ |
| 18 | i can not help you there | where are you from | 15.0% | ✗ |
| 19 | i like you i love you | i like you i love you | 82.9% | ✓ |
| 20 | i really appreciate it | i am crying | 9.4% | ✗ |
| 21 | it was nice chatting with you | it was nice chatting with you | 24.8% | ✓ |
| 22 | my name is xxxxxxxx | my name is xxxxxxxx | 89.9% | ✓ |
| 23 | nice to meet you | nice to meet you | 73.6% | ✓ |
| 24 | shall we go outside | he would be coming today | 9.8% | ✗ |
| 25 | thank you so much | thank you so much | 20.6% | ✓ |
| 26 | that is so kind of you | that is so kind of you | 29.0% | ✓ |
| 27 | we are all with you | we are all with you | 30.0% | ✓ |
| 28 | what are you doing | what are you doing | 15.3% | ✓ |
| 29 | what did you tell him | you can do it | 33.6% | ✗ |
| 30 | what do you do | what are you doing | 49.5% | ✗ |
| 31 | what do you think | what do you think | 13.9% | ✓ |
| 32 | what have you planned for your career | are you free today | 6.9% | ✗ |
| 33 | what is your phone number | what are you doing | 6.9% | ✗ |
| 34 | what you want | congratulations | 13.7% | ✗ |
| 35 | where are you from | where are you from | 18.5% | ✓ |
| 36 | who are you | who are you | 28.5% | ✓ |

### What helped and what did not
- **Longer window (30 → 60 frames):** the biggest gain, about 22% → 37% per window. A one-second window sees only a fragment of a sentence that lasts 3–8 seconds.
- **Augmentation:** did not change the 30-frame result on its own.

### Rebuild it
```bash
pip install mediapipe onnx onnxscript torch opencv-python
python ml/extract_features.py ../ISL_CSLRT_Corpus/Videos_Sentence_Level ml/features
python ml/train.py --epochs 25 --seq 60 --aug          # train and check held-out accuracy
python ml/train.py --epochs 25 --seq 60 --aug --final  # train on all clips, export ONNX + class list
```

---

## 6. How the app turns signing into text

### 6.1 Live camera (phrases)
1. The camera gives frames. Each new frame goes through the hand and pose models.
2. Features are stored with a timestamp. A browser may process only 5–10 frames per second (the camera gives 25–30), so the window is built **by time**: the last 2.4 s, resampled to 60 frames by interpolation. This keeps the model's input the same speed as in training.
3. Every ~120 ms the GRU runs. The scores are turned into probabilities (**softmax**) and **smoothed** over recent readings, so one noisy frame cannot change the answer.
4. If the "idle" score wins, nothing is shown. If hands leave the view for 0.6 s, the stored frames are dropped.
5. **Hold-steady rule** (Settings): the top sentence must stay above the minimum confidence (default 65%) for the hold time (default 0.8 s). Then it is **accepted once**, added to the sentence, the Recent list, and spoken: *"X is being shown."* This stops flicker and wrong words being spoken.

### 6.2 Uploaded video (phrases)
This reads the **whole** video, not in real time:
1. Sample the video at the model's own rate (25 samples per second of video time), whatever the file's frame rate (24, 30, 60 fps).
2. Step through it frame by frame (seek, detect hands and body, build features). Progress is shown.
3. Every 3 frames, run the GRU on the latest window (only once the window is well filled).
4. Group consecutive windows that agree into **segments** (each with start time and confidence). Segments above your confidence setting go to the sentence and the "Found in video" timeline.
5. If no stretch is confident but one sentence clearly leads on average (at least 20% and 2.5× the runner-up), it is reported as a **best match (not fully sure)**. Also compute an **overall best guess** (average of all windows). If no segment is confident enough, this is shown and labelled "best guess".

If the browser cannot decode the file (many browsers lack H.264/HEVC support), it is converted to WebM on the device with ffmpeg (WebAssembly, `src/lib/transcode.js`, loaded only when needed) and then analysed normally.

### 6.3 Alphabets
Different method, because there is no ISL letter dataset:
- **Nearest-letter** matching on the **shape of the hand** (126 numbers, as in §3), independent of where the hand is.
- Two sources of reference shapes: **starter ASL shapes** read from an alphabet chart photo (`src/data/aslSeed.json`, made by `ml/seed_asl.py`), expanded with small rotations and mirrored copies for left hands; and **letters you record** in the Teach panel (about 40 frames per take, kept in the browser). A letter you record replaces its starter shape.
- Confidence = how much closer the best letter is than the others (softmax over the distance to each letter) × how close the hand is to that letter. A hand far from every letter counts as "not a letter".
- Letters use the **hand model only** (no body model) on a downscaled frame, so a 5-second upload is read in about 10 seconds.
- The same hold-steady rule decides when a letter is accepted. Uploaded videos are read frame by frame and runs of the same letter become letters.

---

## 7. Algorithms used (summary)

| Step | Algorithm |
|---|---|
| Find hands | MediaPipe Hand Landmarker (21 points, up to 2 hands) |
| Find body | MediaPipe Pose Landmarker (lite) |
| Features | Landmark normalisation (shoulder-relative body, wrist-relative hands) + velocity |
| Phrase recognition | 2-layer **GRU** (recurrent neural network), 60-frame window |
| Training | AdamW, one-cycle learning rate, label smoothing, data augmentation |
| Run in browser | ONNX Runtime Web (WebAssembly) |
| Time handling (live) | Time-based window with linear interpolation |
| Stable output | Softmax, exponential smoothing, confidence + hold-steady rule |
| Upload analysis | Frame-by-frame reading, segment grouping, whole-video average |
| Alphabets | Nearest-letter matching on hand shape, with ASL starter shapes + user recordings |
| Speech | Browser text-to-speech (Web Speech API) |

---

## 8. Limits and how to improve

- **Accuracy is limited by data:** about 3 clips per sentence. The best improvement is **more recordings of each sentence from many different people**, then retrain with the commands above.
- **Only the 100 corpus sentences** are known. Any other sentence will get a wrong guess from these 100.
- **No tested accuracy for a new signer.** The dataset has no signer labels; test with someone new and record the result.
- **Alphabets are ASL starters**, not ISL. For ISL, record the letters in the Teach panel. J and Z move in ASL, so only their starting pose can match.
- **Speed depends on the computer.** A machine with a graphics card runs the hand models faster. The time-based window keeps results correct even when it is slow.

## 9. Files

```
src/pages/Translate.jsx          camera / upload, result, sentence, voice, Teach letters, dashboard
src/pages/Library.jsx            sign library
src/hooks/useIslRecogniser.js    phrase model: live loop and video analysis
src/hooks/useAlphabet.js         alphabet matching, recording, video analysis
src/hooks/useSpeech.js           text-to-speech
src/data/phrases.json            the 100 sentences
src/data/aslSeed.json            starter hand shapes for A–Z
ml/extract_features.py           videos to landmark features
ml/train.py                      train the GRU and export ONNX
ml/seed_asl.py                   starter letter shapes from a chart image
public/models/                   ONNX phrase model, class list, MediaPipe hand and pose models
```
