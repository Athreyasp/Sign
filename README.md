# SignSphere

Indian Sign Language (ISL) recognition in the browser. It reads signs from the webcam or an uploaded video, shows them as text and speaks them ("Thank you is being shown"). Video is processed on the device.

Full explanation of the model, training and pipeline: **[DOCUMENTATION.md](DOCUMENTATION.md)**.

## Run it

Requires Node.js 18+.

```bash
npm install
npm run dev      # http://localhost:5173
npm run build    # production build in dist/
```

## What it does

| Feature | How |
|---|---|
| **Phrases (live camera)** | Trained model for 100 ISL-CSLRT sentences, read from a 2-second window of hand and body landmarks |
| **Phrases (upload)** | The whole video is read frame by frame, with progress. It lists the signs found with their times and fills the sentence |
| **Alphabets (live camera and upload)** | Starts with **ASL** starter shapes for A–Z (one chart photo per letter, in `src/data/aslSeed.json`). Letters you record in the **Teach letters** panel replace the starter shape for that letter, and stay in this browser |
| Speech | Browser text-to-speech, "X is being shown." Choose voice and speed |
| Sentence | Speak, Undo and Clear |
| Library | Search every sign, hear it, or practise it on the camera |
| Settings | Minimum confidence and hold-steady time |

The starter letters are American Sign Language (ASL), not ISL, because the ISL-CSLRT corpus has no letter recordings. Hand shapes are matched, so J and Z (which move in ASL) match only their starting pose. ISL letters, or better-fitting ones for your signers, come from recording them in the Teach panel: once or twice per letter, moving the hand slightly. Turn the ASL starter off in that panel to use only your own recordings.

Rebuild the starter shapes from a chart image: `python ml/seed_asl.py chart.png`.

## Uploading a video

Choose **Upload** and add an MP4 or WebM. A video the browser cannot decode (some phone/HEVC files) shows a clear message. Convert it to H.264 MP4 and try again.

## Model

The phrase model has 100 sentences plus an "idle" class (nobody signing). Rebuild it from the corpus videos:

```bash
pip install mediapipe onnx onnxscript torch opencv-python
python ml/extract_features.py ../ISL_CSLRT_Corpus/Videos_Sentence_Level ml/features
python ml/train.py --epochs 25 --seq 60 --aug          # held-out check
python ml/train.py --epochs 25 --seq 60 --aug --final  # train on all clips + export ONNX
```

Measured on one held-out clip per sentence: about 37% per 60-frame window and 44% per whole clip (100 classes, chance 1%). The corpus has about 3 clips per sentence and no signer labels, so this is not a signer-independent figure. More recordings of each sentence from different people are the way to raise it.

## Layout

```
src/pages/Translate.jsx    camera / upload, result, sentence, voice, Teach letters
src/pages/Library.jsx      sign library
src/hooks/useIslRecogniser.js   phrase model (live + upload analysis)
src/hooks/useAlphabet.js        alphabet teaching, matching, upload analysis
ml/                        feature extraction and training scripts
public/models/             ONNX phrase model, MediaPipe hand and pose models
```
