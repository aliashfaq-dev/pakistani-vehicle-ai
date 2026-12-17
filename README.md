# Pakistani Vehicle AI

Video analytics for Pakistani road footage. Detect and track vehicles, estimate visible body colour, and expose a pluggable make/model recognition interface. Produces annotated MP4 and JSON/CSV results.

## Architecture
- frontend: Next.js 15 + React 19
- backend: FastAPI + OpenCV + Ultralytics YOLO
- tracking: ByteTrack on every frame; colour and optional make/model attributes are sampled and voted per track
- deployment: frontend on Vercel; inference API on Railway or another persistent container host

## Pretrained detector
By default, the API downloads and caches the 53.2 MB `Pakistani_Trafic_V2.pt` checkpoint from Murtazakhanpro on Hugging Face. The model repository declares an MIT license and describes Pakistani traffic coverage including rickshaws, bikes, buses, cars and pedestrians. If download fails, the API falls back to YOLOv8n COCO. Set `PAKISTAN_VEHICLE_WEIGHTS` to override the detector with your own checkpoint. Do not treat the model card's description as an independently verified accuracy result.

## Make/model recognition
Set `PAKISTAN_MAKE_MODEL_WEIGHTS` to a compatible Ultralytics classification checkpoint. The pipeline classifies car crops, aggregates predictions per tracked vehicle and applies `MAKE_MODEL_MIN_CONFIDENCE` (default 0.55). Without a classifier, make/model is `Unknown`, not a guessed label. The PakVehicle-Net dataset on Hugging Face describes 48 Pakistani car make/model classes plus Unknown, but its license is CC BY-NC 4.0 and the dataset page requires access approval; verify rights and intended use before training or commercial deployment.

## Fine-tuning workflow

Extract representative frames for annotation with `python backend/scripts/extract_video_frames.py input.mp4 --output dataset_frames --every-seconds 1.5`. Build a labelled classification dataset with `train/<class-name>/` and `val/<class-name>/` folders, then run `python backend/scripts/train_make_model.py --data path/to/dataset --epochs 35 --device cpu`. Review per-class precision/recall and a separate held-out Pakistani clip set before setting the resulting `best.pt` as `PAKISTAN_MAKE_MODEL_WEIGHTS`. Do not put adjacent frames from the same source clip in both train and validation splits; that causes leakage and inflated scores.

## Colour recognition
Colour is currently an HSV body-region heuristic with track-level voting. It is not a calibrated probability and can be affected by night lighting, shadows, reflections, tinted windows and camera white balance. Validate it on representative local clips before relying on it.

## Local run
1. Install Python 3.11 and Node.js 20+.
2. API: `cd backend`; create a virtual environment; `pip install -r requirements.txt`; `uvicorn app.main:app --reload --port 8000`.
3. Web: `cd frontend`; `npm install`; copy `.env.example` to `.env.local`; set `NEXT_PUBLIC_API_URL=http://127.0.0.1:8000`; `npm run dev`.
4. Open http://localhost:3000 and upload an MP4, MOV, AVI, MKV or WEBM clip.

## API
- `GET /health`
- `POST /analyze` with multipart field `file`; optional `conf` and `sample_every`
- `GET /outputs/{filename}`

## Validation
Run `pytest -q` in backend. Test day/night, front/rear/side views, occlusion, motorcycles, rickshaws, buses, trucks and local variants. Keep a manually labelled holdout set separate from training data. No accuracy claim is valid until this evaluation is complete.

## Licensing
Project code: MIT. Model checkpoints and datasets retain their own licenses; verify each before redistribution or commercial use.
