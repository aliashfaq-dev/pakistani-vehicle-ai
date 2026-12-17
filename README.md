# Pakistani Vehicle AI

Video analytics for Pakistani road footage. Detect and track vehicles, estimate visible body colour, and expose a pluggable make/model recognition interface. Produces annotated MP4 and JSON/CSV results.

## Architecture
- frontend: Next.js 15 + React 19
- backend: FastAPI + OpenCV + Ultralytics YOLO
- tracking: ByteTrack
- deployment: frontend on Vercel; inference API on Railway or another persistent container host

## Important limitations
The default COCO checkpoint supports car, motorcycle, bus and truck. It does not reliably cover Pakistani rickshaws, vans or local subtypes. Configure PAKISTAN_VEHICLE_WEIGHTS with a legally usable local checkpoint to extend detection. Make/model is reported as Unknown until a compatible classifier is configured and validated. Colour is a heuristic estimate, not a calibrated probability. Do not claim accuracy until tested against a manually labelled Pakistani-road holdout set.

## Local run
1. Install Python 3.11 and Node.js 20+.
2. API: cd backend; create a virtual environment; pip install -r requirements.txt; uvicorn app.main:app --reload --port 8000.
3. Web: cd frontend; npm install; copy .env.example to .env.local; set NEXT_PUBLIC_API_URL=http://127.0.0.1:8000; npm run dev.
4. Open http://localhost:3000 and upload an MP4, MOV, AVI, MKV or WEBM clip.

## API
- GET /health
- POST /analyze with multipart field file; optional conf and sample_every
- GET /outputs/{filename}

## Validation
Run pytest in backend. Test day/night, front/rear/side views, occlusion, motorcycles, rickshaws, buses, trucks and local vehicle variants. Keep test footage separate from training data.

## Licensing
Code is MIT. Model checkpoints and datasets retain their own licenses; verify them before redistribution or commercial use.
