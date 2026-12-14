# EduSense

**Real-time student engagement analysis.** A webcam agent analyses a student's face a few
times per second, a FastAPI backend scores and stores the signals, and a live dashboard
shows how engagement changes over a study session.

[![CI](https://github.com/aayushabatra/edusense/actions/workflows/ci.yml/badge.svg)](https://github.com/aayushabatra/edusense/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

![EduSense dashboard](docs/dashboard.png)

**Privacy by design:** video never leaves the student's machine. The agent sends only
numbers (face present, eyes visible, head position, emotion label), never frames or images.

## How it works

```mermaid
flowchart LR
    subgraph Student machine
        CAM[Webcam] --> A[Vision agent<br/>OpenCV]
        A -->|face, eyes, head offset| E[FER+ CNN<br/>emotion]
    end
    A -->|batched JSON over HTTP<br/>retries + local buffer| API[FastAPI]
    API -->|score each frame| DB[(PostgreSQL / SQLite)]
    DB --> AN[Analytics<br/>summary + timeline]
    AN --> D[Dashboard]
```

1. **Vision agent** (`src/edusense/vision`, `src/edusense/agent`)
   - Haar-cascade frontal face detection. The student is the largest face, and background faces are filtered out by size.
   - Eye detection, restricted to the upper half of the face to avoid false positives.
   - Head offset: how far the face is from the centre of the frame.
   - Optional emotion classification with the **FER+ CNN** (ONNX), run through OpenCV's DNN module, so no PyTorch or TensorFlow is needed at runtime.
   - Samples are buffered and sent in batches. Requests are retried with exponential backoff, and a bounded buffer means a network blip loses no data.
2. **API** (`src/edusense/api`)
   - Stores raw signals and computes the **engagement score on the server**, so the formula can change without updating agents. Every row records its `scoring_version`.
   - Bulk-inserts each batch in one multi-row `INSERT`.
   - Optional `X-API-Key` protection on write endpoints.
3. **Dashboard**: a single static page, plain JavaScript and SVG with no build step. It refreshes every 5 seconds while a session is live.

## Engagement score

A transparent heuristic in `[0, 1]` (`src/edusense/scoring.py`):

| Signal | Effect |
|---|---|
| No face in frame | score = 0 (absent or turned away) |
| Frontal face present | base 0.5 |
| Eyes visible | +0.3 |
| Face centred | up to +0.2, falling to 0 as the head drifts to the side |
| Emotion (if the model ran) | × 1.0 for neutral/happy/surprised, × 0.85 for sad/fearful, × 0.8 for angry/disgusted/contemptuous |

A frame counts as **attentive** when its score is ≥ 0.6.

## Quick start

### 1. Run the API and dashboard

With Docker (API + PostgreSQL):

```bash
docker compose up --build
```

Or locally with SQLite:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
uvicorn edusense.api.main:app --reload
```

Open http://localhost:8000 for the dashboard, or http://localhost:8000/docs for the interactive API docs.

### 2. Start a session from your webcam

```bash
./scripts/download_models.sh          # FER+ emotion model, ~34 MB (optional)
edusense-agent --name "DSA revision" --preview
```

Use `--no-emotion` to skip the emotion model, and `--fps` to change the sampling rate (default 2).

### No webcam? Load demo data

```bash
python scripts/seed_demo.py           # a simulated 20-minute lecture
```

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/sessions` | Start a session |
| `GET` | `/api/sessions` | List sessions with sample counts |
| `GET` | `/api/sessions/{id}` | Session details |
| `POST` | `/api/sessions/{id}/samples` | Send a batch of frame signals (max 500 per request) |
| `POST` | `/api/sessions/{id}/end` | End a session; later samples are rejected with `409` |
| `GET` | `/api/sessions/{id}/summary` | Average engagement, attention rate, face presence, emotion breakdown |
| `GET` | `/api/sessions/{id}/timeline?bucket_seconds=10` | Engagement over time in fixed buckets |
| `GET` | `/health` | Health check |

Example batch:

```json
{
  "samples": [
    {"ts": "2026-01-01T10:00:00Z", "face_detected": true, "eyes_visible": true,
     "head_offset": 0.12, "emotion": "neutral", "emotion_confidence": 0.83}
  ]
}
```

## Configuration

| Variable | Default | |
|---|---|---|
| `EDUSENSE_DATABASE_URL` | `sqlite:///./edusense.db` | Any SQLAlchemy URL, e.g. `postgresql+psycopg://user:pass@host/db` |
| `EDUSENSE_API_KEY` | unset | When set, write endpoints need the header `X-API-Key: <value>` |
| `EDUSENSE_MAX_BATCH_SIZE` | `500` | Maximum samples per request |

## Development

```bash
pip install -e ".[dev]"
pytest                    # 37 tests: scoring, API, agent client, vision
ruff check . && ruff format --check .
```

CI runs lint and tests on Python 3.11–3.13, runs the API tests again on a real PostgreSQL,
and builds and smoke-tests the Docker image.

## Project layout

```
src/edusense/
  scoring.py          engagement score (shared by API and tests)
  vision/analyzer.py  face, eye and head-offset detection
  vision/emotion.py   FER+ emotion classifier (ONNX via OpenCV DNN)
  agent/client.py     batching HTTP client with retries
  agent/run.py        webcam CLI (edusense-agent)
  api/                FastAPI app, models, analytics, static dashboard
tests/                pytest suite
scripts/              model download, demo data
```

## Limitations and roadmap

- The score is a heuristic, not a validated measure of attention. Treat it as a signal, not a grade.
- Haar cascades struggle with poor lighting and strong side angles. Planned: switch to a DNN face detector (YuNet) with landmark-based head pose.
- Planned: WebSocket push instead of polling, Alembic migrations, multi-student class view, per-session CSV export.

## License

MIT © Aayusha Batra. The FER+ model is downloaded separately and is covered by its own license.
