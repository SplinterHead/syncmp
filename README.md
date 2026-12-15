# SyncMP

A self-hosted, privacy-first video synchronization and multi-angle playback engine designed for multi-perspective sessions (e.g., Minecraft SMP series like *3rd Life*, *Last Life*, *Double Life*, *Secret Life*). 

The orchestrator ingests edited perspective captures (local files or YouTube downloads), detects camera cuts, extracts hard ground-truth timestamps via OCR (chat, advancements, and death notifications), establishes a forward-flowing causal timeline via an N-perspective global anchor graph, and streams synchronized HLS feeds (fMP4 byte-range) to an adaptive matrix UI.

---

## Architecture Overview

```
                      ┌────────────────────────────────────────┐
                      │    Ingestion Engine (Local / YouTube)  │
                      └────────────────────────────────────────┘
                                           │
                                           ▼
                      ┌────────────────────────────────────────┐
                      │   Sequential GPU Celery Pipeline       │
                      │   (Concurrency=1, Explicit VRAM Purge) │
                      │                                        │
                      │  1. FFmpeg Audio Extraction (16kHz WAV)│
                      │  2. faster-whisper STT                 │
                      │  3. PySceneDetect (Adaptive Cuts)      │
                      │  4. EasyOCR (Bottom-Left Chat Window)  │
                      └────────────────────────────────────────┘
                                           │
                                           ▼
                      ┌────────────────────────────────────────┐
                      │     Multi-Perspective Sync Engine      │
                      │                                        │
                      │  • Semantic Event Parsing & Player ID  │
                      │  • Monotonic DP Anchor Filtering       │
                      │  • Global Clock Synthesis (max delta)  │
                      │  • Per-Scene Placement & Gap Parking   │
                      └────────────────────────────────────────┘
                                           │
                                           ▼
                      ┌────────────────────────────────────────┐
                      │        Responsive Matrix UI            │
                      │                                        │
                      │  • Dynamic CSS Aspect-Ratio Grid       │
                      │  • Global Master Timeline Controller   │
                      │  • Multi-Segment HLS Stream Sync       │
                      │  • Inactive Cut Parking (Grayscale)    │
                      │  • Audio Group Isolation               │
                      └────────────────────────────────────────┘
```

- **Frontend:** React 18, Vite, TypeScript, TailwindCSS, `hls.js`, Lucide icons.
- **Backend:** Python 3.11+, FastAPI, Redis (Pub/Sub + Celery Broker), PySceneDetect, EasyOCR, faster-whisper, yt-dlp.
- **Storage:** Streaming disk ingestion to `data/uploads/`, slicing HLS assets (`.m3u8` / `.ts`) to `data/hls/`.
- **Deployment:** Multi-arch Docker Swarm (supporting Apple Silicon `videotoolbox` in dev and Nvidia CUDA `nvenc` in production).

---

## Key Features & Subsystems

### 1. Ingestion Engine
- **Chunked File Streaming**: Non-buffering chunked uploads (1MB buffer) via `aiofiles` directly to disk, avoiding memory pressure on multi-gigabyte footage.
- **YouTube Downloader**: Ingestion via `yt-dlp` extracting best available video/audio streams, creator metadata, and thumbnails (`POST /api/youtube/download`).
- **Path Traversal Sandboxing**: Rigid sanitization of `relative_path` attributes for nested folder hierarchies.

### 2. Sequential GPU Pipeline (6GB VRAM Constraint)
- **Celery Concurrency**: Restricted strictly to `worker_concurrency=1` and `prefetch_multiplier=1` to guarantee sequential GPU task execution.
- **Explicit Memory Deallocation**: Models (`faster-whisper`, `EasyOCR`) are dynamically instantiated and explicitly purged (`torch.cuda.empty_cache()` / MPS garbage collection) between stages.
- **Granular Real-Time SSE**: Custom progress events published over Redis Pub/Sub and broadcasted to clients via FastAPI Server-Sent Events (`GET /api/events` and `GET /api/sessions/{session_id}/events`).

### 3. Scene Cut Detection
- **PySceneDetect AdaptiveDetector**: Tuned specifically for Minecraft Let's Plays to differentiate genuine video cuts and edits from high-motion camera flicks, TNT explosions, and portal transitions.
- Each cut interval is stored with `scene_id`, `src_start`, `src_end`, and `duration_seconds`. OCR events are linked to their respective scene cut.

### 4. Semantic OCR Disambiguation & Sync Engine
- **Player-First Semantic Parsing**: Classifies events into `advancement`, `chat`, `death`, and `join_leave`. Ensures that player names must match across perspectives. Different players receiving the same advancement (e.g. `Stone Age`) are never conflated.
- **Causal Monotonic Alignment**: $O(N^2)$ dynamic programming extracts the optimal strictly forward-flowing sequence of anchors, guaranteeing that scenes never run backwards.
- **Elapsed Time Synthesis**: Real-world time between anchors is computed as $\Delta T = \max(\Delta t_A, \Delta t_B)$, resolving independent creator jump cuts.
- **Cut Boundary Parking**: Scenes without anchors play contiguously at 1.0x. When an unanchored block concludes before the global timeline reaches the next anchor, the perspective pauses on the first frame of the next cut with `filter: grayscale(100%);` until the global timeline catches up.
- For complete technical and mathematical details, see [docs/SYNC_ENGINE.md](file:///Users/lewis.england/Code/Personal/life-watcher/docs/SYNC_ENGINE.md).

### 5. Matrix Playback & Audio Isolation
- **Dynamic Viewport Grid**: Automatically calculates optimal column/row aspect ratio to maximize viewport real estate for arbitrary numbers of videos.
- **Master Scrubber**: Synchronizes multiple HLS video elements to a unified master clock.
- **Audio Group Isolation**: Click-and-drag selection box to isolate specific perspectives while muting non-selected streams.
- **OCR Inspector Modal**: Interactive inspection of all detected chat messages, advancements, and cross-creator matching confidence.

---

## REST API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/api/uploads` | `GET` | List all uploaded videos and storage stats. |
| `/api/uploads` | `POST` | Chunked file upload endpoint. |
| `/api/youtube/download` | `POST` | Download video from YouTube URL via `yt-dlp`. |
| `/api/pipeline/process/{file_id}` | `POST` | Dispatch sequential analysis pipeline. |
| `/api/events` | `GET` | Global SSE stream for active pipeline progress. |
| `/api/sessions/{session_id}/events` | `GET` | Session-specific SSE progress stream. |
| `/api/sync/manifest` | `GET` | Returns global duration, video segments, and anchor counts. |
| `/api/sync/timeline` | `GET` | Returns globally aligned multiplayer event entries. |
| `/api/sync/ocr/{file_id}` | `GET` | Returns OCR extraction results and matched anchors. |
| `/api/sync/scenes/{file_id}` | `GET` | Returns detected scene intervals for a video. |
| `/api/sync/compute` | `POST` | Force re-computation of the global synchronization manifest. |

---

## Development & Local Testing

### Prerequisites
- Node.js 18+ and npm
- Python 3.11+
- Virtual environment at `.venv`
- `ffmpeg` and `ffprobe` installed on host

### Make Commands

```bash
# Display help and target commands
make help

# --- Infrastructure Containers (Redis) ---
make infra-up
make infra-down

# --- Full Containerized Stack ---
make stack-up
make stack-down

# --- Local Host Development ---
# Start FastAPI (port 8000) and React/Vite (port 5173):
make dev

# Start local Celery sequential GPU worker:
make worker

# Run unit and integration test suite (45 tests):
make test
```

---

## Production Deployment (Docker Swarm)

Targeted for a Docker Swarm worker equipped with an Nvidia RTX 2060 (6GB VRAM):

```bash
# Apple Silicon Development (VideoToolbox hardware acceleration):
make up-mac

# Production Nvidia CUDA (RTX 2060 with NVENC):
make up-cuda

# Swarm Lifecycle:
make swarm-deploy
make swarm-stop
```
