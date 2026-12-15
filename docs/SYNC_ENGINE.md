# Multi-Perspective Synchronization Engine (Sync Engine)

## 1. Overview & Problem Definition

In multiplayer gaming sessions—specifically Minecraft SMP series like *3rd Life*, *Last Life*, *Double Life*, and *Secret Life*—multiple creators record the same live event simultaneously. However, creators do not publish raw unedited recordings:
1. **Independent Cuts & Pacing**: Each creator edits out minutes of footage (gathering materials, traveling, quiet moments) independently.
2. **Jump Cuts & Time Dilation**: Between two shared multiplayer events (e.g., chat messages or death announcements), Creator A might retain 120 seconds of footage while Creator B cut theirs down to 30 seconds.
3. **Common Boilerplate Text**: Minecraft advancements (e.g., `<Player> has made the advancement [Stone Age]`) share ~80% of identical text across different players and different achievements, easily causing false-positive cross-video alignments if not disambiguated by player name.

The **SyncMP Engine** solves this by establishing a **shared, causal, monotonic global timeline** across all perspectives without requiring manual timecodes or shared recording clocks.

---

## 2. Architecture & Data Flow

```
Raw Videos (.mp4 / YouTube)
       │
       ▼
┌───────────────────────────────────────┐
│        FFmpeg Audio Extraction        │ ──► 16kHz mono uncompressed WAV
└───────────────────────────────────────┘
       │
       ▼
┌───────────────────────────────────────┐
│          faster-whisper STT           │ ──► Dialogue segments (word timestamps)
└───────────────────────────────────────┘
       │
       ▼
┌───────────────────────────────────────┐
│     PySceneDetect (Adaptive)          │ ──► Visual cuts: [src_start, src_end]
└───────────────────────────────────────┘
       │
       ▼
┌───────────────────────────────────────┐
│ RapidOCR / EasyOCR (HSV-Gated Crop)   │ ──► OCRTextEvent [timestamp, text, scene_id]
└───────────────────────────────────────┘
       │
       ▼
┌───────────────────────────────────────┐
│   Semantic Event Parsing & Deduping   │ ──► Player + Event Kind + Payload
└───────────────────────────────────────┘
       │
       ▼
┌───────────────────────────────────────┐
│  Causal Monotonic DP Anchor Extraction│ ──► Filtered sequence of verified anchors
└───────────────────────────────────────┘
       │
       ▼
┌───────────────────────────────────────┐
│  Global Clock Synthesis (max delta)   │ ──► Real-world global timeline Tg
└───────────────────────────────────────┘
       │
       ▼
┌───────────────────────────────────────┐
│   Per-Scene Placement & Gap Parking   │ ──► sync_manifest.json + global_timeline.json
└───────────────────────────────────────┘
       │
       ▼
┌───────────────────────────────────────┐
│      HLS VideoCard State Machine      │ ──► Active: 1.0x play / Gap: Grayscale park
└───────────────────────────────────────┘
```

---

## 2.1 Fast HSV Mask Gating, RapidOCR Engine & Preprocessing

Minecraft chat text uses fixed high-saturation, high-luminance HUD colors (`§a` green `#55FF55`, `§e` yellow `#FFFF55`, `§d` purple `#FF55FF`) on semi-transparent dark chat boxes. To prevent running neural OCR over empty gameplay frames where world foliage shifts raw grayscale brightness:

1. **Tuned Chat Crop & Native 1× Scale**: FFmpeg crops the bottom-left chat quadrant (`x=0.0, y=0.52, w=0.52, h=0.38`) in `bgr24` above the hotbar/hearts, running at native `1.0×` scale (`ocr_upscale_factor=1.0`) to avoid quadratic pixel inflation.
2. **HSV Color Mask Gate & XOR Diffing**: OpenCV evaluates high-saturation Minecraft announcement hues (`H ∈ [48,72]` green, `[22,38]` yellow, `[142,158]` purple). Frames below `ocr_color_gate_min_pixels` (`35`) are discarded in `<0.3 ms`, and static lingering chat lines are skipped unless `mask ^ prev_mask >= ocr_mask_diff_min_pixels` (`30`). When `ocr_color_gate_enabled=False`, it falls back to a bright-text luminance gate (`gray >= 195`).
3. **RapidOCR (PP-OCRv4 ONNX) + EasyOCR Fallback**: `ocr_engine="auto"` selects `rapidocr-onnxruntime` (`use_cls=False` for horizontal HUD lines) over color BGR crops for ~10×–25× faster CPU execution inside Linux containers, falling back cleanly to `easyocr` with CLAHE/Otsu binarization (`preprocess_chat_frame_for_ocr`) if unavailable.

---

## 3. Semantic Event Parsing & Disambiguation

Multiplayer broadcast lines in Minecraft are parsed into a structured tuple:
`_parse_minecraft_event(raw: str, norm: str) -> (event_kind, player_name, payload)`

### Event Categories

1. **Advancement / Challenge / Goal**:
   - Regex: `^(.*?)(?:has|\s+has)\s*(?:made|nade)?\s*the\s*(advan[a-z0-9]*|challen[a-z0-9]*|goal)\s*\[?([^\]\n\r]*)\]?`
   - Handles OCR concatenations (e.g. `Renthedoghas nade the advancement`).
   - Extracts:
     - `player_name`: `Renthedog`
     - `payload`: `Stone Age` (brackets stripped, trailing truncated brackets tolerated).
2. **Chat Message**:
   - Regex: `^[<{\[\(]([a-zA-Z0-9_]{2,20})[>}\]\):\s]\s*(.*)$` and `^([a-zA-Z0-9_]{2,20})[:>]\s*(.*)$`
   - Tolerates OCR variations for brackets (`<`, `{`, `[`, `(`).
   - Extracts:
     - `player_name`: `SolidarityGaming`
     - `payload`: `clean chat yeah`
3. **Death Messages**:
   - Regex: `^(.*?)\s+((?:was\s+(?:slain|shot|blo[a-z0-9]*|pricked|killed|pushed|knocked)|fe[l1iI|]{2}\s+from|drowned|burned|walked\s+into|hit\s+the\s+ground|tried\s+to\s+swim|died|starved|suffocated|withered|experienced).*)`
   - Tolerates OCR digit/letter substitutions (e.g., `fe11 from` for `fell from`, `bloun up` for `blown up`).
   - Extracts victim `player_name` and death cause `payload`.
4. **Join / Leave**:
   - Regex: `^(.*?)\s+(joined|left)\s+the\s+game`
   - Disallows matching a `left` event with a `joined` event.

### Player Identity Invariant
Every multiplayer event starts with the actor/victim's name:
- If both events yield an identified player, the players **must match** ($\ge 0.65$ similarity).
- Mismatched players (e.g., `Renthedog` vs. `Tango`) result in immediate `0.0` similarity.
- For advancements, both the player identity **and** the advancement title must independently match.

---

## 4. Causal Monotonic Dynamic Programming

Given candidate anchor pairs between Video A and Video B:

$$\text{Candidate}_i = (t_{A, i}, t_{B, i}, W_i)$$

where $W_i = \text{similarity}_i \times \text{weight}_{A, i} \times \text{weight}_{B, i}$.

### Monotonicity Principle
Real time moves forward in all recordings. Even if Creator A or Creator B executed jump cuts, neither camera recorded the future before the past. Therefore, any valid chain of anchors must satisfy:

$$t_{A, j} \ge t_{A, i} - 1.5\text{s} \quad \text{and} \quad t_{B, j} \ge t_{B, i} - 1.5\text{s}$$

We solve for the optimal chain using Dynamic Programming in $O(N^2)$:

$$\text{DP}[i] = W_i + \max_{\substack{k < i \\ t_{A, i} \ge t_{A, k} - 1.5 \\ t_{B, i} \ge t_{B, k} - 1.5}} \text{DP}[k]$$

Distant reuse of identical OCR text ($|t_{A, i} - t_{A, k}| > 10\text{s}$ while $|t_{B, i} - t_{B, k}| < 3\text{s}$) is pruned to prevent false lingering matches.

---

## 5. Global Anchor Graph Optimization (N-Video Graph)

Rather than choosing an arbitrary "primary reference track" (which drops alignments between secondary videos that the reference creator was not present for), the sync engine models multi-video alignment as an **N-Perspective Global Anchor Graph**:

1. **Canonical Event Clustering via DSU**:
   Observations across all pairwise chains $(v_a, v_b)$ are clustered using Disjoint Set Union (Union-Find) with a temporal tolerance of $\pm 1.5\text{s}$ and verified player/event identity.
2. **Causal DAG Generation**:
   For any two clusters $C_i$ and $C_j$, let $S = \text{Obs}(C_i) \cap \text{Obs}(C_j)$ be the videos that witnessed both events. If $\text{all}(t_{v, i} < t_{v, j} \text{ for } v \in S)$, a directed edge $C_i \to C_j$ is created with minimum real-world elapsed time:
   $$w(i, j) = \max_{v \in S} (t_{v, j} - t_{v, i})$$
3. **Global Timestamp Assignment via DAG DP**:
   Global timestamps $T(C_k)$ are assigned via topological order:
   $$T(C_k) = \max_{C_p \to C_k} (T(C_p) + w(p, k))$$
4. **Target Distribution**:
   Every participating video $v \in \text{Obs}(C_k)$ receives target $(t_{v, k}, T(C_k))$. Transitive alignment (e.g. $A \leftrightarrow B \leftrightarrow C$ where $A$ and $C$ share no direct anchors) is fully resolved without loss of precision.

---

## 6. Zero-Copy Byte-Range fMP4 / Low-Footprint HLS

Media delivery uses HTTP Live Streaming (HLS) with fragmented MP4 (`fMP4`) single-file byte-range playlists:

1. **Zero-Copy Stream Remuxing**:
   If an uploaded video is already encoded in H.264 video with AAC audio within target bounds, FFmpeg bypasses video re-encoding entirely (`-c:v copy`), executing in sub-second time with 0% VRAM usage.
2. **Single-File Media Fragments (`playlist.m4s`)**:
   Instead of writing hundreds of small `.ts` files to disk (which causes inode exhaustion and high SSD wear), FFmpeg writes a single continuous fragmented MP4 (`playlist.m4s`) alongside `playlist.m3u8` using:
   `-hls_segment_type fmp4 -hls_flags single_file`
3. **Byte-Range Delivery (RFC 7233)**:
   The backend serves `.m4s` fragments via Starlette `FileResponse` with `Accept-Ranges: bytes`, supporting standard HTTP 206 Partial Content queries from `hls.js`.
4. **Intermediate Audio WAV Cleanup**:
   Intermediate uncompressed 16kHz WAV files (`audio_16k.wav`) are purged upon pipeline completion (`settings.hls_cleanup_wav_after_pipeline=True`), freeing ~500MB of storage per video.

---

## 6. Per-Scene Placement & Cut Parking

Each video consists of scenes $S_0, S_1, \dots, S_{K-1}$ resolved via `PySceneDetect`.

1. **Target Start**: For each anchored scene $S_j$ containing anchor at $t_{local}$:
   $$T_{target}(S_j) = T_g(\text{anchor}) - (t_{local} - S_j.src\_start)$$
2. **Pre-Anchor Contiguity**: Scenes prior to the first anchor play contiguously ending at $T_{target}(S_{first})$.
3. **Inter-Anchor Gaps**: Between anchored scenes $S_a$ and $S_b$:
   - Unanchored scenes $S_{a+1} \dots S_{b-1}$ play contiguously from $S_a.g\_end$.
   - Let $T_{cur}$ be the end time of $S_{b-1}$.
   - $S_b$ starts at $g\_start = \max(T_{cur}, T_{target}(S_b))$.
   - If $T_{target}(S_b) > T_{cur}$, a pause gap $[T_{cur}, T_{target}(S_b)]$ exists.
4. **Post-Anchor Contiguity**: Remaining scenes after the last anchor play contiguously to video end.
5. **Timeline Shift**: If $\min(g\_start) < 0$, all scenes across all videos shift by $-\min(g\_start)$ so the global timeline begins at $T = 0.0\text{s}$.
6. **Master Duration**: Set to $\max(g\_end)$ across all placed scene segments.

---

## 7. Frontend Playback State Machine (`VideoCard.tsx`)

Each video card evaluates its state based on `masterTime`:

- **In Active Scene** ($s.global\_start \le masterTime \le s.global\_end$):
  - Local target: $t = s.src\_start + (masterTime - s.global\_start)$
  - Seeks if drift $> 0.4\text{s}$, plays at 1.0x.
  - Normal full-color video rendering (`filter: none`).
- **In Gap / Waiting for Global Time** ($masterTime < nextSegment.global\_start$):
  - Parks player at $nextSegment.src\_start$ (first frame of the next cut).
  - Pauses the video element.
  - Applies CSS filter: `filter: grayscale(100%); opacity: 0.75;`.
  - Displays countdown overlay: `Inactive • Next cut in Xs`.
- **Pre-Video / Post-Video**:
  - Parks at $0.0$ or $duration$, paused in `grayscale(100%)`.

---

## 8. REST API Contracts

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/sync/manifest` | Returns `SyncManifest`: global duration, video segments, and anchor count. |
| `GET` | `/api/sync/timeline` | Returns `GlobalTimeline`: 100% disambiguated shared multiplayer events. |
| `GET` | `/api/sync/ocr/{file_id}` | Returns raw & deduped OCR events plus anchors for a specific video. |
| `GET` | `/api/sync/scenes/{file_id}` | Returns `PySceneDetect` scene intervals for a specific video. |
| `POST` | `/api/sync/compute` | Force re-computation of the global sync manifest and timeline. |

