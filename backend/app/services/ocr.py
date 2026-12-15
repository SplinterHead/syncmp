import json
import logging
import re
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
import cv2
from pydantic import BaseModel, Field

from backend.app.config import settings
from backend.app.services.hardware import ensure_cuda_shared_libs_loaded, resolve_gpu_target
from backend.app.services.hls import probe_hls_source
from backend.app.services.scene_detect import SceneInterval, find_scene_for_timestamp, load_scenes_result
from backend.tasks.base import purge_gpu_memory

logger = logging.getLogger(__name__)

_IGNORED_CHAT_LABELS = {"score", "time", "fps", "xyz", "colour", "color", "durability", "minecraft"}
_NON_PLAYER_FIRST_WORDS = _IGNORED_CHAT_LABELS | {
    "you", "your", "the", "this", "that", "they", "their", "them", "we", "our",
    "he", "she", "it", "its", "was", "has", "had", "have", "when", "if", "for",
    "and", "but", "not", "all", "no", "my", "an", "so", "too", "someone",
    "everyone", "nobody", "nothing", "something", "crafting", "inventory",
}

_ADV_PHRASE_TEMPLATES = (
    "hasmadetheadvancement",
    "madetheadvancement",
    "hasmadeaadvancement",
    "hascompletedthechallenge",
    "completedthechallenge",
    "hasreachedthegoal",
    "reachedthegoal",
)
_DEATH_PHRASE_TEMPLATES = (
    "was slain by",
    "was blown up",
    "blown up by",
    "was shot by",
    "was killed",
    "was pricked",
    "was pushed",
    "was knocked",
    "fell from",
    "hit the ground",
    "tried to swim",
    "walked into",
    "went up in flames",
    "burned to death",
    "drowned",
    "starved",
    "suffocated",
    "withered",
    "experienced",
    "died",
)
_HOMOGLYPH_TRANS = str.maketrans({"0": "o", "1": "l", "9": "g"})


def _phrase_compact(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower().translate(_HOMOGLYPH_TRANS))


def _fuzzy_match_advancement(text: str) -> tuple[str | None, str] | None:
    """Structurally isolate <player>, fuzzily match the advancement boilerplate, and preserve payload."""
    adv_pat = (
        r"^(.*?)\s*has\s*(?:made|nade|completed|reached)?\s*(?:the|a|t[a-z]*)?\s*"
        r"[a-z]*?(advan[a-z0-9]*|challen[a-z0-9]*|goal)\s*\[?([^\]\n\r]*)\]?"
    )
    m = re.search(adv_pat, text, re.IGNORECASE)
    if m:
        p = re.sub(r"^[<{\[\(]", "", m.group(1).strip())
        p = re.sub(r"\s+[a-zA-Z:]$", "", p).strip()
        raw_adv = re.sub(r"^[tcfl\|\(\{]{1,2}\[", "", m.group(3).strip())
        adv = re.sub(r"[\[\]]", "", raw_adv).strip()
        adv = re.sub(r"^C(?=[A-Z0-9])", "", adv)
        adv = re.sub(r"[^a-zA-Z0-9\s'\-!]+$", "", adv).strip()
        return (p.lower() if len(p) >= 2 and p.lower() not in _NON_PLAYER_FIRST_WORDS else None), adv.lower()

    # Fallback: fuzzy boilerplate matching between player prefix and optional [advancement] payload
    tokens = text.strip().split()
    if len(tokens) < 3:
        return None
    raw_player = re.sub(r"^[<{\[\(]|[>}\)\]:]+$", "", tokens[0])
    if not re.match(r"^[A-Za-z0-9_]{2,20}$", raw_player) or raw_player.lower() in _NON_PLAYER_FIRST_WORDS:
        return None

    phrase_start = 2 if len(tokens) >= 4 and len(tokens[1].strip(":")) == 1 else 1
    best: tuple[float, int, str] | None = None
    for end_idx in range(phrase_start + 2, min(len(tokens), phrase_start + 4) + 1):
        span_words = tokens[phrase_start:end_idx]
        last_word = span_words[-1]
        inline_payload = ""
        if "[" in last_word:
            head, tail = last_word.split("[", 1)
            span_words = span_words[:-1] + ([head] if head else [])
            inline_payload = tail
        verb_norm = _phrase_compact(span_words[0])
        if max(SequenceMatcher(None, verb_norm, v).ratio() for v in ("has", "made", "nade", "completed", "reached")) < 0.65:
            continue
        compact_span = _phrase_compact("".join(span_words))
        if len(compact_span) < 12:
            continue
        score = max(SequenceMatcher(None, compact_span, tmpl).ratio() for tmpl in _ADV_PHRASE_TEMPLATES)
        if score >= 0.72 and (best is None or score > best[0]):
            best = (score, end_idx, inline_payload)

    if best is None:
        return None
    _, end_idx, inline_payload = best
    rest_words = ([inline_payload] if inline_payload else []) + tokens[end_idx:]
    raw_adv = re.sub(r"^[tcfl\|\(\{]{1,2}\[", "", " ".join(rest_words).strip())
    adv = re.sub(r"[\[\]]", "", raw_adv).strip()
    adv = re.sub(r"^C(?=[A-Z0-9])", "", adv)
    adv = re.sub(r"[^a-zA-Z0-9\s'\-!]+$", "", adv).strip()
    return raw_player.lower(), adv.lower()


def _fuzzy_match_join_leave(text: str) -> tuple[str | None, str] | None:
    tokens = text.strip().split()
    if len(tokens) < 4:
        return None
    raw_player = re.sub(r"^[<{\[\(]|[>}\)\]]+$", "", tokens[0])
    if not re.match(r"^[A-Za-z0-9_]{2,20}$", raw_player) or raw_player.lower() in _NON_PLAYER_FIRST_WORDS:
        return None
    act = _phrase_compact(tokens[1])
    prep = _phrase_compact(tokens[2])
    noun = _phrase_compact(tokens[3])
    if SequenceMatcher(None, prep, "the").ratio() < 0.65 or SequenceMatcher(None, noun, "game").ratio() < 0.72:
        return None
    if SequenceMatcher(None, act, "joined").ratio() >= 0.72:
        return raw_player.lower(), "joined"
    if SequenceMatcher(None, act, "left").ratio() >= 0.75:
        return raw_player.lower(), "left"
    return None


def _fuzzy_match_death(text: str) -> tuple[str | None, str] | None:
    death_pat = (
        r"^(.*?)\s+((?:was\s+(?:slain|shot|blo[a-z0-9]*|pricked|killed|pushed|knocked)|"
        r"fe[l1iI|]{2}\s+from|drowned|burned|walked\s+into|hit\s+the\s+ground|"
        r"tried\s+to\s+swim|died|starved|suffocated|withered|experienced).*)"
    )
    m = re.search(death_pat, text, re.IGNORECASE)
    if m:
        p = re.sub(r"^[<{\[\(]", "", m.group(1).strip()).lower()
        if len(p) >= 2 and p not in _NON_PLAYER_FIRST_WORDS:
            return p, m.group(2).strip().lower()

    tokens = text.strip().split()
    if len(tokens) < 2:
        return None
    raw_player = re.sub(r"^[<{\[\(]|[>}\)\]]+$", "", tokens[0])
    if not re.match(r"^[A-Za-z0-9_]{2,20}$", raw_player) or raw_player.lower() in _NON_PLAYER_FIRST_WORDS:
        return None
    rest_tokens = tokens[1:]
    for n_words in range(1, min(4, len(rest_tokens)) + 1):
        prefix = " ".join(t.lower().translate(_HOMOGLYPH_TRANS) for t in rest_tokens[:n_words])
        prefix = re.sub(r"[^a-z\s]", "", prefix).strip()
        if not prefix:
            continue
        min_thresh = 0.85 if n_words == 1 else 0.76
        if max(SequenceMatcher(None, prefix, tmpl).ratio() for tmpl in _DEATH_PHRASE_TEMPLATES) >= min_thresh:
            return raw_player.lower(), " ".join(rest_tokens).strip().lower()
    return None


def parse_minecraft_event(raw: str, norm: str = "") -> tuple[str, str | None, str]:
    """
    Parse a Minecraft chat, advancement, death, or join/leave event using structural slots
    for player/payload identity and fuzzy boilerplate matching across OCR phrase corruptions.
    Returns: (event_kind, player_name, payload)
    """
    text = (raw or norm).strip()
    norm_text = (norm or raw).strip()
    if not text or is_non_anchor_tooltip(text):
        return "other", None, norm_text.lower()

    # 1. Advancement / Challenge / Goal
    adv_res = _fuzzy_match_advancement(text)
    if adv_res is None and norm_text and norm_text != text:
        adv_res = _fuzzy_match_advancement(norm_text)
    if adv_res is not None:
        return "advancement", adv_res[0], adv_res[1]

    # 2. Join / Leave
    jl_res = _fuzzy_match_join_leave(text)
    if jl_res is None and norm_text and norm_text != text:
        jl_res = _fuzzy_match_join_leave(norm_text)
    if jl_res is not None:
        return "join_leave", jl_res[0], jl_res[1]

    # 3. Delimited Chat: <Player> msg, [Rank] Player » msg, Player >> msg, Player: msg
    m = re.search(r"^(?:\[[^\]]{1,16}\]\s+)?[<{\(]([a-zA-Z0-9_]{2,20})[>}\)]\s*:?\s*(.*)$", text)
    if not m:
        m = re.search(r"^(?:\[[^\]]{1,16}\]\s+)?([a-zA-Z0-9_]{2,20})\s*(?:>>|[»>:]\s*)\s*(.*)$", text)
    if not m:
        m = re.search(r"^\[([a-zA-Z0-9_]{2,20})\][:\s]\s*(.*)$", text)
    if m:
        p = m.group(1).strip().lower()
        if p not in _IGNORED_CHAT_LABELS:
            return "chat", p, m.group(2).strip().lower()

    # 4. Death message
    death_res = _fuzzy_match_death(text)
    if death_res is None and norm_text and norm_text != text:
        death_res = _fuzzy_match_death(norm_text)
    if death_res is not None:
        return "death", death_res[0], death_res[1]

    return "other", None, norm_text.lower()

_NON_ANCHOR_TOOLTIP_RE = re.compile(
    r"(?:"
    r"\b[wh]hen\s+on\s+(?:head|body|legs|feet)\b|"
    r"\b[wh]hen\s+in\s+(?:main|off)\s*hand\b|"
    r"\battack\s*(?:damage|speed)\b|"
    r"\bminecraft:|"
    r"\bcolou?r\s*:|"
    r"\bdurability\s*:|"
    r"\+\s*\d+\s*[a-z]*rmo[uv]?r"
    r")",
    re.IGNORECASE,
)

_DELIMITED_CHAT_START_RE = re.compile(
    r"^(?:\[[^\]]{1,16}\]\s*)?[<{\[\(]?[A-Za-z0-9_]{2,20}[>}\]\)]?\s*(?:[:>»]|>>)\s*\S"
)


class OCRTextEvent(BaseModel):
    timestamp_seconds: float
    text: str
    normalized_text: str
    confidence: float = Field(ge=0.0, le=1.0)
    is_anchor_candidate: bool = False
    is_cut_boundary_lingering: bool = False
    scene_id: str | None = None
    scene_relative_seconds: float | None = None


class OCRExtractionResult(BaseModel):
    video_id: str
    input_video_path: str
    output_json_path: str
    duration_seconds: float
    frames_sampled: int
    frames_ocr_processed: int
    total_events: int
    events: list[OCRTextEvent] = Field(default_factory=list)


def normalize_ocr_text(raw_text: str) -> str:
    """Normalize extracted chat/event text for cross-video fuzzy matching."""
    cleaned = re.sub(r"[^a-z0-9 ]+", " ", raw_text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def is_non_anchor_tooltip(text: str) -> bool:
    """Return True when text is a local client item/inventory tooltip rather than shared chat."""
    return bool(text and _NON_ANCHOR_TOOLTIP_RE.search(text))


def is_anchor_candidate(text: str) -> bool:
    """Identify shared multiplayer events (chat lines, deaths, joins, advancements)."""
    stripped = text.strip()
    if not stripped or is_non_anchor_tooltip(stripped):
        return False
    kind, player, _ = parse_minecraft_event(stripped)
    if kind in ("advancement", "join_leave", "death"):
        return player is not None
    if kind == "chat":
        return len(stripped) >= 10
    return bool(_DELIMITED_CHAT_START_RE.match(stripped)) and len(stripped) >= 10


def _compute_crop_rect(
    width: int,
    height: int,
    crop_x_ratio: float,
    crop_y_ratio: float,
    crop_w_ratio: float,
    crop_h_ratio: float,
) -> tuple[int, int, int, int]:
    """Compute even pixel crop bounds (w, h, x, y) inside the source frame."""
    safe_w = max(64, width)
    safe_h = max(64, height)

    crop_w = max(64, min(safe_w, int(safe_w * crop_w_ratio) & ~1))
    crop_h = max(64, min(safe_h, int(safe_h * crop_h_ratio) & ~1))
    crop_x = max(0, min(safe_w - crop_w, int(safe_w * crop_x_ratio) & ~1))
    crop_y = max(0, min(safe_h - crop_h, int(safe_h * crop_y_ratio) & ~1))
    return crop_w, crop_h, crop_x, crop_y


def _build_easyocr_reader(
    model_dir: Path,
    use_gpu: bool = True,
    gpu_device_index: int = 0,
) -> Any:
    """Instantiate EasyOCR reader honoring gpu_enabled and targeting cuda:{gpu_device_index}."""
    import easyocr  # Lazy import so non-OCR endpoints stay fast

    gpu_arg: bool | str = False
    if use_gpu:
        try:
            import torch

            if torch.cuda.is_available():
                if hasattr(torch.cuda, "device_count") and 0 <= gpu_device_index < torch.cuda.device_count():
                    torch.cuda.set_device(gpu_device_index)
                gpu_arg = f"cuda:{gpu_device_index}"
        except ImportError:
            pass

    model_dir.mkdir(parents=True, exist_ok=True)
    return easyocr.Reader(
        ["en"],
        gpu=gpu_arg,
        model_storage_directory=str(model_dir),
        download_enabled=True,
        verbose=False,
    )


def _bind_rapidocr_cuda_device(reader: Any, gpu_device_index: int) -> None:
    """Bind ONNX Runtime CUDAExecutionProvider on RapidOCR sub-sessions to gpu_device_index."""
    for comp_name in ("text_det", "text_rec", "text_cls"):
        comp = getattr(reader, comp_name, None)
        infer = getattr(comp, "infer", None)
        session = getattr(infer, "session", None)
        if session is None or not hasattr(session, "set_providers"):
            continue
        try:
            active_providers = session.get_providers()
        except Exception:
            active_providers = []
        if "CUDAExecutionProvider" not in active_providers:
            continue
        try:
            session.set_providers(
                ["CUDAExecutionProvider", "CPUExecutionProvider"],
                [{"device_id": str(gpu_device_index)}, {}],
            )
        except Exception as exc:
            logger.debug("Could not rebind RapidOCR %s session to GPU %d: %s", comp_name, gpu_device_index, exc)


def _build_rapidocr_reader(
    use_gpu: bool = True,
    gpu_device_index: int = 0,
) -> Any:
    """Instantiate RapidOCR (PP-OCRv4 on ONNX Runtime) honoring GPU enablement and device index."""
    from rapidocr_onnxruntime import RapidOCR

    use_cuda = False
    if use_gpu:
        try:
            import onnxruntime as ort

            use_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
            if use_cuda:
                ensure_cuda_shared_libs_loaded()
        except ImportError:
            pass

    reader = RapidOCR(
        use_cls=False,
        det_limit_type="max",
        det_limit_side_len=1280,
        det_use_cuda=use_cuda,
        rec_use_cuda=use_cuda,
    )
    if use_cuda:
        _bind_rapidocr_cuda_device(reader, gpu_device_index)
    return reader


def _build_ocr_runner(
    preferred_engine: str,
    model_dir: Path,
    use_gpu: bool = True,
    gpu_device_index: int = 0,
) -> tuple[str, Any]:
    """Select RapidOCR (primary fast ONNX engine) with clean fallback to EasyOCR."""
    mode = (preferred_engine or "auto").strip().lower()
    if mode == "easyocr":
        return "easyocr", _build_easyocr_reader(
            model_dir,
            use_gpu=use_gpu,
            gpu_device_index=gpu_device_index,
        )

    try:
        return "rapidocr", _build_rapidocr_reader(
            use_gpu=use_gpu,
            gpu_device_index=gpu_device_index,
        )
    except Exception as exc:
        if mode == "rapidocr":
            raise
        logger.warning("RapidOCR unavailable (%s); falling back to EasyOCR.", exc)
        return "easyocr", _build_easyocr_reader(
            model_dir,
            use_gpu=use_gpu,
            gpu_device_index=gpu_device_index,
        )


def _is_crafting_overlay_dimmed(v_or_gray: np.ndarray) -> bool:
    """Detect Minecraft GUI overlay dimming by sampling the left gameplay/chat margin."""
    if v_or_gray is None or v_or_gray.size == 0:
        return False
    left_w = max(32, v_or_gray.shape[1] // 4)
    left_band = v_or_gray[:, :left_w]
    return float(np.median(left_band)) <= 50.0 and float(np.percentile(left_band, 90)) <= 95.0


def compute_chat_color_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Return boolean mask of Minecraft announcement/chat hues (green, yellow, purple).

    Matches high-luminance HUD colors (§a green, §e yellow, §d purple) as well as their
    duller, overlay-dimmed counterparts when a crafting table/inventory screen is open,
    without matching outdoor green terrain.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return np.zeros((0, 0), dtype=bool)

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    green = (h >= 48) & (h <= 72) & (s >= 130) & (v >= 190)
    yellow = (h >= 22) & (h <= 38) & (s >= 130) & (v >= 195)
    purple = (h >= 142) & (h <= 158) & (s >= 150) & (v >= 200)
    bright = green | yellow | purple

    if not _is_crafting_overlay_dimmed(v):
        return bright

    # Under Minecraft's dark GUI vignette, hue stays invariant and R/G/B dominance remains symmetric
    b_ch, g_ch, r_ch = cv2.split(frame_bgr.astype(np.int16))
    muted_green = (
        (h >= 54)
        & (h <= 66)
        & (s >= 42)
        & (v >= 50)
        & (v < 190)
        & (np.abs(r_ch - b_ch) <= 16)
        & ((g_ch - np.maximum(r_ch, b_ch)) >= 10)
    )
    muted_yellow = (
        (h >= 25)
        & (h <= 35)
        & (s >= 50)
        & (v >= 55)
        & (v < 195)
        & (np.abs(r_ch - g_ch) <= 18)
        & ((np.minimum(r_ch, g_ch) - b_ch) >= 14)
    )
    muted_purple = (
        (h >= 144)
        & (h <= 156)
        & (s >= 50)
        & (v >= 55)
        & (v < 200)
        & (np.abs(r_ch - b_ch) <= 18)
        & ((np.minimum(r_ch, b_ch) - g_ch) >= 14)
    )

    eroded_v = cv2.erode(v, np.ones((5, 5), np.uint8))
    gx = np.abs(cv2.Sobel(v, cv2.CV_16S, 1, 0, ksize=3))
    muted = (muted_green | muted_yellow | muted_purple) & (eroded_v <= 55) & (gx >= 12)
    return bright | muted


def compute_bright_text_mask(gray_frame: np.ndarray) -> np.ndarray:
    """Return boolean mask of bright foreground pixels for non-color-gated HUDs."""
    if gray_frame is None or gray_frame.size == 0:
        return np.zeros((0, 0), dtype=bool)
    return gray_frame >= 195


def compute_chat_shadow_glyph_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Detect series-agnostic Minecraft glyph strokes via the universal 4:1 +s px drop-shadow.

    Works on pure white (§f) chat/deaths, red/aqua/gold team names (§c/§b/§6), and custom
    modded hex chat plugins without matching smooth snow, sky, or foliage.
    """
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.shape[0] < 8 or frame_bgr.shape[1] < 24:
        return np.zeros(frame_bgr.shape[:2] if frame_bgr is not None else (0, 0), dtype=bool)

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2].astype(np.int16)
    dimmed = _is_crafting_overlay_dimmed(hsv[:, :, 2])
    v_min = 48 if dimmed else 170
    grad_min = 12 if dimmed else 24
    shadow_v_max = 42 if dimmed else 120
    shadow_diff_min = 16 if dimmed else 40

    gx = np.abs(cv2.Sobel(hsv[:, :, 2], cv2.CV_16S, 1, 0, ksize=3))

    sh_raw = np.zeros_like(v, dtype=bool)
    v_src = v[:-2, :-2]
    s_src = s[:-2, :-2]
    gx_src = gx[:-2, :-2]

    for d in (1, 2):
        h_s, w_s = v_src.shape
        v_dst = v[d : d + h_s, d : d + w_s]
        s_dst = s[d : d + h_s, d : d + w_s]
        cand = (
            (v_src >= v_min)
            & (gx_src >= grad_min)
            & (v_dst <= (v_src * 0.55))
            & (v_dst <= shadow_v_max)
            & ((v_src - v_dst) >= shadow_diff_min)
        )
        # Neutral white/gray text must cast a darker low-chroma shadow (rejects bright cyan sky edges)
        neutral_ok = (s_src > 45) | (s_dst <= 95)
        sh_raw[:-2, :-2] |= cand & neutral_ok

    if int(np.count_nonzero(sh_raw)) < 12:
        return np.zeros_like(v, dtype=bool)

    # Gate to left-anchored chat bands so stray gameplay contrast corners drop out
    dil = cv2.dilate((sh_raw.astype(np.uint8) * 255), np.ones((3, 13), np.uint8), iterations=1)
    left_w = max(24, int(frame_bgr.shape[1] * 0.35))
    min_left = max(8, int(frame_bgr.shape[1] * 0.035))
    min_row = max(12, int(frame_bgr.shape[1] * 0.05))
    row_ok = (np.count_nonzero(dil[:, :left_w], axis=1) >= min_left) & (np.count_nonzero(dil, axis=1) >= min_row)
    return sh_raw & row_ok[:, None]


def compute_chat_projection_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Detect candidate chat text pixels (Minecraft §-colors, shadow-paired white/hex strokes)."""
    if frame_bgr is None or frame_bgr.size == 0:
        return np.zeros((0, 0), dtype=bool)

    color_mask = compute_chat_color_mask(frame_bgr)
    shadow_mask = compute_chat_shadow_glyph_mask(frame_bgr)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    grad_x = np.abs(cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3))
    dimmed = _is_crafting_overlay_dimmed(gray)
    gray_thresh = 60 if dimmed else 180
    grad_thresh = 14 if dimmed else 32
    bright_stroke_mask = (gray >= gray_thresh) & (grad_x >= grad_thresh)
    return color_mask | shadow_mask | bright_stroke_mask


def _active_left_anchored_rows(
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Dilate stroke mask horizontally and identify rows starting in the left chat margin."""
    ch, cw = mask.shape[:2]
    kx = max(9, int(cw * 0.025) | 1)
    ky = max(3, int(ch * 0.015) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
    dilated = cv2.dilate((mask.astype(np.uint8) * 255), kernel, iterations=1)

    row_counts = np.count_nonzero(dilated, axis=1)
    left_zone_w = max(24, int(cw * 0.35))
    left_counts = np.count_nonzero(dilated[:, :left_zone_w], axis=1)

    min_row_px = max(6, int(cw * 0.015))
    min_left_px = max(4, int(cw * 0.006))
    active_rows = (row_counts >= min_row_px) & (left_counts >= min_left_px)
    return active_rows, dilated


def _compute_search_envelope(width: int, height: int) -> tuple[int, int, int, int]:
    """Compute bounded bottom-left HUD search rectangle covering UI scales without center/hotbar bleed."""
    search_x = 0.0
    search_y = min(settings.ocr_crop_y, 0.42)
    search_w = min(0.52, max(settings.ocr_crop_w, 0.50))
    search_h = min(0.932 - search_y, max(settings.ocr_crop_h, 0.51))
    return _compute_crop_rect(width, height, search_x, search_y, search_w, search_h)


def detect_ui_chat_bounds_from_frames(
    frames_bgr: list[np.ndarray],
    frame_width: int,
    frame_height: int,
    search_rect: tuple[int, int, int, int],
) -> tuple[int, int, int, int] | None:
    """Run horizontal/vertical projection over scout frames to snap to creator UI scale."""
    sw, sh, sx, sy = search_rect
    if not frames_bgr or sw < 64 or sh < 64:
        return None

    acc_rows = np.zeros(sh, dtype=np.int32)
    acc_cols = np.zeros(sw, dtype=np.int32)
    active_frames = 0

    for frame in frames_bgr:
        if frame is None or frame.shape[0] != sh or frame.shape[1] != sw:
            continue
        chat_mask = compute_chat_color_mask(frame) | compute_chat_shadow_glyph_mask(frame)
        # Prefer frames carrying Minecraft chat hues or drop-shadow glyphs
        if int(np.count_nonzero(chat_mask)) >= 25:
            stroke_mask = chat_mask | compute_chat_projection_mask(frame)
        else:
            continue
        active_rows, dilated = _active_left_anchored_rows(stroke_mask)
        if not np.any(active_rows):
            continue
        active_frames += 1
        acc_rows += active_rows.astype(np.int32)
        acc_cols += (np.count_nonzero(dilated[active_rows, :], axis=0) > 0).astype(np.int32)

    if active_frames == 0:
        return None

    min_hits = 1 if active_frames <= 2 else max(2, (active_frames + 2) // 3)
    y_idxs = np.where(acc_rows >= min_hits)[0]
    x_idxs = np.where(acc_cols >= 1)[0]
    if y_idxs.size == 0 or x_idxs.size == 0:
        return None

    # Minecraft chat is bottom-anchored and grows upward: keep the bottom boundary intact so
    # sparse upper HUD/F3 scout hits never crop out single-line bottom announcements.
    top_headroom = max(48, int(sh * 0.25))
    right_pad = max(36, int(sw * 0.10))

    y0_rel = max(0, min(int(sh * 0.15), int(y_idxs.min()) - top_headroom))
    y1_rel = sh
    x1_rel = min(sw, max(int(sw * 0.50), int(x_idxs.max()) + 1 + right_pad))

    crop_w = max(64, min(frame_width - sx, x1_rel) & ~1)
    crop_h = max(64, min(frame_height - (sy + y0_rel), y1_rel - y0_rel) & ~1)
    crop_x = max(0, sx & ~1)
    crop_y = max(0, min(frame_height - crop_h, (sy + y0_rel) & ~1))
    return crop_w, crop_h, crop_x, crop_y


def estimate_chat_glyph_height(frames_bgr: list[np.ndarray]) -> float:
    """Estimate median rendered glyph row height (in pixels) across active chat frames."""
    heights: list[int] = []
    for frame in frames_bgr:
        if frame is None or frame.size == 0 or frame.shape[0] < 12 or frame.shape[1] < 32:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gx = np.abs(cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3))
        dimmed = _is_crafting_overlay_dimmed(gray)
        fg = (gray >= (60 if dimmed else 170)) & (gx >= (14 if dimmed else 28))
        # Dilate horizontally only (1x9) so individual row heights stay unblurred vertically
        h_ink = cv2.dilate((fg.astype(np.uint8) * 255), np.ones((1, 9), np.uint8), iterations=1)
        left_w = max(24, int(frame.shape[1] * 0.35))
        active = (np.count_nonzero(h_ink, axis=1) >= 14) & (np.count_nonzero(h_ink[:, :left_w], axis=1) >= 6)
        run = 0
        for val in active:
            if val:
                run += 1
            elif run:
                if 6 <= run <= 28:
                    heights.append(run)
                run = 0
        if run and 6 <= run <= 28:
            heights.append(run)

    return float(np.median(heights)) if heights else 0.0


def resolve_ocr_upscale_factor(
    configured: float | str | None,
    glyph_height: float | None = None,
) -> tuple[float, int]:
    """Resolve effective upscale factor (target ~22px glyph height when 'auto') and shadow stride."""
    stride = max(1, min(3, round(glyph_height / 9.0))) if glyph_height and glyph_height > 0 else 2
    if isinstance(configured, str):
        mode = configured.strip().lower()
        if mode == "auto":
            if glyph_height and glyph_height > 0:
                factor = float(np.clip(22.0 / glyph_height, 1.0, 2.5))
                return (1.0 if factor <= 1.15 else round(factor, 2)), stride
            return 1.5, stride
        try:
            configured = float(mode)
        except ValueError:
            return 1.5, stride

    val = float(configured) if configured is not None else 1.0
    return max(1.0, val), stride


def _sample_scout_chat_frames(
    video_path: Path,
    duration_seconds: float,
    search_rect: tuple[int, int, int, int],
    num_samples: int = 24,
) -> list[np.ndarray]:
    if duration_seconds < 4.0:
        return []
    sw, sh, sx, sy = search_rect
    n = max(6, min(num_samples, int(duration_seconds // 15) + 6))
    start_t = 1.0
    end_t = max(start_t + 0.5, duration_seconds - 1.0)
    timestamps = np.linspace(start_t, end_t, num=n)

    frame_bytes = sw * sh * 3
    sampled_frames: list[np.ndarray] = []

    for ts in timestamps:
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{float(ts):.2f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            f"crop={sw}:{sh}:{sx}:{sy}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=5, check=False)
            if proc.returncode == 0 and len(proc.stdout) == frame_bytes:
                arr = np.frombuffer(proc.stdout, dtype=np.uint8).reshape((sh, sw, 3))
                sampled_frames.append(arr)
        except Exception:
            continue
    return sampled_frames


def calibrate_ui_chat_region(
    video_path: Path,
    width: int,
    height: int,
    duration_seconds: float,
    search_rect: tuple[int, int, int, int],
    num_samples: int = 24,
) -> tuple[int, int, int, int]:
    """Sample sparse frames across the video to dynamically snap crop bounds to UI scale."""
    fallback_rect = _compute_crop_rect(
        width,
        height,
        settings.ocr_crop_x,
        settings.ocr_crop_y,
        settings.ocr_crop_w,
        settings.ocr_crop_h,
    )
    if duration_seconds < 4.0 or width < 128 or height < 128:
        return fallback_rect

    sampled_frames = _sample_scout_chat_frames(
        video_path=video_path,
        duration_seconds=duration_seconds,
        search_rect=search_rect,
        num_samples=num_samples,
    )
    snapped = detect_ui_chat_bounds_from_frames(
        frames_bgr=sampled_frames,
        frame_width=width,
        frame_height=height,
        search_rect=search_rect,
    )
    return snapped if snapped is not None else fallback_rect


def snap_active_chat_region(
    frame_bgr: np.ndarray,
    pad_x: int | None = None,
    pad_y: int | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Snap a tight padded sub-rectangle around all active chat lines (including multiline wraps)."""
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr, (0, 0, 0, 0)

    ch, cw = frame_bgr.shape[:2]
    if ch <= 96 or cw <= 160:
        return frame_bgr, (0, 0, cw, ch)

    stroke_mask = compute_chat_projection_mask(frame_bgr)
    active_rows, dilated = _active_left_anchored_rows(stroke_mask)
    y_idxs = np.where(active_rows)[0]
    if y_idxs.size == 0:
        return frame_bgr, (0, 0, cw, ch)

    y_min = int(y_idxs.min())
    y_max = int(y_idxs.max())
    col_proj = np.count_nonzero(dilated[y_min : y_max + 1, :], axis=0)
    x_idxs = np.where(col_proj > 0)[0]
    if x_idxs.size == 0:
        return frame_bgr, (0, 0, cw, ch)

    px = pad_x if pad_x is not None else max(36, int(cw * 0.08))
    py = pad_y if pad_y is not None else max(24, int(ch * 0.08))

    sx0 = 0  # Preserve left-most player brackets (< / [)
    sx1 = min(cw, max(max(120, int(cw * 0.35)), int(x_idxs.max()) + 1 + px))
    sy0 = max(0, y_min - py)
    sy1 = min(ch, y_max + 1 + py)

    # Maintain sufficient vertical context height around wrapped multiline rows
    min_sh = min(ch, max(120, int(ch * 0.28)))
    if (sy1 - sy0) < min_sh:
        need = min_sh - (sy1 - sy0)
        sy0 = max(0, sy0 - need // 2)
        sy1 = min(ch, sy0 + min_sh)
        sy0 = max(0, sy1 - min_sh)

    return frame_bgr[sy0:sy1, sx0:sx1], (sx0, sy0, sx1 - sx0, sy1 - sy0)


def strip_minecraft_drop_shadow(frame_bgr: np.ndarray, stride: int = 2) -> np.ndarray:
    """Attenuate dark +s px Minecraft bitmap drop shadows without eroding 4-connected glyph strokes."""
    if (
        frame_bgr is None
        or frame_bgr.size == 0
        or stride < 1
        or frame_bgr.shape[0] <= stride
        or frame_bgr.shape[1] <= stride
    ):
        return frame_bgr

    v = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32)
    dimmed = _is_crafting_overlay_dimmed(v.astype(np.uint8))
    fg_min = 50.0 if dimmed else 175.0
    sh_max = 35.0 if dimmed else 70.0

    fg = v >= fg_min
    sh = np.zeros_like(fg)
    sh[stride:, stride:] = (
        fg[:-stride, :-stride]
        & (v[stride:, stride:] <= 0.35 * v[:-stride, :-stride])
        & (v[stride:, stride:] <= sh_max)
    )
    fg_nbr = cv2.dilate(fg.astype(np.uint8), np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)) > 0
    sh &= ~fg_nbr
    if not np.any(sh):
        return frame_bgr

    out = frame_bgr.copy()
    out[sh] = np.clip(frame_bgr[sh].astype(np.int16) + 28, 0, 95).astype(np.uint8)
    return out


def _resize_crisp_ocr(frame: np.ndarray, upscale_factor: float) -> np.ndarray:
    if upscale_factor <= 1.0:
        return frame
    interp = (
        cv2.INTER_NEAREST
        if abs(upscale_factor - round(upscale_factor)) <= 0.08
        else cv2.INTER_LANCZOS4
    )
    return cv2.resize(
        np.ascontiguousarray(frame),
        (0, 0),
        fx=upscale_factor,
        fy=upscale_factor,
        interpolation=interp,
    )


def _prepare_ocr_input(
    frame_bgr: np.ndarray,
    engine_kind: str,
    upscale_factor: float,
    clahe_clip_limit: float,
    enable_binarization: bool,
    shadow_stride: int = 2,
) -> np.ndarray:
    """Prepare cropped BGR frame for RapidOCR (color) or EasyOCR (grayscale CLAHE)."""
    if engine_kind == "rapidocr":
        if enable_binarization:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            return preprocess_chat_frame_for_ocr(
                gray,
                upscale_factor=upscale_factor,
                clahe_clip_limit=clahe_clip_limit,
                enable_binarization=True,
            )
        prepared = strip_minecraft_drop_shadow(frame_bgr, stride=shadow_stride)
        gray = cv2.cvtColor(prepared, cv2.COLOR_BGR2GRAY)
        if _is_crafting_overlay_dimmed(gray):
            prepared = cv2.convertScaleAbs(prepared, alpha=2.2, beta=0)
        return _resize_crisp_ocr(prepared, upscale_factor)

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return preprocess_chat_frame_for_ocr(
        gray,
        upscale_factor=upscale_factor,
        clahe_clip_limit=clahe_clip_limit,
        enable_binarization=enable_binarization,
    )


def _recognize_frame(reader: Any, engine_kind: str, proc_frame: np.ndarray) -> list[Any]:
    """Run the active OCR engine and normalize output to (bbox, text, conf) items."""
    if engine_kind == "rapidocr":
        result, _ = reader(proc_frame, use_det=True, use_cls=False, use_rec=True)
        return list(result or [])
    return list(reader.readtext(proc_frame, detail=1, paragraph=False) or [])


def preprocess_chat_frame_for_ocr(
    frame: np.ndarray,
    upscale_factor: float = 1.5,
    clahe_clip_limit: float = 3.0,
    enable_binarization: bool = True,
) -> np.ndarray:
    """Apply contrast-adaptive CLAHE enhancement, Otsu binarization blending, and bicubic upscaling.

    Optimized for Minecraft bitmap/pixel fonts on translucent HUD backgrounds:
    1. Local CLAHE contrast equalization (tileGridSize 8x8) separates font strokes from terrain.
    2. Otsu thresholding creates high-contrast foreground mask.
    3. Morphological opening eliminates single-pixel compression artifacts.
    4. Soft blending preserves anti-aliased gradient edges for CRAFT text detector.
    5. Bicubic upscaling expands 8-12px glyphs to >=15px for higher character recognition.
    """
    if frame is None or frame.size == 0:
        return frame

    # 1. CLAHE local contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(8, 8))
    enhanced = clahe.apply(frame)

    if not enable_binarization:
        processed = enhanced
    else:
        # 2. Otsu thresholding to segment high-luminance chat strokes
        _, otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Ensure text is bright foreground (if background was bright snow/sky, invert)
        if float(np.mean(otsu == 255)) > 0.60:
            otsu = cv2.bitwise_not(otsu)

        # 3. Morphological opening to prune single-pixel noise
        kernel = np.ones((2, 2), np.uint8)
        cleaned = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel)

        # 4. Soft blend (65% enhanced grayscale + 35% binarized text mask)
        processed = cv2.addWeighted(enhanced, 0.65, cleaned, 0.35, 0)

    # 5. Upscale small bitmap glyphs using crisp bitmap interpolation
    return _resize_crisp_ocr(processed, upscale_factor)


@dataclass
class _OCRRow:
    y_min: float
    y_max: float
    y_center: float
    height: float
    x_left: float
    text: str
    conf: float


_NEW_MESSAGE_PREFIX_RE = re.compile(
    r"^(?:\[[^\]]{1,16}\]\s*)?(?:[<{\(][A-Za-z0-9_]{2,20}[>}\):\s]?|[A-Za-z0-9_]{2,20}(?:\s*(?:[:>»]|>>)\s+|\s+has\s*(?:made|nade|completed|reached)\s*))"
)
_BRACKET_SPEAKER_RE = re.compile(r"^\[[A-Za-z0-9_]{2,20}\][:\s»]+.")
_STANDALONE_ANNOUNCE_RE = re.compile(
    r"(?:\b(?:joined|left)\s+the\s+(?:game|9ame|9ane|g[a-z]{2}e)\b|"
    r"(?:\bhas|\s*has)\s*(?:made|nade|completed|reached)\s*(?:the|a|t[a-z]*)?\s*[a-z]*(?:advan|challen|goal)|"
    r"^[A-Za-z0-9_]{2,20}\s+(?:was\s+(?:slain|shot|blo\w+|killed|pricked)|fe[l1]{2}\s+from|drowned|burned|died|starved|suffocated))",
    re.IGNORECASE,
)
_WRAPPABLE_PREV_RE = re.compile(
    r"(?:^[<{\[\(]?[A-Za-z0-9_]{2,20}[>}\]:»]|"
    r"\bhas\s*(?:made|nade|completed|reached)\b|"
    r"\b(?:advancement|challenge|goal|was\s+slain|was\s+blown|was\s+shot|fell\s+from|tried\s+to)\b)",
    re.IGNORECASE,
)

_MERGED_ANNOUNCEMENT_SPLIT_RE = re.compile(
    r"(?<=\])\s+(?=(?:\[[^\]]{1,16}\]\s*)?(?:[<{\(][A-Za-z0-9_]{2,20}[>}\)]|[A-Za-z0-9_]{2,20}\s*(?:has\s*(?:made|nade|completed|reached)\s*|[:>»]|>>|\s+(?:joined|left)\s+the\s+|\s+(?:was\s+(?:slain|shot|blo\w+|killed)|fe[l1]{2}\s+from))))",
    re.IGNORECASE,
)


def split_merged_announcements(text: str) -> list[str]:
    """Split a line that accidentally concatenated two separate advancement/chat lines."""
    stripped = (text or "").strip()
    if not stripped:
        return []
    parts = [p.strip() for p in _MERGED_ANNOUNCEMENT_SPLIT_RE.split(stripped) if p and p.strip()]
    return parts if parts else [stripped]
_TRAILING_INCOMPLETE_RE = re.compile(
    r"(?:\b(?:the|a|an|by|of|to|in|at|on|for|from|with|and|or|is|are|advancement|challenge|goal)|[,:\-\[])$",
    re.IGNORECASE,
)


def _is_open_advancement(text: str) -> bool:
    low = text.lower()
    return (
        any(k in low for k in ("advancement", "challenge", "goal", "made the", "nade the", "completed the", "reached the"))
        and "]" not in text
    )


def _should_merge_multiline_row(
    prev: _OCRRow,
    curr: _OCRRow,
    merged_line_count: int,
) -> bool:
    """Return True when `curr` is a wrapped continuation of the message in `prev`."""
    if merged_line_count >= 3:
        return False

    ref_h = max(prev.height, curr.height, 6.0)
    dy_center = curr.y_center - prev.y_center
    v_gap = curr.y_min - prev.y_max
    if dy_center <= 0 or dy_center > ref_h * 2.4 or v_gap > ref_h * 1.25:
        return False

    # Prevent far-right HUD overlays from attaching to left-aligned chat rows
    if curr.x_left > prev.x_left + max(60.0, ref_h * 4.0):
        return False

    curr_txt = curr.text.strip()
    if not curr_txt:
        return False

    if _NEW_MESSAGE_PREFIX_RE.match(curr_txt) or _STANDALONE_ANNOUNCE_RE.search(curr_txt):
        return False

    prev_open_adv = _is_open_advancement(prev.text)
    if curr_txt.startswith("[") and not prev_open_adv:
        if _BRACKET_SPEAKER_RE.match(curr_txt) or not any(
            k in prev.text.lower() for k in ("advancement", "challenge", "goal", "made", "nade", "completed", "reached")
        ):
            return False

    return bool(
        prev_open_adv
        or _WRAPPABLE_PREV_RE.search(prev.text)
        or _TRAILING_INCOMPLETE_RE.search(prev.text.strip())
    )


def _group_ocr_detections(
    detections: list[Any],
    min_confidence: float = 0.25,
    y_threshold: float | None = None,
    merge_multiline: bool = True,
) -> list[tuple[str, float]]:
    """Group OCR boxes into horizontal rows (by glyph height) and stitch wrapped multiline messages."""
    boxes: list[tuple[float, float, float, float, float, float, str, float]] = []
    for item in detections:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        bbox, text, conf = item[0], str(item[1]).strip(), float(item[2])
        if not text or conf < min_confidence:
            continue
        ys = [float(pt[1]) for pt in bbox]
        xs = [float(pt[0]) for pt in bbox]
        y_min = min(ys) if ys else 0.0
        y_max = max(ys) if ys else 0.0
        y_center = 0.5 * (y_min + y_max)
        box_h = max(4.0, y_max - y_min)
        x_left = min(xs) if xs else 0.0
        x_right = max(xs) if xs else x_left
        boxes.append((y_center, x_left, x_right, y_min, y_max, box_h, text, conf))

    if not boxes:
        return []

    boxes.sort(key=lambda r: (r[0], r[1]))
    rows: list[_OCRRow] = []

    def _emit_chunk(chunk: list[tuple[float, float, float, float, float, str, float]]) -> _OCRRow:
        line_text = " ".join(p[5] for p in chunk).strip()
        avg_conf = sum(p[6] for p in chunk) / len(chunk)
        r_ymin = min(p[2] for p in chunk)
        r_ymax = max(p[3] for p in chunk)
        r_h = max(4.0, r_ymax - r_ymin)
        return _OCRRow(
            y_min=r_ymin,
            y_max=r_ymax,
            y_center=0.5 * (r_ymin + r_ymax),
            height=r_h,
            x_left=chunk[0][0],
            text=line_text,
            conf=avg_conf,
        )

    def _flush_row(parts: list[tuple[float, float, float, float, float, str, float]]) -> None:
        """Split disconnected horizontal HUD tooltips on the same Y band from chat lines."""
        parts.sort(key=lambda p: p[0])
        chunk: list[tuple[float, float, float, float, float, str, float]] = [parts[0]]
        cur_right = parts[0][1]
        for p in parts[1:]:
            gap = p[0] - cur_right
            ref_h = max(chunk[-1][4], p[4], 6.0)
            if gap > max(40.0, 2.5 * ref_h):
                rows.append(_emit_chunk(chunk))
                chunk = [p]
                cur_right = p[1]
            else:
                chunk.append(p)
                cur_right = max(cur_right, p[1])
        rows.append(_emit_chunk(chunk))

    cur_y = boxes[0][0]
    cur_h = boxes[0][5]
    cur_parts: list[tuple[float, float, float, float, float, str, float]] = [
        (boxes[0][1], boxes[0][2], boxes[0][3], boxes[0][4], boxes[0][5], boxes[0][6], boxes[0][7])
    ]

    for y_center, x_left, x_right, y_min, y_max, box_h, text, conf in boxes[1:]:
        row_tol = y_threshold if y_threshold is not None else max(3.5, 0.52 * min(cur_h, box_h))
        if abs(y_center - cur_y) <= row_tol:
            cur_parts.append((x_left, x_right, y_min, y_max, box_h, text, conf))
            cur_h = max(cur_h, box_h)
        else:
            _flush_row(cur_parts)
            cur_y = y_center
            cur_h = box_h
            cur_parts = [(x_left, x_right, y_min, y_max, box_h, text, conf)]

    _flush_row(cur_parts)

    if not merge_multiline or len(rows) <= 1:
        return [(row.text, row.conf) for row in rows]

    merged: list[tuple[_OCRRow, int, float]] = [(rows[0], 1, rows[0].conf)]
    for nxt in rows[1:]:
        prev_row, line_cnt, conf_sum = merged[-1]
        if _should_merge_multiline_row(prev_row, nxt, line_cnt):
            new_text = f"{prev_row.text} {nxt.text}".strip()
            new_cnt = line_cnt + 1
            new_conf_sum = conf_sum + nxt.conf
            merged[-1] = (
                _OCRRow(
                    y_min=prev_row.y_min,
                    y_max=nxt.y_max,
                    y_center=0.5 * (prev_row.y_min + nxt.y_max),
                    height=nxt.height,
                    x_left=min(prev_row.x_left, nxt.x_left),
                    text=new_text,
                    conf=new_conf_sum / new_cnt,
                ),
                new_cnt,
                new_conf_sum,
            )
        else:
            merged.append((nxt, 1, nxt.conf))

    return [(row.text, row.conf) for row, _, _ in merged]


def _evaluate_frame_gate(
    frame_bgr: np.ndarray,
    prev_mask: np.ndarray | None,
    color_gate_enabled: bool,
    color_min_pixels: int,
    bright_min_pixels: int,
    mask_diff_min_pixels: int,
) -> tuple[bool, np.ndarray | None]:
    """Gate frames via Minecraft hues + 4:1 drop-shadow glyph strokes (or bright-text) and XOR diffing."""
    if color_gate_enabled:
        mask = compute_chat_color_mask(frame_bgr) | compute_chat_shadow_glyph_mask(frame_bgr)
        min_active = color_min_pixels
    else:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        mask = compute_bright_text_mask(gray)
        min_active = bright_min_pixels

    if int(np.count_nonzero(mask)) < min_active:
        return False, None

    if prev_mask is None or int(np.count_nonzero(mask ^ prev_mask)) >= mask_diff_min_pixels:
        return True, mask

    return False, prev_mask


def _strip_ocr_bracket_noise(text: str) -> str:
    raw = re.sub(r"^[tcfl\|\(\{]{1,2}\[", "", text.strip())
    raw = re.sub(r"[\[\]]", "", raw).strip()
    raw = re.sub(r"^C(?=[A-Z0-9])", "", raw)
    return re.sub(r"[^a-z0-9]", "", raw.lower())


def _ocr_events_similar(a: OCRTextEvent, b: OCRTextEvent) -> bool:
    """Return True when two OCR detections represent the same lingering chat/HUD message."""
    na, nb = a.normalized_text, b.normalized_text
    if na == nb:
        return True

    ka, pa, ya = parse_minecraft_event(a.text, a.normalized_text)
    kb, pb, yb = parse_minecraft_event(b.text, b.normalized_text)
    if ka == "advancement" and kb == "advancement" and pa and pb:
        if SequenceMatcher(None, pa, pb).ratio() < 0.72:
            return False
        xa = _strip_ocr_bracket_noise(ya)
        xb = _strip_ocr_bracket_noise(yb)
        if not xa or not xb:
            return True
        if SequenceMatcher(None, xa, xb).ratio() >= 0.72:
            return True
        shorter, longer = (xa, xb) if len(xa) <= len(xb) else (xb, xa)
        return len(shorter) >= 4 and (
            longer.startswith(shorter[:4])
            or (len(shorter) >= 5 and shorter[1:5] in longer[:6])
        )

    if ka == "chat" and kb == "chat" and pa and pb:
        if SequenceMatcher(None, pa, pb).ratio() < 0.72:
            return False
        ba, bb = normalize_ocr_text(ya), normalize_ocr_text(yb)
        if not ba or not bb:
            return ba == bb
        return SequenceMatcher(None, ba, bb).ratio() >= 0.75

    if SequenceMatcher(None, na, nb).ratio() >= 0.78:
        return True

    ta = {t for t in na.split() if len(t) >= 2}
    tb = {t for t in nb.split() if len(t) >= 2}
    if len(ta) >= 2 and len(tb) >= 2:
        overlap = len(ta & tb) / min(len(ta), len(tb))
        if overlap >= 0.75 and SequenceMatcher(None, na, nb).ratio() >= 0.68:
            return True
    return False


def _select_consensus_event(variants: list[OCRTextEvent]) -> OCRTextEvent:
    """Combine lingering variants into a single consensus OCRTextEvent at the earliest timestamp."""
    first = variants[0]
    if len(variants) == 1:
        return first

    def _score_candidate(cand: OCRTextEvent) -> float:
        centrality = sum(
            v.confidence * SequenceMatcher(None, cand.normalized_text, v.normalized_text).ratio()
            for v in variants
        )
        t = cand.text
        anchor_bonus = 0.25 if is_anchor_candidate(t) else 0.0
        delim_bonus = 0.20 if (("[" in t and "]" in t) or ("<" in t and ">" in t)) else 0.0
        len_bonus = 0.004 * min(len(cand.normalized_text), 80)
        return centrality + anchor_bonus + delim_bonus + len_bonus

    best = max(variants, key=_score_candidate)
    best_words = best.text.split()
    same_len = [v for v in variants if len(v.text.split()) == len(best_words)]

    if len(same_len) >= 2 and best_words:
        voted_words: list[str] = []
        for idx, ref_tok in enumerate(best_words):
            scores: dict[str, float] = {}
            for v in same_len:
                tok = v.text.split()[idx]
                if SequenceMatcher(None, tok.lower(), ref_tok.lower()).ratio() < 0.60:
                    continue
                clean_bonus = 0.06 if "." not in tok else 0.0
                bracket_bonus = 0.04 if any(ch in tok for ch in "<>[]") else 0.0
                scores[tok] = scores.get(tok, 0.0) + v.confidence + clean_bonus + bracket_bonus
            voted_words.append(max(scores, key=scores.__getitem__) if scores else ref_tok)
        consensus_text = " ".join(voted_words).strip()
    else:
        consensus_text = best.text

    norm = normalize_ocr_text(consensus_text) or best.normalized_text
    return OCRTextEvent(
        timestamp_seconds=first.timestamp_seconds,
        text=consensus_text,
        normalized_text=norm,
        confidence=round(min(1.0, max(v.confidence for v in variants)), 3),
        is_anchor_candidate=any(v.is_anchor_candidate for v in variants) or is_anchor_candidate(consensus_text),
        is_cut_boundary_lingering=all(v.is_cut_boundary_lingering for v in variants),
        scene_id=first.scene_id,
        scene_relative_seconds=first.scene_relative_seconds,
    )


def consolidate_ocr_events(
    events: list[OCRTextEvent],
    cooldown_seconds: float = 9.0,
    history_window_seconds: float = 300.0,
    burst_threshold: int = 4,
) -> list[OCRTextEvent]:
    """Apply per-message cooldown, 300s T-key open-chat scrollback filtering, and consensus voting."""
    filtered = [e for e in events if sum(ch.isalpha() for ch in e.normalized_text) >= 3]
    if not filtered or cooldown_seconds <= 0:
        return filtered

    ordered = sorted(filtered, key=lambda e: e.timestamp_seconds)

    # Suppress T-key / scrollback dumps where >= burst_threshold lines appear together (<= 1.0s)
    # and match events already seen within history_window_seconds (default 300s).
    burst_groups: list[list[OCRTextEvent]] = []
    for ev in ordered:
        if not burst_groups or (ev.timestamp_seconds - burst_groups[-1][0].timestamp_seconds) > 1.0:
            burst_groups.append([ev])
        else:
            burst_groups[-1].append(ev)

    seen_history: list[OCRTextEvent] = []
    debursted: list[OCRTextEvent] = []
    for grp in burst_groups:
        anchor_like = [e for e in grp if e.is_anchor_candidate]
        is_open_chat_burst = len(anchor_like) >= burst_threshold
        is_single_frame_burst = (
            is_open_chat_burst
            and (anchor_like[-1].timestamp_seconds - anchor_like[0].timestamp_seconds) <= 0.15
        )
        t_grp = grp[-1].timestamp_seconds
        seen_history = [h for h in seen_history if (t_grp - h.timestamp_seconds) <= history_window_seconds]

        last_unseen_anchor_id: int | None = None
        if is_single_frame_burst:
            for ev in anchor_like:
                if not any(_ocr_events_similar(ev, prev) for prev in seen_history):
                    last_unseen_anchor_id = id(ev)

        for ev in grp:
            t = ev.timestamp_seconds
            if is_open_chat_burst and ev.is_anchor_candidate:
                if any(_ocr_events_similar(ev, prev) for prev in seen_history):
                    continue
                if is_single_frame_burst and id(ev) != last_unseen_anchor_id:
                    continue
            debursted.append(ev)
            if ev.is_anchor_candidate:
                seen_history.append(ev)

    clusters: list[list[OCRTextEvent]] = []
    active: list[list[OCRTextEvent]] = []

    for ev in debursted:
        t = ev.timestamp_seconds
        active = [c for c in active if (t - c[0].timestamp_seconds) <= cooldown_seconds]

        matched_cluster: list[OCRTextEvent] | None = None
        for cluster in reversed(active):
            if _ocr_events_similar(ev, cluster[0]) or _ocr_events_similar(ev, cluster[-1]):
                matched_cluster = cluster
                break

        if matched_cluster is not None:
            matched_cluster.append(ev)
        else:
            new_cluster = [ev]
            clusters.append(new_cluster)
            active.append(new_cluster)

    return [_select_consensus_event(c) for c in clusters]


def refine_event_arrival_timestamps(
    video_path: Path,
    crop_rect: tuple[int, int, int, int],
    events: list[OCRTextEvent],
    refine_fps: float = 12.0,
    lookback_seconds: float = 1.0,
    max_windows: int = 45,
) -> list[OCRTextEvent]:
    """Refine confirmed anchor timestamps sub-second via fast bottom-row stroke diff in [t-1s, t]."""
    if not events or not video_path.exists():
        return events

    cw, ch, cx, cy = crop_rect
    if cw < 32 or ch < 32:
        return events

    # Sample the bottom 35% of the chat crop where new messages slide in
    strip_h = max(16, int(ch * 0.35) & ~1)
    strip_y = cy + (ch - strip_h)
    strip_bytes = cw * strip_h * 3
    min_delta_px = max(12, int(cw * 0.02))

    # Select distinct anchor timestamps outside cut boundaries
    candidate_times = sorted(
        {
            ev.timestamp_seconds
            for ev in events
            if ev.is_anchor_candidate and not ev.is_cut_boundary_lingering and ev.timestamp_seconds >= lookback_seconds
        }
    )
    if not candidate_times:
        return events

    # Group timestamps within 1.5s to avoid duplicate FFmpeg calls on simultaneous bursts
    merged_windows: list[tuple[float, float, list[float]]] = []
    for t in candidate_times[:max_windows]:
        if merged_windows and t - merged_windows[-1][1] <= 0.6:
            prev_s, _, ts_list = merged_windows[-1]
            merged_windows[-1] = (prev_s, t + 0.08, ts_list + [t])
        else:
            merged_windows.append((max(0.0, t - lookback_seconds), t + 0.08, [t]))

    refined_map: dict[float, float] = {}
    for w_start, w_end, orig_times in merged_windows:
        span = max(0.2, w_end - w_start)
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{w_start:.3f}",
            "-i",
            str(video_path),
            "-t",
            f"{span:.3f}",
            "-vf",
            f"fps={refine_fps},crop={cw}:{strip_h}:{cx}:{strip_y}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=6, check=False)
        except Exception:
            continue
        if proc.returncode != 0 or len(proc.stdout) < strip_bytes * 2:
            continue

        n_frames = len(proc.stdout) // strip_bytes
        prev_stroke: np.ndarray | None = None
        arrival_t: float | None = None
        for idx in range(n_frames):
            fr = np.frombuffer(
                proc.stdout[idx * strip_bytes : (idx + 1) * strip_bytes], dtype=np.uint8
            ).reshape((strip_h, cw, 3))
            stroke = compute_chat_color_mask(fr) | compute_chat_shadow_glyph_mask(fr)
            if prev_stroke is not None:
                appeared = int(np.count_nonzero(stroke & (~prev_stroke)))
                if appeared >= min_delta_px:
                    arrival_t = round(w_start + idx / refine_fps, 2)
                    break
            prev_stroke = stroke

        if arrival_t is not None:
            for ot in orig_times:
                if ot - lookback_seconds <= arrival_t <= ot:
                    refined_map[ot] = arrival_t

    if not refined_map:
        return events

    out: list[OCRTextEvent] = []
    for ev in events:
        if ev.is_anchor_candidate and not ev.is_cut_boundary_lingering and ev.timestamp_seconds in refined_map:
            new_t = refined_map[ev.timestamp_seconds]
            # Never allow sub-second lookback to cross backward past this event's own scene start
            if ev.scene_relative_seconds is not None:
                scene_start_bound = round(max(0.0, ev.timestamp_seconds - ev.scene_relative_seconds), 3)
                if new_t < scene_start_bound:
                    new_t = scene_start_bound
            shift = ev.timestamp_seconds - new_t
            new_rel = (
                round(max(0.0, ev.scene_relative_seconds - shift), 2)
                if ev.scene_relative_seconds is not None
                else None
            )
            out.append(ev.model_copy(update={"timestamp_seconds": new_t, "scene_relative_seconds": new_rel}))
        else:
            out.append(ev)
    return out


def _filter_frame_stacked_anchors(
    frame_events: list[OCRTextEvent],
    is_lingering_cut: bool,
) -> list[OCRTextEvent]:
    """On cut-entry stackups (>=3 anchors) or single-frame dumps (>=4 anchors), keep only the bottom-most anchor."""
    anchor_indices = [idx for idx, ev in enumerate(frame_events) if ev.is_anchor_candidate]
    should_collapse = (is_lingering_cut and len(anchor_indices) >= 3) or len(anchor_indices) >= 4
    if not should_collapse:
        return frame_events
    keep_idx = anchor_indices[-1]
    return [
        ev
        for idx, ev in enumerate(frame_events)
        if not ev.is_anchor_candidate or idx == keep_idx
    ]


def extract_chat_ocr_events(
    video_path: Path,
    output_json_path: Path,
    video_id: str,
    sample_fps: float | None = None,
    change_threshold: float | None = None,
    scenes: list[SceneInterval] | None = None,
    ocr_engine: str | None = None,
    color_gate_enabled: bool | None = None,
    dynamic_region_snap: bool | None = None,
    multiline_merge: bool | None = None,
    cooldown_seconds: float | None = None,
    upscale_factor: float | str | None = None,
    gpu_enabled: bool | None = None,
    gpu_device_index: int | None = None,
    on_progress: Callable[[int, str], None] | None = None,
) -> OCRExtractionResult:
    """Sample cropped BGR chat frames via FFmpeg pipe, dynamically snap UI bounds, and run OCR."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    fps = sample_fps if sample_fps is not None else settings.ocr_sample_fps
    _ = change_threshold  # Retained for signature compatibility; gating now uses mask XOR diffing
    engine_pref = ocr_engine if ocr_engine is not None else getattr(settings, "ocr_engine", "auto")
    use_color_gate = (
        color_gate_enabled
        if color_gate_enabled is not None
        else bool(getattr(settings, "ocr_color_gate_enabled", True))
    )
    use_dynamic_snap = (
        dynamic_region_snap
        if dynamic_region_snap is not None
        else bool(getattr(settings, "ocr_dynamic_region_snap", True))
    )
    use_multiline_merge = (
        multiline_merge
        if multiline_merge is not None
        else bool(getattr(settings, "ocr_multiline_merge", True))
    )
    color_min_px = int(getattr(settings, "ocr_color_gate_min_pixels", 35))
    bright_min_px = int(getattr(settings, "ocr_bright_gate_min_pixels", 45))
    mask_diff_min_px = int(getattr(settings, "ocr_mask_diff_min_pixels", 30))
    configured_upscale = (
        upscale_factor
        if upscale_factor is not None
        else getattr(settings, "ocr_upscale_factor", "auto")
    )
    clahe_clip = float(getattr(settings, "ocr_clahe_clip_limit", 3.0))
    enable_bin = bool(getattr(settings, "ocr_enable_binarization", False))
    cooldown = (
        float(cooldown_seconds)
        if cooldown_seconds is not None
        else float(getattr(settings, "ocr_cooldown_seconds", 9.0))
    )

    if scenes is None:
        loaded_scenes = load_scenes_result(video_id)
        active_scenes = loaded_scenes.scenes if loaded_scenes else []
    else:
        active_scenes = list(scenes)

    if on_progress:
        on_progress(5, "Probing video geometry & calibrating UI-scale OCR bounds")

    stream_info = probe_hls_source(video_path)
    default_crop = _compute_crop_rect(
        stream_info.width,
        stream_info.height,
        settings.ocr_crop_x,
        settings.ocr_crop_y,
        settings.ocr_crop_w,
        settings.ocr_crop_h,
    )
    measured_glyph_h = 0.0
    if use_dynamic_snap:
        search_rect = _compute_search_envelope(stream_info.width, stream_info.height)
        if stream_info.duration_seconds >= 4.0 and stream_info.width >= 128 and stream_info.height >= 128:
            scout_frames = _sample_scout_chat_frames(
                video_path=video_path,
                duration_seconds=stream_info.duration_seconds,
                search_rect=search_rect,
            )
            snapped = detect_ui_chat_bounds_from_frames(
                frames_bgr=scout_frames,
                frame_width=stream_info.width,
                frame_height=stream_info.height,
                search_rect=search_rect,
            )
            crop_w, crop_h, crop_x, crop_y = snapped if snapped is not None else default_crop
            measured_glyph_h = estimate_chat_glyph_height(scout_frames)
        else:
            crop_w, crop_h, crop_x, crop_y = default_crop
    else:
        crop_w, crop_h, crop_x, crop_y = default_crop

    upscale, shadow_stride = resolve_ocr_upscale_factor(configured_upscale, measured_glyph_h)

    frame_bytes = crop_w * crop_h * 3
    expected_frames = max(1, int(round(stream_info.duration_seconds * fps)))

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps},crop={crop_w}:{crop_h}:{crop_x}:{crop_y}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]

    eff_gpu, eff_gpu_idx = resolve_gpu_target(gpu_enabled, gpu_device_index)
    engine_kind, reader = _build_ocr_runner(
        engine_pref,
        settings.ocr_model_dir,
        use_gpu=eff_gpu,
        gpu_device_index=eff_gpu_idx,
    )
    if on_progress:
        on_progress(
            10,
            f"Loaded {engine_kind} OCR engine (crop {crop_w}x{crop_h} at +{crop_x}+{crop_y}) and scanning frames",
        )

    events: list[OCRTextEvent] = []
    frames_sampled = 0
    frames_ocr_processed = 0
    prev_mask: np.ndarray | None = None
    prev_scene_id: str | None = None
    last_emit = time.monotonic()
    last_pct = 10

    try:
        with tempfile.TemporaryFile(mode="w+b") as stderr_file:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=stderr_file,
            )
            assert proc.stdout is not None

            while True:
                raw = proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break

                frame_bgr = np.frombuffer(raw, dtype=np.uint8).reshape((crop_h, crop_w, 3))
                timestamp_sec = round(frames_sampled / fps, 2)
                frames_sampled += 1

                current_scene = find_scene_for_timestamp(active_scenes, timestamp_sec)
                current_scene_id = current_scene.scene_id if current_scene else None
                scene_rel = (
                    round(max(0.0, timestamp_sec - current_scene.src_start), 2)
                    if current_scene
                    else None
                )
                is_lingering_cut = bool(
                    current_scene is not None
                    and current_scene.index > 0
                    and scene_rel is not None
                    and scene_rel <= 1.0
                )

                # Reset mask-diff cache at cut boundaries so each scene initializes freshly
                if current_scene_id != prev_scene_id:
                    prev_mask = None
                    prev_scene_id = current_scene_id

                should_ocr, prev_mask = _evaluate_frame_gate(
                    frame_bgr=frame_bgr,
                    prev_mask=prev_mask,
                    color_gate_enabled=use_color_gate,
                    color_min_pixels=color_min_px,
                    bright_min_pixels=bright_min_px,
                    mask_diff_min_pixels=mask_diff_min_px,
                )

                if should_ocr:
                    frames_ocr_processed += 1
                    ocr_frame = (
                        snap_active_chat_region(frame_bgr)[0] if use_dynamic_snap else frame_bgr
                    )
                    proc_frame = _prepare_ocr_input(
                        frame_bgr=ocr_frame,
                        engine_kind=engine_kind,
                        upscale_factor=upscale,
                        clahe_clip_limit=clahe_clip,
                        enable_binarization=enable_bin,
                        shadow_stride=shadow_stride,
                    )
                    try:
                        detections = _recognize_frame(reader, engine_kind, proc_frame)
                    except Exception as exc:
                        if eff_gpu and engine_kind == "rapidocr":
                            logger.warning(
                                "RapidOCR CUDA execution failed (%s); falling back to CPU execution.",
                                exc,
                            )
                            eff_gpu = False
                            del reader
                            purge_gpu_memory()
                            _, reader = _build_ocr_runner(
                                "rapidocr",
                                settings.ocr_model_dir,
                                use_gpu=False,
                                gpu_device_index=0,
                            )
                            detections = _recognize_frame(reader, engine_kind, proc_frame)
                        else:
                            raise
                    frame_events: list[OCRTextEvent] = []
                    for line_text, conf in _group_ocr_detections(
                        detections,
                        y_threshold=None,
                        merge_multiline=use_multiline_merge,
                    ):
                        for split_line in split_merged_announcements(line_text):
                            norm = normalize_ocr_text(split_line)
                            if len(norm) < 4 or sum(ch.isalpha() for ch in norm) < 3:
                                continue
                            frame_events.append(
                                OCRTextEvent(
                                    timestamp_seconds=timestamp_sec,
                                    text=split_line,
                                    normalized_text=norm,
                                    confidence=round(min(1.0, max(0.0, conf)), 3),
                                    is_anchor_candidate=is_anchor_candidate(split_line),
                                    is_cut_boundary_lingering=is_lingering_cut,
                                    scene_id=current_scene_id,
                                    scene_relative_seconds=scene_rel,
                                )
                            )
                    events.extend(_filter_frame_stacked_anchors(frame_events, is_lingering_cut))

                pct = min(98, max(10, 10 + int((frames_sampled / expected_frames) * 88)))
                now = time.monotonic()
                if on_progress and (pct - last_pct >= 3 or now - last_emit >= 1.5):
                    last_pct = pct
                    last_emit = now
                    on_progress(
                        pct,
                        f"OCR scanned {frames_sampled}/{expected_frames} frames ({len(events)} text lines)",
                    )

            return_code = proc.wait()
            stderr_file.seek(0)
            stderr_bytes = stderr_file.read()
        if return_code != 0:
            raise RuntimeError(
                f"FFmpeg OCR frame extraction failed (code {return_code}): "
                f"{stderr_bytes.decode('utf-8', errors='ignore').strip()}"
            )
    finally:
        # Enforce strict 6GB VRAM cleanup after OCR finishes
        del reader
        purge_gpu_memory()

    consolidated_events = consolidate_ocr_events(events, cooldown_seconds=cooldown)
    if stream_info.duration_seconds >= 3.0 and consolidated_events:
        consolidated_events = refine_event_arrival_timestamps(
            video_path=video_path,
            crop_rect=(crop_w, crop_h, crop_x, crop_y),
            events=consolidated_events,
        )

    result = OCRExtractionResult(
        video_id=video_id,
        input_video_path=str(video_path),
        output_json_path=str(output_json_path),
        duration_seconds=stream_info.duration_seconds,
        frames_sampled=frames_sampled,
        frames_ocr_processed=frames_ocr_processed,
        total_events=len(consolidated_events),
        events=consolidated_events,
    )

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    if on_progress:
        on_progress(
            100,
            f"OCR extracted {len(consolidated_events)} events ({len(events)} raw, {frames_ocr_processed}/{frames_sampled} active frames)",
        )

    return result
