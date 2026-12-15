import fcntl
import hashlib
import logging
import os
import re
import threading
import uuid
from collections import defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterator, Literal

from pydantic import BaseModel, Field

from backend.app.config import settings
from backend.app.services.acoustic_sync import (
    build_video_path_map,
    detect_audio_proximity_intervals,
    load_full_audio_track,
    probe_scene_acoustic_continuation,
    refine_stt_chain_acoustically,
    resolve_audio_source,
)
from backend.app.services.ocr import (
    OCRExtractionResult,
    OCRTextEvent,
    is_anchor_candidate,
    is_non_anchor_tooltip,
    normalize_ocr_text,
    parse_minecraft_event as _parse_minecraft_event,
)
from backend.app.services.scene_detect import SceneInterval, find_scene_for_timestamp, load_scenes_result
from backend.app.services.stt import TranscriptionResult
from backend.app.services.stt_sync import (
    STT_STOPWORDS,
    STTPairwiseCandidate,
    SpokenWord,
    TranscriptIndex,
    build_transcript_index,
    compute_token_specificity,
    extract_spoken_words,
    find_stt_lexical_candidates,
    load_transcript_result,
)
from backend.app.services.thumbnail import probe_video_duration, read_video_meta

logger = logging.getLogger(__name__)
_TIMELINE_THREAD_LOCK = threading.Lock()


class OCRAnchorMatch(BaseModel):
    video_a_id: str
    video_b_id: str
    scene_a_id: str | None = None
    scene_b_id: str | None = None
    text_a: str
    text_b: str
    time_a_seconds: float
    time_b_seconds: float
    offset_ab_seconds: float
    similarity: float
    source: Literal["ocr", "stt"] = "ocr"
    acoustic_refined: bool = False
    acoustic_snr: float | None = None


class SyncedSceneSegment(BaseModel):
    scene_id: str
    index: int
    src_start: float
    src_end: float
    duration_seconds: float
    global_start: float
    global_end: float
    offset_seconds: float
    sync_status: Literal["synced", "unmatched", "estimated"] = "unmatched"
    confidence: float = 0.0
    matched_anchor_count: int = 0


class VideoSyncEntry(BaseModel):
    file_id: str
    filename: str
    offset_seconds: float = 0.0
    duration_seconds: float = 0.0
    sync_status: Literal["synced", "unmatched", "pending"] = "pending"
    confidence: float = 0.0
    ocr_event_count: int = 0
    matched_anchor_count: int = 0
    ocr_anchor_count: int = 0
    stt_anchor_count: int = 0
    scene_count: int = 0
    segments: list[SyncedSceneSegment] = Field(default_factory=list)


class AudioProximityInterval(BaseModel):
    global_start: float
    global_end: float
    video_ids: list[str]
    peak_snr: float = 0.0


class SyncManifest(BaseModel):
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    global_duration_seconds: float = 0.0
    synced_count: int = 0
    total_videos: int = 0
    videos: list[VideoSyncEntry] = Field(default_factory=list)
    anchors: list[OCRAnchorMatch] = Field(default_factory=list)
    proximity_intervals: list[AudioProximityInterval] = Field(default_factory=list)


class GlobalTimelineVideoMatch(BaseModel):
    file_id: str
    filename: str
    scene_id: str | None = None
    local_timestamp_seconds: float
    global_timestamp_seconds: float
    matched_text: str
    confidence: float = 1.0
    similarity: float = 1.0


class GlobalTimelineEntry(BaseModel):
    entry_id: str
    canonical_text: str
    normalized_text: str
    global_timestamp_seconds: float
    video_count: int
    video_ids: list[str]
    videos: list[GlobalTimelineVideoMatch] = Field(default_factory=list)


class GlobalTimeline(BaseModel):
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    total_videos_indexed: int = 0
    indexed_video_ids: list[str] = Field(default_factory=list)
    video_offsets: dict[str, float] = Field(default_factory=dict)
    total_matching_entries: int = 0
    entries: list[GlobalTimelineEntry] = Field(default_factory=list)


@dataclass
class _DedupedEvent:
    timestamp_seconds: float
    text: str
    norm_text: str
    tokens: set[str]
    confidence: float
    is_anchor: bool
    weight: float = 1.0
    is_cut_boundary_lingering: bool = False


def _text_similarity(
    a: str,
    b: str,
    tokens_a: set[str],
    tokens_b: set[str],
    raw_a: str = "",
    raw_b: str = "",
) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0

    ka, pa, ya = _parse_minecraft_event(raw_a, a)
    kb, pb, yb = _parse_minecraft_event(raw_b, b)

    # Incompatible event types cannot match (e.g. advancement vs chat)
    if ka != "other" and kb != "other" and ka != kb:
        return 0.0

    # If both have extracted players, the player names MUST match with high tolerance
    sim_p = 0.0
    if pa and pb:
        sim_p = SequenceMatcher(None, pa, pb).ratio()
        if sim_p < 0.72:
            return 0.0
    elif ka != "other" or kb != "other":
        return 0.0

    if ka == "advancement" and kb == "advancement":
        ya_c = ya.replace(" ", "")
        yb_c = yb.replace(" ", "")
        sim_adv = max(
            SequenceMatcher(None, ya, yb).ratio(),
            SequenceMatcher(None, ya_c, yb_c).ratio(),
        )
        shorter, longer = (ya_c, yb_c) if len(ya_c) <= len(yb_c) else (yb_c, ya_c)
        is_prefix_match = (
            len(shorter) >= 4
            and (
                longer.startswith(shorter[:4])
                or (len(shorter) >= 5 and shorter[:5] in longer[:8])
                or (len(shorter) >= 5 and shorter[1:5] in longer[:6])
            )
        )
        is_adv_match = sim_adv >= 0.72 or is_prefix_match
        if not is_adv_match:
            return 0.0
        eff_adv = max(sim_adv, 0.90) if is_prefix_match else sim_adv
        return 0.5 * sim_p + 0.5 * eff_adv

    if ka == "chat" and kb == "chat":
        sim_msg = SequenceMatcher(None, ya, yb).ratio()
        if sim_msg < 0.65 and not (len(ya) >= 6 and (yb.startswith(ya[:6]) or ya.startswith(yb[:6]))):
            return 0.0
        return 0.4 * sim_p + 0.6 * sim_msg

    if ka == "death" and kb == "death":
        sim_cause = SequenceMatcher(None, ya, yb).ratio()
        if sim_cause < 0.65:
            return 0.0
        return 0.5 * sim_p + 0.5 * sim_cause

    if ka == "join_leave" and kb == "join_leave":
        if ya != yb:
            return 0.0
        return sim_p

    # Generic text matching
    if ("left the game" in a) != ("left the game" in b):
        return 0.0
    if ("joined the game" in a) != ("joined the game" in b):
        return 0.0

    len_ratio = min(len(a), len(b)) / max(len(a), len(b))
    if len_ratio < 0.55:
        return 0.0
    if tokens_a and tokens_b:
        overlap = len(tokens_a & tokens_b) / max(1, min(len(tokens_a), len(tokens_b)))
        if overlap < 0.34:
            return 0.0

    return SequenceMatcher(None, a, b).ratio()


def _suppress_scrollback_bursts(
    events: list[OCRTextEvent],
    window_seconds: float = 1.0,
    min_burst: int = 4,
    keep_tail: int = 2,
    history_window_seconds: float = 300.0,
) -> list[OCRTextEvent]:
    """Suppress stale upper / previously-seen lines when T-key open-chat dumps >= min_burst lines."""
    if len(events) < min_burst:
        return events

    ordered = sorted(events, key=lambda e: e.timestamp_seconds)
    groups: list[list[OCRTextEvent]] = []
    for ev in ordered:
        if not groups or (ev.timestamp_seconds - groups[-1][0].timestamp_seconds) > window_seconds:
            groups.append([ev])
        else:
            groups[-1].append(ev)

    seen_history: list[tuple[float, str, set[str], str]] = []
    kept: list[OCRTextEvent] = []
    for grp in groups:
        anchors = [
            e
            for e in grp
            if not is_non_anchor_tooltip(e.text) and (e.is_anchor_candidate or is_anchor_candidate(e.text))
        ]
        is_burst = len(anchors) >= min_burst
        anchor_ids = {id(e) for e in anchors}
        is_single_frame_dump = (
            is_burst
            and len(anchors) >= 5
            and (anchors[-1].timestamp_seconds - anchors[0].timestamp_seconds) <= 0.15
        )
        if is_single_frame_dump:
            # All 5+ lines appeared instantaneously on the exact same frame -> T-key open-chat dump
            tail_ids: set[int] = set()
        elif is_burst and len(anchors) >= 5:
            tail_ids = {id(e) for e in anchors[-keep_tail:]}
        else:
            tail_ids = anchor_ids

        for e in grp:
            t = e.timestamp_seconds
            seen_history = [h for h in seen_history if (t - h[0]) <= history_window_seconds]
            norm_e = e.normalized_text or normalize_ocr_text(e.text)
            toks_e = {tok for tok in norm_e.split() if len(tok) >= 2}
            if is_burst and id(e) in anchor_ids:
                if any(
                    _text_similarity(norm_e, h_norm, toks_e, h_toks, raw_a=e.text, raw_b=h_raw) >= 0.78
                    for _, h_norm, h_toks, h_raw in seen_history
                ):
                    continue
                if id(e) not in tail_ids:
                    continue
            kept.append(e)
            if id(e) in anchor_ids and toks_e:
                seen_history.append((t, norm_e, toks_e, e.text))
    return kept


def dedupe_ocr_events(
    events: list[OCRTextEvent],
    merge_window_seconds: float = 12.0,
) -> list[_DedupedEvent]:
    """Collapse multi-frame lingering chat messages to their first-appearance timestamp."""
    sorted_events = _suppress_scrollback_bursts(events)
    deduped: list[_DedupedEvent] = []

    for ev in sorted_events:
        if is_non_anchor_tooltip(ev.text):
            continue
        norm = ev.normalized_text or normalize_ocr_text(ev.text)
        if len(norm) < 6 or ev.confidence < 0.25 or norm.isdigit():
            continue
        tokens = {tok for tok in norm.split() if len(tok) >= 2}
        if not tokens:
            continue

        eff_anchor = is_anchor_candidate(ev.text)
        eff_lingering = bool(getattr(ev, "is_cut_boundary_lingering", False))
        kind_e, _, payload_e = _parse_minecraft_event(ev.text, norm)
        # Advancements and long player chat lines do not repeat genuinely in rapid succession;
        # a match 12..300s later is a T-key / chat-bump scrollback re-read, so keep the first arrival.
        if kind_e == "advancement":
            eff_merge_window = max(merge_window_seconds, 300.0)
        elif kind_e == "chat" and len(payload_e) >= 12:
            eff_merge_window = max(merge_window_seconds, 120.0)
        else:
            eff_merge_window = merge_window_seconds

        merged = False
        # Search recent window for the same lingering / scrollback chat message
        for existing in reversed(deduped):
            if ev.timestamp_seconds - existing.timestamp_seconds > eff_merge_window:
                break
            if _text_similarity(norm, existing.norm_text, tokens, existing.tokens, raw_a=ev.text, raw_b=existing.text) >= 0.80:
                if ev.confidence > existing.confidence and len(ev.text) >= len(existing.text):
                    existing.text = ev.text
                    existing.norm_text = norm
                    existing.tokens = tokens
                    existing.confidence = ev.confidence
                existing.is_anchor = existing.is_anchor or eff_anchor
                existing.is_cut_boundary_lingering = existing.is_cut_boundary_lingering and eff_lingering
                merged = True
                break

        if not merged:
            deduped.append(
                _DedupedEvent(
                    timestamp_seconds=ev.timestamp_seconds,
                    text=ev.text,
                    norm_text=norm,
                    tokens=tokens,
                    confidence=ev.confidence,
                    is_anchor=eff_anchor,
                    is_cut_boundary_lingering=eff_lingering,
                )
            )

    # Suppress persistent HUD labels that appear repeatedly (>4 separate windows)
    freq: dict[str, int] = defaultdict(int)
    for item in deduped:
        freq[item.norm_text] += 1

    filtered: list[_DedupedEvent] = []
    for item in deduped:
        count = freq[item.norm_text]
        if count > 4:
            continue
        base_weight = 2.0 if item.is_anchor else 1.0
        length_bonus = 1.25 if len(item.norm_text) >= 16 else 1.0
        repeat_penalty = 1.0 / count
        item.weight = round(base_weight * length_bonus * repeat_penalty, 3)
        filtered.append(item)

    return filtered


_PairwiseCandidate = tuple[float, float, float, float, OCRAnchorMatch]


def _collect_ocr_pairwise_candidates(
    video_a_id: str,
    events_a: list[_DedupedEvent],
    video_b_id: str,
    events_b: list[_DedupedEvent],
    min_similarity: float = 0.78,
) -> list[_PairwiseCandidate]:
    if not events_a or not events_b:
        return []

    strict_count_a = sum(1 for e in events_a if e.is_anchor)
    strict_count_b = sum(1 for e in events_b if e.is_anchor)
    strict_only = strict_count_a >= 4 and strict_count_b >= 4

    has_anchors_a = any(e.is_anchor or len(e.text) >= 14 for e in events_a)
    has_anchors_b = any(e.is_anchor or len(e.text) >= 14 for e in events_b)
    filter_by_anchor_type = strict_only or (has_anchors_a and has_anchors_b)

    candidates: list[_PairwiseCandidate] = []
    for ea in events_a:
        if strict_only and not ea.is_anchor:
            continue
        if filter_by_anchor_type and not (ea.is_anchor or len(ea.text) >= 14):
            continue
        best_for_a: _PairwiseCandidate | None = None
        for eb in events_b:
            if strict_only and not eb.is_anchor:
                continue
            if filter_by_anchor_type and not (eb.is_anchor or len(eb.text) >= 14):
                continue
            sim = _text_similarity(
                ea.norm_text,
                eb.norm_text,
                ea.tokens,
                eb.tokens,
                raw_a=ea.text,
                raw_b=eb.text,
            )
            if sim < min_similarity:
                continue
            delta = ea.timestamp_seconds - eb.timestamp_seconds
            vote_weight = sim * ea.weight * eb.weight
            anchor = OCRAnchorMatch(
                video_a_id=video_a_id,
                video_b_id=video_b_id,
                text_a=ea.text,
                text_b=eb.text,
                time_a_seconds=ea.timestamp_seconds,
                time_b_seconds=eb.timestamp_seconds,
                offset_ab_seconds=round(delta, 2),
                similarity=round(sim, 3),
                source="ocr",
            )
            if best_for_a is None:
                best_for_a = (ea.timestamp_seconds, eb.timestamp_seconds, vote_weight, sim, anchor)
            elif sim > best_for_a[3] + 0.06:
                best_for_a = (ea.timestamp_seconds, eb.timestamp_seconds, vote_weight, sim, anchor)
            elif abs(sim - best_for_a[3]) <= 0.06:
                # Prefer the earliest arrival when OCR variants score within 0.06 similarity
                if eb.timestamp_seconds < best_for_a[1] or (
                    eb.timestamp_seconds == best_for_a[1] and vote_weight > best_for_a[2]
                ):
                    best_for_a = (ea.timestamp_seconds, eb.timestamp_seconds, vote_weight, sim, anchor)
        if best_for_a is not None:
            candidates.append(best_for_a)

    # Symmetric earliest-arrival preference on video A: if multiple A events matched the same B event
    # with similar text/similarity, keep the earliest arrival in A so late scrollback reads cannot win.
    if len(candidates) > 1:
        candidates.sort(key=lambda c: (c[1], c[0]))
        deduped_cands: list[_PairwiseCandidate] = []
        for cand in candidates:
            if deduped_cands and abs(cand[1] - deduped_cands[-1][1]) <= 0.1:
                prev = deduped_cands[-1]
                sim_text = _text_similarity(
                    normalize_ocr_text(cand[4].text_a),
                    normalize_ocr_text(prev[4].text_a),
                    set(normalize_ocr_text(cand[4].text_a).split()),
                    set(normalize_ocr_text(prev[4].text_a).split()),
                    raw_a=cand[4].text_a,
                    raw_b=prev[4].text_a,
                )
                if sim_text >= 0.78:
                    if cand[3] > prev[3] + 0.06:
                        deduped_cands[-1] = cand
                    continue
            deduped_cands.append(cand)
        candidates = deduped_cands

    return candidates


def _stt_candidate_to_tuple(cand: STTPairwiseCandidate) -> _PairwiseCandidate:
    delta = cand.time_a_seconds - cand.time_b_seconds
    anchor = OCRAnchorMatch(
        video_a_id=cand.video_a_id,
        video_b_id=cand.video_b_id,
        text_a=cand.text_a,
        text_b=cand.text_b,
        time_a_seconds=round(cand.time_a_seconds, 3),
        time_b_seconds=round(cand.time_b_seconds, 3),
        offset_ab_seconds=round(delta, 3),
        similarity=round(cand.similarity, 3),
        source="stt",
    )
    return (cand.time_a_seconds, cand.time_b_seconds, cand.vote_weight, cand.similarity, anchor)


def _extract_monotonic_pairwise_anchors(
    video_a_id: str,
    events_a: list[_DedupedEvent],
    video_b_id: str,
    events_b: list[_DedupedEvent],
    min_similarity: float = 0.78,
    stt_candidates: list[STTPairwiseCandidate] | None = None,
) -> list[OCRAnchorMatch]:
    candidates = _collect_ocr_pairwise_candidates(
        video_a_id,
        events_a,
        video_b_id,
        events_b,
        min_similarity=min_similarity,
    )

    if stt_candidates:
        filtered_stt = stt_candidates
        # Without any OCR anchors to cross-check:
        # 1) Never allow standalone intro/outro-only STT matches to link videos.
        # 2) Require either >=2 consistent spoken matches (with at least one non-boundary)
        #    or a single unmistakably dense non-boundary multi-content spoken sentence.
        if not candidates:
            if all(c.is_boundary_intro_outro for c in filtered_stt):
                filtered_stt = []
            elif len(filtered_stt) == 1:
                only = filtered_stt[0]
                if not (
                    not only.is_boundary_intro_outro
                    and only.matched_content_count >= 4
                    and only.matched_word_count >= 5
                    and only.specificity >= 2.8
                    and only.similarity >= 0.86
                ):
                    filtered_stt = []
        candidates.extend(_stt_candidate_to_tuple(c) for c in filtered_stt)

    if not candidates:
        return []

    candidates.sort(key=lambda c: (c[0], c[1]))
    n = len(candidates)
    dp = [c[2] for c in candidates]
    prev = [-1] * n

    for i in range(n):
        ta_i, tb_i, w_i = candidates[i][0], candidates[i][1], candidates[i][2]
        src_i = candidates[i][4].source
        for k in range(i):
            ta_k, tb_k = candidates[k][0], candidates[k][1]
            dt_a = ta_i - ta_k
            dt_b = tb_i - tb_k
            # Reject reusing the same local STT utterance window in 1-to-many branching
            if src_i == "stt" and candidates[k][4].source == "stt" and (abs(dt_a) < 0.8 or abs(dt_b) < 0.8):
                continue
            # Allow tiny negative arrival jitter only for near-simultaneous bursts (<= 2.0s);
            # whenever one stream advances cleanly (> 2.0s), the other cannot go backwards
            # or stay pinned on the exact same timestamp (< 0.25s).
            if ta_i >= ta_k - 1.5 and tb_i >= tb_k - 1.5:
                if dt_a > 2.0 and dt_b < 0.0:
                    continue
                if dt_b > 2.0 and dt_a < 0.0:
                    continue
                if dt_a > 2.0 and abs(dt_b) < 0.25:
                    continue
                if dt_b > 2.0 and abs(dt_a) < 0.25:
                    continue
                if abs(dt_a) > 10.0 and abs(dt_b) < 3.0:
                    continue
                if abs(dt_b) > 10.0 and abs(dt_a) < 3.0:
                    continue
                if dp[k] + w_i > dp[i]:
                    dp[i] = dp[k] + w_i
                    prev[i] = k

    best_idx = max(range(n), key=lambda i: dp[i])
    chain: list[OCRAnchorMatch] = []
    curr = best_idx
    while curr != -1:
        chain.append(candidates[curr][4])
        curr = prev[curr]
    chain.reverse()
    return chain


def _summarize_pairwise_chain(
    chain: list[OCRAnchorMatch],
    tolerance_seconds: float = 2.5,
) -> tuple[float | None, float]:
    """Compute consensus offset and confidence from a monotonic pairwise anchor chain."""
    if not chain:
        return None, 0.0

    # Find the consensus offset cluster within tolerance_seconds using source-weighted
    # time-bucket coverage so dense STT chatter in one scene cannot drown out episode-wide OCR.
    def _anchor_source_weight(anchor: OCRAnchorMatch) -> float:
        if anchor.acoustic_refined:
            return 1.75 * anchor.similarity
        return (1.5 if anchor.source == "ocr" else 1.0) * anchor.similarity

    def _cluster_coverage_score(cluster: list[OCRAnchorMatch]) -> float:
        buckets: dict[int, list[float]] = defaultdict(list)
        for a in cluster:
            buckets[int(a.time_a_seconds // 30.0)].append(_anchor_source_weight(a))
        total = 0.0
        for weights in buckets.values():
            weights.sort(reverse=True)
            total += weights[0] + 0.25 * sum(weights[1:])
        return total

    best_cluster: list[OCRAnchorMatch] = []
    best_score = -1.0
    for center_anchor in chain:
        cluster = [
            a
            for a in chain
            if abs(a.offset_ab_seconds - center_anchor.offset_ab_seconds) <= tolerance_seconds
        ]
        score = _cluster_coverage_score(cluster)
        if score > best_score:
            best_score = score
            best_cluster = cluster

    if not best_cluster:
        return None, 0.0

    total_weight = sum(_anchor_source_weight(a) for a in best_cluster)
    weighted_offset = sum(a.offset_ab_seconds * _anchor_source_weight(a) for a in best_cluster) / max(
        1e-6, total_weight
    )

    inlier_ratio = len(best_cluster) / max(1, len(chain))
    count_factor = min(1.0, len(best_cluster) / 5.0)
    avg_sim = sum(a.similarity for a in best_cluster) / len(best_cluster)
    confidence = round(min(1.0, (0.55 * count_factor + 0.25 * inlier_ratio + 0.20 * avg_sim)), 3)

    return round(weighted_offset, 3), confidence


def estimate_pairwise_offset(
    video_a_id: str,
    events_a: list[_DedupedEvent],
    video_b_id: str,
    events_b: list[_DedupedEvent],
    tolerance_seconds: float = 2.5,
    min_similarity: float = 0.78,
    stt_candidates: list[STTPairwiseCandidate] | None = None,
) -> tuple[float | None, float, list[OCRAnchorMatch]]:
    """Find consensus offset (time_a - time_b) between two videos from OCR and STT anchors."""
    chain = _extract_monotonic_pairwise_anchors(
        video_a_id,
        events_a,
        video_b_id,
        events_b,
        min_similarity=min_similarity,
        stt_candidates=stt_candidates,
    )
    if not chain:
        return None, 0.0, []

    weighted_offset, confidence = _summarize_pairwise_chain(chain, tolerance_seconds=tolerance_seconds)
    if weighted_offset is None:
        return None, 0.0, []
    return weighted_offset, confidence, chain


def solve_global_offsets(
    video_ids: list[str],
    edges: list[tuple[str, str, float, float]],
    node_min_local: dict[str, float] | None = None,
) -> dict[str, tuple[float, float, bool]]:
    """
    Resolve global offsets from pairwise constraints:
      T = offset[x] + t_x  =>  offset[b] - offset[a] = t_a - t_b = delta_ab
    When node_min_local is supplied (e.g. scene src_start), normalizes so earliest global_start >= 0.
    Returns map: node_id -> (offset_seconds, confidence, is_synced).
    """
    adj: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
    for vid_a, vid_b, delta_ab, conf in edges:
        # From A -> B: offset[b] = offset[a] + delta_ab
        adj[vid_a].append((vid_b, delta_ab, conf))
        # From B -> A: offset[a] = offset[b] - delta_ab
        adj[vid_b].append((vid_a, -delta_ab, conf))

    results: dict[str, tuple[float, float, bool]] = {}
    visited: set[str] = set()

    for vid in video_ids:
        if vid in visited:
            continue
        if vid not in adj:
            visited.add(vid)
            results[vid] = (0.0, 0.0, False)
            continue

        # Collect connected component
        comp_nodes: list[str] = []
        queue = deque([vid])
        visited.add(vid)
        while queue:
            curr = queue.popleft()
            comp_nodes.append(curr)
            for nxt, _, _ in adj[curr]:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)

        # Pick component root with highest incident confidence
        root = max(comp_nodes, key=lambda n: sum(c for _, _, c in adj[n]))
        offsets: dict[str, float] = {root: 0.0}

        # Initialize via BFS spanning tree
        bfs = deque([root])
        seen_tree = {root}
        while bfs:
            curr = bfs.popleft()
            for nxt, step_delta, _ in sorted(adj[curr], key=lambda item: -item[2]):
                if nxt not in seen_tree:
                    seen_tree.add(nxt)
                    offsets[nxt] = offsets[curr] + step_delta
                    bfs.append(nxt)

        # Weighted Gauss-Seidel relaxation across all edges in the component
        if len(comp_nodes) > 2:
            for _ in range(25):
                for node in comp_nodes:
                    if node == root:
                        continue
                    neighbors = adj[node]
                    weight_sum = sum(conf for _, _, conf in neighbors)
                    if weight_sum > 0:
                        # offset[node] ~= offset[nbr] - step_delta(node->nbr)
                        estimate = sum(
                            (offsets[nbr] - step_delta) * conf
                            for nbr, step_delta, conf in neighbors
                        )
                        offsets[node] = estimate / weight_sum

        min_global = min(
            offsets[node] + (node_min_local.get(node, 0.0) if node_min_local else 0.0)
            for node in comp_nodes
        )
        for node in comp_nodes:
            norm_offset = round(offsets[node] - min_global, 2)
            node_conf = round(max(c for _, _, c in adj[node]), 3)
            results[node] = (norm_offset, node_conf, True)

    return results


def find_latest_ocr_file(file_id: str) -> Path | None:
    """Locate the newest non-empty ocr_events.json produced for a video file_id."""
    if not settings.processing_dir.exists():
        return None
    matches = [
        p
        for p in settings.processing_dir.rglob(f"{file_id}/ocr_events.json")
        if p.is_file() and p.stat().st_size > 0
    ]
    if not matches:
        return None
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0]


def load_ocr_result(file_id: str) -> OCRExtractionResult | None:
    path = find_latest_ocr_file(file_id)
    if not path:
        return None
    try:
        return OCRExtractionResult.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to parse OCR JSON for %s: %s", file_id, exc)
        return None


def sync_manifest_path(library_session_id: str | None = None) -> Path:
    if library_session_id:
        return settings.processing_dir / "sessions" / library_session_id / "sync_manifest.json"
    return settings.processing_dir / "sync_manifest.json"


def load_sync_manifest(library_session_id: str | None = None) -> SyncManifest | None:
    path = sync_manifest_path(library_session_id)
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        return SyncManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def global_timeline_path(library_session_id: str | None = None) -> Path:
    if library_session_id:
        return settings.processing_dir / "sessions" / library_session_id / "global_timeline.json"
    return settings.processing_dir / "global_timeline.json"


@contextmanager
def _timeline_lock() -> Iterator[None]:
    lock_path = settings.processing_dir / ".global_timeline.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _TIMELINE_THREAD_LOCK:
        with open(lock_path, "w", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def load_global_timeline(library_session_id: str | None = None) -> GlobalTimeline | None:
    path = global_timeline_path(library_session_id)
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        return GlobalTimeline.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _resolve_session_filter(library_session_id: str | None) -> set[str] | None:
    """Return allowed file_ids when scoped to a library session, else None (all uploads)."""
    if not library_session_id:
        return None
    from backend.app.services.library import get_session

    sess = get_session(library_session_id)
    if sess is None:
        return set()
    return set(sess.video_ids)


def _collect_uploaded_videos(
    allowed_ids: set[str] | None = None,
) -> list[tuple[str, str, float]]:
    """Return [(file_id, display_filename, duration_seconds)] for uploaded videos."""
    upload_root = settings.upload_dir.resolve()
    if not upload_root.exists():
        return []

    items: list[tuple[str, str, float]] = []
    for root, dirnames, filenames in os.walk(upload_root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fname in filenames:
            ext = Path(fname).suffix.lower()
            if ext not in settings.allowed_extensions:
                continue
            file_path = Path(root) / fname
            rel_path = file_path.relative_to(upload_root).as_posix()
            file_id = str(uuid.uuid5(uuid.NAMESPACE_URL, rel_path))
            if allowed_ids is not None and file_id not in allowed_ids:
                continue
            meta = read_video_meta(file_id)
            title = meta.get("title")
            display_name = f"{title}.mp4" if isinstance(title, str) and title else fname
            duration = probe_video_duration(file_path, file_id) or 0.0
            items.append((file_id, display_name, duration))
    return items


@dataclass
class _TimelineNode:
    file_id: str
    filename: str
    scene_id: str
    ev: _DedupedEvent
    global_time: float
    comp_id: int | None


@dataclass
class _SolvedCollection:
    ocr_by_id: dict[str, OCRExtractionResult]
    scenes_by_video: dict[str, list[SceneInterval]]
    scene_events: dict[str, list[_DedupedEvent]]
    scene_edges: list[tuple[str, str, float, float]]
    scene_solved: dict[str, tuple[float, float, bool]]
    segments_by_video: dict[str, list[SyncedSceneSegment]]
    all_anchors: list[OCRAnchorMatch]
    video_anchor_counts: dict[str, int]
    scene_comp_map: dict[str, int]
    transcript_by_id: dict[str, TranscriptionResult] = field(default_factory=dict)
    video_ocr_anchor_counts: dict[str, int] = field(default_factory=dict)
    video_stt_anchor_counts: dict[str, int] = field(default_factory=dict)
    proximity_intervals: list[AudioProximityInterval] = field(default_factory=list)


def _resolve_video_scenes(file_id: str, duration: float) -> list[SceneInterval]:
    loaded = load_scenes_result(file_id)
    if loaded and loaded.scenes:
        return loaded.scenes
    eff_dur = round(max(0.0, duration), 3)
    return [
        SceneInterval(
            scene_id=f"{file_id}:s000",
            index=0,
            src_start=0.0,
            src_end=eff_dur,
            duration_seconds=eff_dur,
            detection_method="single_cut",
        )
    ]


def normalize_collection_with_session_lexicon(
    video_all_events: dict[str, list[_DedupedEvent]],
    scene_events: dict[str, list[_DedupedEvent]] | None = None,
) -> dict[str, str]:
    """Two-pass unsupervised session vocabulary normalizer (players & advancements/quests).

    Pass 1 discovers canonical spellings supported by >= 2 distinct videos at high confidence.
    Pass 2 snaps noisy OCR variants onto the learned canonical tokens without hardcoded lists.
    """
    if len(video_all_events) < 2:
        return {}

    player_obs: dict[str, list[tuple[str, float]]] = defaultdict(list)
    adv_obs: dict[str, list[tuple[str, float]]] = defaultdict(list)

    for vid, evs in video_all_events.items():
        for ev in evs:
            kind, player, payload = _parse_minecraft_event(ev.text, ev.norm_text)
            if player and len(player) >= 3:
                player_obs[player].append((vid, ev.confidence))
            if kind == "advancement" and payload and len(payload) >= 4:
                adv_obs[payload].append((vid, ev.confidence))

    def _build_canonical_map(obs_map: dict[str, list[tuple[str, float]]], min_ratio: float) -> dict[str, str]:
        keys = sorted(obs_map.keys())
        n = len(keys)
        parent = list(range(n))

        def find_k(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(n):
            for j in range(i + 1, n):
                if SequenceMatcher(None, keys[i], keys[j]).ratio() >= min_ratio:
                    ri, rj = find_k(i), find_k(j)
                    if ri != rj:
                        parent[rj] = ri

        clusters: dict[int, list[str]] = defaultdict(list)
        for i, k in enumerate(keys):
            clusters[find_k(i)].append(k)

        mapping: dict[str, str] = {}
        for group in clusters.values():
            distinct_vids = {vid for variant in group for vid, _ in obs_map[variant]}
            if len(distinct_vids) < 2:
                continue

            def _score(variant: str) -> tuple[int, float, int, int]:
                items = obs_map[variant]
                v_cnt = len({v for v, _ in items})
                avg_c = sum(c for _, c in items) / max(1, len(items))
                has_digit_typo = -1 if any(d in variant for d in "01359") and any(c.isalpha() for c in variant) else 0
                return (v_cnt, round(avg_c, 3), has_digit_typo, len(items))

            canonical = max(group, key=_score)
            best_conf = max(c for _, c in obs_map[canonical])
            if best_conf < 0.80:
                continue
            for variant in group:
                if variant != canonical:
                    mapping[variant] = canonical
        return mapping

    player_map = _build_canonical_map(player_obs, min_ratio=0.76)
    adv_map = _build_canonical_map(adv_obs, min_ratio=0.75)
    if not player_map and not adv_map:
        return {}

    def _apply_to_event(ev: _DedupedEvent) -> None:
        kind, player, payload = _parse_minecraft_event(ev.text, ev.norm_text)
        updated_text = ev.text
        changed = False
        if player and player in player_map:
            canon_p = player_map[player]
            updated_text = re.sub(re.escape(player), canon_p, updated_text, count=1, flags=re.IGNORECASE)
            changed = True
        if kind == "advancement" and payload and payload in adv_map:
            canon_a = adv_map[payload]
            updated_text = re.sub(re.escape(payload), canon_a, updated_text, count=1, flags=re.IGNORECASE)
            changed = True
        if changed:
            ev.text = updated_text
            norm = normalize_ocr_text(updated_text)
            if norm:
                ev.norm_text = norm
                ev.tokens = {tok for tok in norm.split() if len(tok) >= 2} or ev.tokens

    for evs in video_all_events.values():
        for ev in evs:
            _apply_to_event(ev)
    if scene_events is not None:
        for evs in scene_events.values():
            for ev in evs:
                _apply_to_event(ev)

    return {**player_map, **adv_map}


def _clamp_events_to_assigned_scenes(
    events: list[OCRTextEvent],
    scenes: list[SceneInterval],
) -> list[OCRTextEvent]:
    """Ensure persisted OCR events never leak backward across their assigned scene's src_start."""
    if not events or not scenes:
        return events
    scene_by_id = {s.scene_id: s for s in scenes}
    clamped: list[OCRTextEvent] = []
    for ev in events:
        if ev.scene_id and ev.scene_id in scene_by_id:
            sc = scene_by_id[ev.scene_id]
            if ev.timestamp_seconds < sc.src_start:
                clamped.append(
                    ev.model_copy(
                        update={
                            "timestamp_seconds": round(sc.src_start, 3),
                            "scene_relative_seconds": 0.0,
                        }
                    )
                )
                continue
        clamped.append(ev)
    return clamped


def _dedupe_events_by_scene(
    file_id: str,
    events: list[OCRTextEvent],
    scenes: list[SceneInterval],
) -> dict[str, list[_DedupedEvent]]:
    """Group OCR events by scene_id, resetting lingering-message dedup cleanly across cuts."""
    grouped_raw: dict[str, list[OCRTextEvent]] = defaultdict(list)
    for ev in events:
        sid = ev.scene_id
        if not sid or not any(s.scene_id == sid for s in scenes):
            matched = find_scene_for_timestamp(scenes, ev.timestamp_seconds)
            sid = matched.scene_id if matched else f"{file_id}:s000"
        grouped_raw[sid].append(ev)

    per_scene: dict[str, list[_DedupedEvent]] = {}
    global_freq: dict[str, int] = defaultdict(int)
    for scene in scenes:
        ded = dedupe_ocr_events(grouped_raw.get(scene.scene_id, []))
        per_scene[scene.scene_id] = ded
        for item in ded:
            global_freq[item.norm_text] += 1

    # Suppress persistent HUD labels that repeat across many separate scenes/cuts
    hud_cutoff = max(4, len(scenes) + 1) if len(scenes) > 2 else 4
    for sid, items in per_scene.items():
        per_scene[sid] = [item for item in items if global_freq[item.norm_text] <= hud_cutoff]
    return per_scene


def _split_conflicting_scenes(
    scenes: list[SceneInterval],
    anchor_targets: list[tuple[float, float]],
    per_scene_events: dict[str, list[_DedupedEvent]],
    scene_anchor_counts: dict[str, int],
    drift_threshold: float = 2.5,
    min_split_gap_seconds: float = 4.0,
    stt_only_timestamps: list[float] | None = None,
) -> list[SceneInterval]:
    """Split scenes spanning undetected cuts while ignoring cut-boundary lingering reads and single outliers."""
    if not scenes or len(anchor_targets) < 2:
        return scenes

    stt_only_list = stt_only_timestamps or []

    def _is_stt_only_target(t_loc: float) -> bool:
        return any(abs(t_loc - st) <= 0.6 for st in stt_only_list)

    grouped_targets: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for t_local, t_global in anchor_targets:
        sc = find_scene_for_timestamp(scenes, t_local)
        if sc is not None:
            grouped_targets[sc.scene_id].append((t_local, t_global))

    split_any = False
    new_scenes: list[SceneInterval] = []
    for sc in scenes:
        sc_tgts = sorted(grouped_targets.get(sc.scene_id, []), key=lambda item: item[0])
        if len(sc_tgts) < 2:
            new_scenes.append(sc)
            continue

        # Identify cut-boundary lingering timestamps in this scene so they cannot force a fake split
        sc_evs = per_scene_events.get(sc.scene_id, [])
        lingering_times = [
            ev.timestamp_seconds for ev in sc_evs if getattr(ev, "is_cut_boundary_lingering", False)
        ]

        def _is_lingering_target(t_loc: float) -> bool:
            if sc.index > 0 and (t_loc - sc.src_start) <= 1.0:
                return any(abs(t_loc - lt) <= 0.6 for lt in lingering_times)
            return False

        live_tgts = [(t_loc, g_loc) for t_loc, g_loc in sc_tgts if not _is_lingering_target(t_loc)]
        if len(live_tgts) < 2:
            new_scenes.append(sc)
            continue

        # Median-centered outlier guard: only suppress a single isolated spike that is
        # sandwiched inside agreeing anchors or closer than min_split_gap_seconds;
        # a monotone step change at either end of the scene reflects an undetected cut
        # (unless it is a single uncorroborated STT-only outlier).
        if len(live_tgts) >= 3:
            offs = sorted(g - t for t, g in live_tgts)
            med_off = offs[len(offs) // 2]
            deviations = [abs((g - t) - med_off) for t, g in live_tgts]
            outlier_idxs = [i for i, dev in enumerate(deviations) if dev > drift_threshold]
            inliers = [tgt for tgt, dev in zip(live_tgts, deviations) if dev <= drift_threshold]
            if len(outlier_idxs) == 1 and len(inliers) >= 2:
                oi = outlier_idxs[0]
                ot = live_tgts[oi][0]
                is_endpoint_step = (
                    not _is_stt_only_target(ot)
                    and (
                        (oi == 0 and (live_tgts[1][0] - ot) >= min_split_gap_seconds)
                        or (oi == len(live_tgts) - 1 and (ot - live_tgts[-2][0]) >= min_split_gap_seconds)
                    )
                )
                if not is_endpoint_step:
                    live_tgts = inliers

        split_points: list[float] = []
        grp_offs: list[float] = [live_tgts[0][1] - live_tgts[0][0]]
        prev_t = live_tgts[0][0]
        for idx in range(1, len(live_tgts)):
            t_loc, g_loc = live_tgts[idx]
            off = g_loc - t_loc
            grp_mean = sum(grp_offs) / len(grp_offs)
            gap_dt = t_loc - prev_t
            if abs(off - grp_mean) > drift_threshold and gap_dt >= min_split_gap_seconds:
                remaining = live_tgts[idx:]
                has_follow_support = len(remaining) >= 2 and all(
                    abs((rg - rt) - off) <= drift_threshold for rt, rg in remaining[:2]
                )
                is_clear_live_cut = (
                    not _is_stt_only_target(t_loc)
                    and (t_loc - sc.src_start) > 2.0
                    and not any(
                        abs((rg - rt) - grp_mean) <= drift_threshold for rt, rg in remaining[1:]
                    )
                )
                if has_follow_support or is_clear_live_cut:
                    split_t = round((prev_t + t_loc) / 2.0, 2)
                    if sc.src_start + 0.2 < split_t < sc.src_end - 0.2:
                        split_points.append(split_t)
                        grp_offs = [off]
                        prev_t = t_loc
                        continue
            grp_offs.append(off)
            prev_t = t_loc

        if not split_points:
            new_scenes.append(sc)
            continue

        split_any = True
        bounds = [sc.src_start] + split_points + [sc.src_end]
        orig_events = per_scene_events.pop(sc.scene_id, [])
        scene_anchor_counts.pop(sc.scene_id, None)

        subs: list[SceneInterval] = []
        for part_idx in range(len(bounds) - 1):
            s_start = round(bounds[part_idx], 2)
            s_end = round(bounds[part_idx + 1], 2)
            sub_id = f"{sc.scene_id}_p{part_idx}"
            sub = SceneInterval(
                scene_id=sub_id,
                index=sc.index,
                src_start=s_start,
                src_end=s_end,
                duration_seconds=round(max(0.01, s_end - s_start), 2),
                detection_method="anchor_split",
            )
            subs.append(sub)
            new_scenes.append(sub)
            per_scene_events[sub_id] = []
            scene_anchor_counts[sub_id] = 0

        for ev in orig_events:
            sub = find_scene_for_timestamp(subs, ev.timestamp_seconds)
            target_id = sub.scene_id if sub is not None else subs[-1].scene_id
            per_scene_events[target_id].append(ev)

        for t_loc, _ in sc_tgts:
            sub = find_scene_for_timestamp(subs, t_loc)
            target_id = sub.scene_id if sub is not None else subs[-1].scene_id
            scene_anchor_counts[target_id] += 1

    if split_any:
        for idx, sc in enumerate(new_scenes):
            sc.index = idx
    return new_scenes


def _consensus_scene_start(
    tgts: list[float],
    tolerance: float = 2.5,
    tiers: list[int] | None = None,
) -> float:
    """Return modal inlier mean of scene start estimates, prioritizing fine acoustic/STT inliers."""
    if len(tgts) == 1:
        return tgts[0]
    eff_tiers = tiers if tiers is not None and len(tiers) == len(tgts) else [0] * len(tgts)
    if len(tgts) == 2:
        if abs(tgts[0] - tgts[1]) <= tolerance:
            if eff_tiers[0] != eff_tiers[1]:
                return tgts[0] if eff_tiers[0] > eff_tiers[1] else tgts[1]
            return 0.5 * (tgts[0] + tgts[1])
        return tgts[0]

    indexed = sorted(zip(tgts, eff_tiers), key=lambda item: item[0])
    ordered = [x for x, _ in indexed]
    med = ordered[len(ordered) // 2]
    best_cluster: list[tuple[float, int]] = []
    for c in ordered:
        members = [(x, t) for x, t in indexed if abs(x - c) <= tolerance]
        if len(members) > len(best_cluster) or (
            len(members) == len(best_cluster)
            and abs(c - med) < abs((sum(x for x, _ in best_cluster) / len(best_cluster)) - med)
        ):
            best_cluster = members
    if not best_cluster:
        return med
    max_tier = max(t for _, t in best_cluster)
    fine_inliers = [x for x, t in best_cluster if t == max_tier]
    return sum(fine_inliers) / len(fine_inliers)


def _filter_lingering_anchor_targets(
    scenes: list[SceneInterval],
    anchor_targets: list[tuple[float, float]],
    per_scene_events: dict[str, list[_DedupedEvent]],
) -> list[tuple[float, float]]:
    """Drop cut-boundary lingering targets for scenes that already have non-lingering targets."""
    if not scenes or not anchor_targets:
        return anchor_targets
    grouped: dict[str, list[tuple[float, float, bool]]] = defaultdict(list)
    for t_local, t_global in anchor_targets:
        sc = find_scene_for_timestamp(scenes, t_local)
        if sc is None:
            continue
        ling_times = [
            ev.timestamp_seconds
            for ev in per_scene_events.get(sc.scene_id, [])
            if getattr(ev, "is_cut_boundary_lingering", False)
        ]
        is_ling = (
            sc.index > 0
            and (t_local - sc.src_start) <= 1.0
            and any(abs(t_local - lt) <= 0.6 for lt in ling_times)
        )
        grouped[sc.scene_id].append((t_local, t_global, is_ling))

    kept: list[tuple[float, float]] = []
    for items in grouped.values():
        non_ling = [(t, g) for t, g, ling in items if not ling]
        if non_ling:
            kept.extend(non_ling)
        else:
            kept.extend((t, g) for t, g, _ in items)
    kept.sort(key=lambda item: item[0])
    return kept


def _place_video_scenes(
    scenes: list[SceneInterval],
    anchor_targets: list[tuple[float, float]],
    macro_offset: float = 0.0,
    macro_conf: float = 0.0,
    is_synced: bool = False,
    anchor_precision_tiers: list[tuple[float, int]] | None = None,
) -> list[dict[str, Any]]:
    if not scenes:
        return []

    tier_lookup = anchor_precision_tiers or []

    def _precision_tier_for_local_time(t_local: float) -> int:
        best = 0
        for t_ref, tier in tier_lookup:
            if abs(t_local - t_ref) <= 0.6 and tier > best:
                best = tier
        return best

    target_starts: dict[str, list[float]] = defaultdict(list)
    target_tiers: dict[str, list[int]] = defaultdict(list)
    for t_local, t_global in anchor_targets:
        sc = find_scene_for_timestamp(scenes, t_local)
        if sc:
            target_starts[sc.scene_id].append(t_global - (t_local - sc.src_start))
            target_tiers[sc.scene_id].append(_precision_tier_for_local_time(t_local))

    anchored_scene_map = {
        sid: _consensus_scene_start(tgts, tiers=target_tiers[sid])
        for sid, tgts in target_starts.items()
    }
    anchored_indices = [idx for idx, s in enumerate(scenes) if s.scene_id in anchored_scene_map]

    placed: list[dict[str, Any]] = [{} for _ in scenes]
    if not anchored_indices:
        cur = macro_offset
        for idx, s in enumerate(scenes):
            g_s = round(cur, 3)
            g_e = round(g_s + s.duration_seconds, 3)
            placed[idx] = {
                "scene": s,
                "g_start": g_s,
                "g_end": g_e,
                "status": "estimated" if is_synced else "unmatched",
                "conf": macro_conf,
            }
            cur = g_e
        return placed

    k0 = anchored_indices[0]
    t0 = anchored_scene_map[scenes[k0].scene_id]
    dur_before = sum(scenes[j].duration_seconds for j in range(k0))
    cur = t0 - dur_before
    for j in range(k0):
        g_s = round(cur, 3)
        g_e = round(g_s + scenes[j].duration_seconds, 3)
        placed[j] = {
            "scene": scenes[j],
            "g_start": g_s,
            "g_end": g_e,
            "status": "estimated",
            "conf": macro_conf,
        }
        cur = g_e
    placed[k0] = {
        "scene": scenes[k0],
        "g_start": round(t0, 3),
        "g_end": round(t0 + scenes[k0].duration_seconds, 3),
        "status": "synced",
        "conf": macro_conf,
    }

    for p_idx in range(len(anchored_indices) - 1):
        ka = anchored_indices[p_idx]
        kb = anchored_indices[p_idx + 1]
        tb = anchored_scene_map[scenes[kb].scene_id]
        g_a_end = placed[ka]["g_end"]
        inter_dur = sum(scenes[j].duration_seconds for j in range(ka + 1, kb))
        slack = max(0.0, tb - (g_a_end + inter_dur))

        # Shift all unanchored intermediate scenes left so they play contiguously
        # immediately after ka; any jump-cut pause gap sits before kb.
        cur = g_a_end
        for j in range(ka + 1, kb):
            g_s = round(cur, 3)
            g_e = round(g_s + scenes[j].duration_seconds, 3)
            placed[j] = {
                "scene": scenes[j],
                "g_start": g_s,
                "g_end": g_e,
                "status": "estimated",
                "conf": macro_conf,
            }
            cur = g_e
        cur += slack
        if kb - ka == 1 and 0.0 < tb - cur <= 0.15:
            g_sb = cur
        else:
            g_sb = max(tb, cur)
        placed[kb] = {
            "scene": scenes[kb],
            "g_start": round(g_sb, 3),
            "g_end": round(g_sb + scenes[kb].duration_seconds, 3),
            "status": "synced",
            "conf": macro_conf,
        }

    k_last = anchored_indices[-1]
    cur = placed[k_last]["g_end"]
    for j in range(k_last + 1, len(scenes)):
        g_s = round(cur, 3)
        g_e = round(g_s + scenes[j].duration_seconds, 3)
        placed[j] = {
            "scene": scenes[j],
            "g_start": g_s,
            "g_end": g_e,
            "status": "estimated",
            "conf": macro_conf,
        }
        cur = g_e

    return placed


def _build_global_anchor_targets(
    ready_ids: list[str],
    pairwise_chains: dict[tuple[str, str], list[OCRAnchorMatch]],
    scenes_by_video: dict[str, list[SceneInterval]],
    solved_vids: dict[str, tuple[float, float, bool]],
) -> dict[str, list[tuple[float, float]]]:
    """Compute monotonic global anchor timestamps across arbitrary N-video graph topology.

    Eliminates greedy single-reference bottlenecks by clustering shared multi-perspective
    anchors into a causal DAG and applying elapsed real-world time invariants:
    dT >= max_{v in S}(t_v,j - t_v,i).
    """
    if not ready_ids or not pairwise_chains:
        return {}

    # Fast-path for 2-video pairs to preserve exact pairwise DP behavior
    if len(ready_ids) == 2:
        va, vb = ready_ids[0], ready_ids[1]
        chain = pairwise_chains.get((va, vb)) or pairwise_chains.get((vb, va))
        if chain:
            is_a_first = (va, vb) in pairwise_chains
            ref_scenes_a = scenes_by_video.get(va, [])
            ref_scenes_b = scenes_by_video.get(vb, [])
            targets: dict[str, list[tuple[float, float]]] = defaultdict(list)

            is_uncut_a = len(ref_scenes_a) <= 1
            is_uncut_b = len(ref_scenes_b) <= 1

            if is_uncut_a:
                for a in chain:
                    ta = a.time_a_seconds if is_a_first else a.time_b_seconds
                    tb = a.time_b_seconds if is_a_first else a.time_a_seconds
                    targets[va].append((ta, ta))
                    targets[vb].append((tb, ta))
                return targets
            elif is_uncut_b:
                for a in chain:
                    ta = a.time_a_seconds if is_a_first else a.time_b_seconds
                    tb = a.time_b_seconds if is_a_first else a.time_a_seconds
                    targets[va].append((ta, tb))
                    targets[vb].append((tb, tb))
                return targets
            else:
                g_anchors = [chain[0].time_a_seconds if is_a_first else chain[0].time_b_seconds]
                for idx in range(1, len(chain)):
                    prev_c = chain[idx - 1]
                    curr_c = chain[idx]
                    dt_a = max(
                        0.0,
                        (curr_c.time_a_seconds - prev_c.time_a_seconds)
                        if is_a_first
                        else (curr_c.time_b_seconds - prev_c.time_b_seconds),
                    )
                    dt_b = max(
                        0.0,
                        (curr_c.time_b_seconds - prev_c.time_b_seconds)
                        if is_a_first
                        else (curr_c.time_a_seconds - prev_c.time_a_seconds),
                    )
                    g_anchors.append(g_anchors[-1] + max(dt_a, dt_b))

                for a, g_t in zip(chain, g_anchors):
                    ta = a.time_a_seconds if is_a_first else a.time_b_seconds
                    tb = a.time_b_seconds if is_a_first else a.time_a_seconds
                    targets[va].append((ta, g_t))
                    targets[vb].append((tb, g_t))
                return targets

    # N >= 3 videos: Multi-Perspective Anchor Graph Optimization
    # Cluster by matched event identity (source + time proximity + content-token overlap) so co-occurring lines never collapse.
    ObsKey = tuple[str, float, int]
    canon_obs: dict[str, list[tuple[float, str, set[str], str, str, ObsKey]]] = defaultdict(list)

    def get_canonical_obs(vid: str, t: float, raw_text: str, source: str = "ocr") -> ObsKey:
        if source == "stt":
            norm = " ".join(re.findall(r"[a-z0-9]+", raw_text.lower()))
            tokens = {
                tok
                for tok in norm.split()
                if len(tok) >= 3 and tok not in STT_STOPWORDS
            }
        else:
            norm = normalize_ocr_text(raw_text)
            tokens = {tok for tok in norm.split() if len(tok) >= 2}
        for existing_t, ex_norm, ex_toks, ex_raw, ex_src, key in canon_obs[vid]:
            if ex_src != source:
                continue
            if source == "stt":
                if abs(existing_t - t) <= 2.5 and tokens and ex_toks:
                    shared = len(tokens & ex_toks)
                    union = max(1, len(tokens | ex_toks))
                    if shared >= 2 or (shared / union) >= 0.45:
                        return key
            elif (
                abs(existing_t - t) <= 2.0
                and _text_similarity(norm, ex_norm, tokens, ex_toks, raw_a=raw_text, raw_b=ex_raw) >= 0.78
            ):
                return key
        key: ObsKey = (vid, round(t, 3), len(canon_obs[vid]))
        canon_obs[vid].append((t, norm, tokens, raw_text, source, key))
        return key

    parent: dict[ObsKey, ObsKey] = {}

    def find_p(x: ObsKey) -> ObsKey:
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find_p(parent[x])
        return parent[x]

    def union_p(x: ObsKey, y: ObsKey) -> None:
        rx, ry = find_p(x), find_p(y)
        if rx != ry:
            parent[rx] = ry

    raw_match_edges: list[tuple[ObsKey, ObsKey, str, str, float, float, float]] = []
    for (va, vb), chain in pairwise_chains.items():
        for m in chain:
            oa = get_canonical_obs(va, m.time_a_seconds, m.text_a, source=m.source)
            ob = get_canonical_obs(vb, m.time_b_seconds, m.text_b, source=m.source)
            union_p(oa, ob)
            if m.acoustic_refined:
                edge_w = 2.0 * m.similarity
            elif m.source == "ocr":
                edge_w = 1.5 * m.similarity
            else:
                edge_w = 1.0 * m.similarity
            raw_match_edges.append(
                (oa, ob, va, vb, m.time_a_seconds, m.time_b_seconds, edge_w)
            )

    # Resolve simultaneous local timestamps per cluster by propagating exact pairwise deltas
    # (time_a - time_b) across the cluster graph so word-start shifts between pairs never inject drift.
    cluster_ref_times: dict[ObsKey, dict[str, float]] = defaultdict(dict)
    for vid, items in canon_obs.items():
        for t, _, _, _, _, key in items:
            r = find_p(key)
            if vid not in cluster_ref_times[r] or t < cluster_ref_times[r][vid]:
                cluster_ref_times[r][vid] = t

    cluster_edges: dict[ObsKey, dict[str, list[tuple[str, float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    cluster_video_weight: dict[ObsKey, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for oa, ob, va, vb, ta, tb, ew in raw_match_edges:
        r = find_p(oa)
        delta_ab = ta - tb
        cluster_edges[r][va].append((vb, -delta_ab, ew))
        cluster_edges[r][vb].append((va, delta_ab, ew))
        cluster_video_weight[r][va] += ew
        cluster_video_weight[r][vb] += ew

    clusters_by_root: dict[ObsKey, dict[str, float]] = {}
    for r, ref_map in cluster_ref_times.items():
        adj = cluster_edges.get(r)
        if not adj or len(ref_map) <= 1:
            clusters_by_root[r] = dict(ref_map)
            continue
        seed_vid = max(
            ref_map.keys(),
            key=lambda v: (cluster_video_weight[r].get(v, 0.0), -ref_map[v], v),
        )
        resolved: dict[str, float] = {seed_vid: ref_map[seed_vid]}
        queue: deque[str] = deque([seed_vid])
        while queue:
            u = queue.popleft()
            # Prefer highest-weight outgoing edges first
            for nxt, step_dt, _ in sorted(adj.get(u, ()), key=lambda item: -item[2]):
                if nxt not in resolved:
                    resolved[nxt] = resolved[u] + step_dt
                    queue.append(nxt)
        # Fallback for any isolated vertex if present
        for v, lt in ref_map.items():
            resolved.setdefault(v, lt)
        min_t = min(resolved.values())
        if min_t < 0.0:
            resolved = {v: round(lt - min_t, 3) for v, lt in resolved.items()}
        else:
            resolved = {v: round(lt, 3) for v, lt in resolved.items()}
        clusters_by_root[r] = resolved

    if not clusters_by_root:
        return {}

    cluster_list = [dict(cl) for cl in clusters_by_root.values()]

    # Prune causal-inversion outlier observations (e.g. a late chat scrollback re-read
    # on one POV pulling a 3-way cluster 20s forward and inverting order against intervening clusters).
    def _prune_causal_inversions(clusters: list[dict[str, float]]) -> list[dict[str, float]]:
        max_rounds = min(64, max(8, len(clusters)))
        for _ in range(max_rounds):
            contradictions: dict[tuple[int, str], int] = defaultdict(int)
            has_any = False
            n_c = len(clusters)
            for i in range(n_c):
                ci = clusters[i]
                if len(ci) < 2:
                    continue
                for j in range(i + 1, n_c):
                    cj = clusters[j]
                    if len(cj) < 2:
                        continue
                    shared = ci.keys() & cj.keys()
                    if len(shared) < 2:
                        continue
                    deltas = {v: cj[v] - ci[v] for v in shared}
                    pos_vids = [v for v, d in deltas.items() if d > 0.5]
                    neg_vids = [v for v, d in deltas.items() if d < -1.5]
                    # Also detect symmetric reversal (cj much earlier on one video, later on another)
                    if not (pos_vids and neg_vids):
                        pos_vids = [v for v, d in deltas.items() if d > 1.5]
                        neg_vids = [v for v, d in deltas.items() if d < -0.5]
                    if pos_vids and neg_vids:
                        has_any = True
                        # Blame whichever side of the split is the minority (or both if 1 vs 1)
                        if len(pos_vids) < len(neg_vids):
                            offenders = pos_vids
                        elif len(neg_vids) < len(pos_vids):
                            offenders = neg_vids
                        else:
                            offenders = pos_vids + neg_vids
                        for v in offenders:
                            contradictions[(i, v)] += 1
                            contradictions[(j, v)] += 1
            if not has_any or not contradictions:
                break
            # Drop the single (cluster_idx, vid) causing the most causal inversions,
            # preferring to strip an outlier from a >=3-video cluster so its clean core survives.
            bad_ci, bad_v = max(
                contradictions.keys(),
                key=lambda key: (
                    contradictions[key],
                    1 if len(clusters[key[0]]) >= 3 else 0,
                    clusters[key[0]][key[1]],
                ),
            )
            clusters[bad_ci].pop(bad_v, None)
        return [cl for cl in clusters if len(cl) >= 2]

    cluster_list = _prune_causal_inversions(cluster_list)
    if not cluster_list:
        return {}

    # Estimate piecewise local offsets per video from neighboring clusters instead of a flat global offset
    video_cluster_points: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for cl in cluster_list:
        macro_projs = [solved_vids.get(v, (0.0, 0.0, False))[0] + lt for v, lt in cl.items()]
        base_g = sum(macro_projs) / max(1, len(macro_projs))
        for v, lt in cl.items():
            video_cluster_points[v].append((lt, base_g - lt))
    for v in video_cluster_points:
        video_cluster_points[v].sort(key=lambda item: item[0])

    def _local_piecewise_offset(vid: str, lt: float) -> float:
        pts = video_cluster_points.get(vid, [])
        if not pts:
            return solved_vids.get(vid, (0.0, 0.0, False))[0]
        if lt <= pts[0][0] or len(pts) == 1:
            return pts[0][1]
        if lt >= pts[-1][0]:
            return pts[-1][1]
        for idx in range(1, len(pts)):
            t0, o0 = pts[idx - 1]
            t1, o1 = pts[idx]
            if t0 <= lt <= t1:
                if abs(t1 - t0) < 1e-3:
                    return 0.5 * (o0 + o1)
                frac = (lt - t0) / (t1 - t0)
                return o0 + frac * (o1 - o0)
        return solved_vids.get(vid, (0.0, 0.0, False))[0]

    cluster_records: list[dict[str, Any]] = []
    for cl in cluster_list:
        proj_times = [_local_piecewise_offset(vid, lt) + lt for vid, lt in cl.items()]
        avg_proj = sum(proj_times) / len(proj_times) if proj_times else 0.0
        cluster_records.append({
            "obs": cl,
            "avg_proj": avg_proj,
            "videos": set(cl.keys()),
        })

    dag_edges: dict[int, dict[int, float]] = defaultdict(dict)
    for i in range(len(cluster_records)):
        obs_i = cluster_records[i]["obs"]
        for j in range(len(cluster_records)):
            if i == j:
                continue
            shared = cluster_records[i]["videos"] & cluster_records[j]["videos"]
            if shared:
                obs_j = cluster_records[j]["obs"]
                deltas = [obs_j[v] - obs_i[v] for v in shared]
                max_delta = max(deltas)
                min_delta = min(deltas)
                # Accept unanimous causal order (>0.5s) or a clear >=2.0s advance with no
                # contradictory >=2.0s reversal in another video (tolerating <=1.5s burst jitter).
                if min_delta > 0.5 or (max_delta >= 2.0 and min_delta >= -1.5):
                    dag_edges[i][j] = max(dag_edges[i].get(j, 0.0), max_delta)

    # Topologically sort clusters (Kahn's algorithm) so causal predecessors always precede successors
    n_cl = len(cluster_records)
    in_deg = [0] * n_cl
    for targets_map in dag_edges.values():
        for j in targets_map:
            in_deg[j] += 1

    remaining = set(range(n_cl))
    topo_order: list[int] = []
    while remaining:
        ready = sorted(
            (idx for idx in remaining if in_deg[idx] == 0),
            key=lambda idx: (cluster_records[idx]["avg_proj"], idx),
        )
        if ready:
            pick = ready[0]
        else:
            pick = min(remaining, key=lambda idx: (in_deg[idx], cluster_records[idx]["avg_proj"], idx))
        topo_order.append(pick)
        remaining.remove(pick)
        for nxt in dag_edges.get(pick, ()):
            if nxt in remaining:
                in_deg[nxt] -= 1

    emitted_before: list[int] = []
    global_cluster_times: dict[int, float] = {}
    for k in topo_order:
        preds = [p for p in emitted_before if k in dag_edges[p]]
        if preds:
            global_cluster_times[k] = max(global_cluster_times[p] + dag_edges[p][k] for p in preds)
        else:
            base = round(cluster_records[k]["avg_proj"], 3)
            if emitted_before:
                base = max(base, max(global_cluster_times[p] for p in emitted_before) + 1.0)
            global_cluster_times[k] = base
        emitted_before.append(k)

    # Reverse tightening pass: if a cluster sits artificially early relative to a causal successor
    # observed in the same continuous uncut scene, pull it forward up to min_j(T_j - w_ij).
    topo_pos = {idx: pos for pos, idx in enumerate(topo_order)}

    def _clusters_share_continuous_scene(ci: int, cj: int) -> bool:
        obs_i = cluster_records[ci]["obs"]
        obs_j = cluster_records[cj]["obs"]
        for v in cluster_records[ci]["videos"] & cluster_records[cj]["videos"]:
            scs = scenes_by_video.get(v, [])
            si = find_scene_for_timestamp(scs, obs_i[v])
            sj = find_scene_for_timestamp(scs, obs_j[v])
            if si is not None and sj is not None and si.scene_id == sj.scene_id:
                return True
        return False

    for i in reversed(topo_order):
        succs = [j for j in dag_edges.get(i, ()) if j in global_cluster_times and topo_pos[j] > topo_pos[i]]
        if not succs:
            continue
        if any(_clusters_share_continuous_scene(i, j) for j in succs):
            upper_bound = min(global_cluster_times[j] - dag_edges[i][j] for j in succs)
            if upper_bound > global_cluster_times[i] + 1.0:
                global_cluster_times[i] = round(upper_bound, 3)

    # Remove any spurious flat macro-offset constant while ensuring every anchored video starts >= 0
    min_lead_slack = min(
        (global_cluster_times[k] - lt for k, rec in enumerate(cluster_records) for lt in rec["obs"].values()),
        default=0.0,
    )
    if abs(min_lead_slack) > 1e-3:
        for k in global_cluster_times:
            global_cluster_times[k] = round(global_cluster_times[k] - min_lead_slack, 3)

    anchor_targets_by_video: dict[str, list[tuple[float, float]]] = defaultdict(list)
    cluster_support_by_video: dict[str, list[tuple[float, float, int]]] = defaultdict(list)
    for k, rec in enumerate(cluster_records):
        gt = round(global_cluster_times[k], 3)
        sup = len(rec["obs"])
        for vid, lt in rec["obs"].items():
            cluster_support_by_video[vid].append((round(lt, 3), gt, sup))

    for vid in cluster_support_by_video:
        cluster_support_by_video[vid].sort(key=lambda item: item[0])
        cleaned_with_sup: list[tuple[float, float, int]] = []
        for lt, gt, sup in cluster_support_by_video[vid]:
            if cleaned_with_sup:
                prev_lt, prev_gt, prev_sup = cleaned_with_sup[-1]
                if abs(lt - prev_lt) < 0.5:
                    if sup > prev_sup:
                        cleaned_with_sup[-1] = (lt, gt, sup)
                    continue
                if gt < prev_gt - 1.5 and (lt - prev_lt) <= 2.5:
                    # Near-simultaneous arrival inversion across multi-POV bursts:
                    # keep the better-supported anchor rather than pushing gt far into the future.
                    if sup > prev_sup:
                        cleaned_with_sup[-1] = (lt, gt, sup)
                    continue
                gt = max(gt, prev_gt + max(0.1, lt - prev_lt))
            cleaned_with_sup.append((lt, round(gt, 3), sup))
        anchor_targets_by_video[vid] = [(lt, gt) for lt, gt, _ in cleaned_with_sup]

    return anchor_targets_by_video


def _eliminate_global_dead_air(
    placed_scenes: dict[str, list[dict[str, Any]]],
    min_gap_seconds: float = 0.01,
) -> None:
    """Collapse any timeline interval where zero videos have an active playing segment."""
    if len(placed_scenes) < 2:
        return
    sweep: list[tuple[float, int]] = []
    for plist in placed_scenes.values():
        for p in plist:
            if p["status"] not in ("synced", "estimated"):
                continue
            gs = float(p["g_start"])
            ge = float(p["g_end"])
            if ge > gs:
                sweep.append((gs, 1))
                sweep.append((ge, -1))
    if not sweep:
        return

    sweep.sort(key=lambda item: (item[0], -item[1]))
    dead_gaps: list[tuple[float, float]] = []
    active = 0
    prev_t: float | None = None
    for t, delta in sweep:
        if prev_t is not None and active == 0 and t - prev_t > min_gap_seconds:
            dead_gaps.append((prev_t, t))
        active += delta
        prev_t = t

    if not dead_gaps:
        return

    for plist in placed_scenes.values():
        for p in plist:
            gs = float(p["g_start"])
            ge = float(p["g_end"])
            cut = sum(ge_gap - gs_gap for gs_gap, ge_gap in dead_gaps if gs >= ge_gap - 1e-4)
            if cut > 0.0:
                p["g_start"] = round(gs - cut, 3)
                p["g_end"] = round(ge - cut, 3)


def _solve_collection_sync(
    target_ids: list[str],
    meta_by_id: dict[str, tuple[str, float]] | None = None,
) -> _SolvedCollection:
    ocr_by_id: dict[str, OCRExtractionResult] = {}
    transcript_by_id: dict[str, TranscriptionResult] = {}
    scenes_by_video: dict[str, list[SceneInterval]] = {}
    scene_events: dict[str, list[_DedupedEvent]] = {}
    video_all_events: dict[str, list[_DedupedEvent]] = {}

    for file_id in target_ids:
        ocr_res = load_ocr_result(file_id)
        transcript_res = load_transcript_result(file_id)
        if ocr_res is None and transcript_res is None:
            continue
        if ocr_res is not None:
            ocr_by_id[file_id] = ocr_res
        if transcript_res is not None:
            transcript_by_id[file_id] = transcript_res

        fallback_dur = meta_by_id[file_id][1] if meta_by_id and file_id in meta_by_id else 0.0
        ocr_dur = ocr_res.duration_seconds if ocr_res is not None else 0.0
        stt_dur = transcript_res.duration_seconds if transcript_res is not None else 0.0
        eff_dur = max(ocr_dur, stt_dur, fallback_dur)
        scenes = _resolve_video_scenes(file_id, eff_dur)
        scenes_by_video[file_id] = scenes

        raw_events = _clamp_events_to_assigned_scenes(
            ocr_res.events if ocr_res is not None else [],
            scenes,
        )
        ded_by_scene = _dedupe_events_by_scene(file_id, raw_events, scenes)
        for scene in scenes:
            scene_events[scene.scene_id] = ded_by_scene.get(scene.scene_id, [])
        video_all_events[file_id] = dedupe_ocr_events(raw_events)

    ready_ids = [fid for fid in target_ids if fid in ocr_by_id or fid in transcript_by_id]
    ocr_ready_ids = [fid for fid in ready_ids if fid in ocr_by_id]
    if len(ocr_ready_ids) >= 2:
        normalize_collection_with_session_lexicon(
            {fid: video_all_events[fid] for fid in ocr_ready_ids},
            scene_events=scene_events,
        )

    stt_words_by_id: dict[str, list[SpokenWord]] = {
        fid: extract_spoken_words(tr)
        for fid, tr in transcript_by_id.items()
    }
    stt_durations_by_id: dict[str, float] = {
        fid: max(
            tr.duration_seconds,
            scenes_by_video[fid][-1].src_end if scenes_by_video.get(fid) else 0.0,
        )
        for fid, tr in transcript_by_id.items()
    }
    stt_spec_by_id = compute_token_specificity(stt_words_by_id, durations_by_video=stt_durations_by_id)
    stt_index_by_id: dict[str, TranscriptIndex] = {
        fid: build_transcript_index(
            words,
            scenes=scenes_by_video.get(fid),
            duration_seconds=stt_durations_by_id.get(fid, 0.0),
        )
        for fid, words in stt_words_by_id.items()
    }

    video_path_map = build_video_path_map()
    audio_sources: dict[str, tuple[Path, bool]] = {}
    audio_tracks: dict[str, Any] = {}
    for fid in ready_ids:
        src = resolve_audio_source(fid, video_path_map)
        if src is not None:
            audio_sources[fid] = src
    if len(audio_sources) >= 2:
        for fid, src in audio_sources.items():
            track = load_full_audio_track(src[0], src[1])
            if track is not None:
                audio_tracks[fid] = track

    video_macro_edges: list[tuple[str, str, float, float]] = []
    all_anchors: list[OCRAnchorMatch] = []
    video_anchor_counts: dict[str, int] = defaultdict(int)
    video_ocr_anchor_counts: dict[str, int] = defaultdict(int)
    video_stt_anchor_counts: dict[str, int] = defaultdict(int)
    scene_anchor_counts: dict[str, int] = defaultdict(int)
    pairwise_chains: dict[tuple[str, str], list[OCRAnchorMatch]] = {}

    # 1. Monotonic pairwise consensus across OCR events and Whisper STT dialogue
    for i in range(len(ready_ids)):
        va = ready_ids[i]
        for j in range(i + 1, len(ready_ids)):
            vb = ready_ids[j]
            stt_cands: list[STTPairwiseCandidate] = []
            if va in stt_index_by_id and vb in stt_index_by_id:
                stt_cands = find_stt_lexical_candidates(
                    va,
                    stt_words_by_id[va],
                    stt_spec_by_id.get(va, {}),
                    vb,
                    stt_words_by_id[vb],
                    stt_spec_by_id.get(vb, {}),
                    index_a=stt_index_by_id[va],
                    index_b=stt_index_by_id[vb],
                )
            off_ab, conf_ab, anchs = estimate_pairwise_offset(
                va,
                video_all_events.get(va, []),
                vb,
                video_all_events.get(vb, []),
                stt_candidates=stt_cands,
            )
            if off_ab is not None and conf_ab > 0 and anchs:
                if va in audio_sources and vb in audio_sources and any(a.source == "stt" for a in anchs):
                    refined = refine_stt_chain_acoustically(
                        anchs,
                        audio_sources,
                        audio_tracks=audio_tracks,
                    )
                    if refined > 0:
                        new_off, new_conf = _summarize_pairwise_chain(anchs)
                        if new_off is not None and new_conf > 0:
                            off_ab, conf_ab = new_off, new_conf
                video_macro_edges.append((va, vb, off_ab, conf_ab))
                pairwise_chains[(va, vb)] = anchs
                for a in anchs:
                    sa = find_scene_for_timestamp(scenes_by_video[va], a.time_a_seconds)
                    sb = find_scene_for_timestamp(scenes_by_video[vb], a.time_b_seconds)
                    a.scene_a_id = sa.scene_id if sa else f"{va}:s000"
                    a.scene_b_id = sb.scene_id if sb else f"{vb}:s000"
                    scene_anchor_counts[a.scene_a_id] += 1
                    scene_anchor_counts[a.scene_b_id] += 1
                    if a.source == "stt":
                        video_stt_anchor_counts[va] += 1
                        video_stt_anchor_counts[vb] += 1
                    else:
                        video_ocr_anchor_counts[va] += 1
                        video_ocr_anchor_counts[vb] += 1
                all_anchors.extend(anchs)
                video_anchor_counts[va] += len(anchs)
                video_anchor_counts[vb] += len(anchs)

    # 2. Solve global video offsets
    solved_vids = solve_global_offsets(ready_ids, video_macro_edges)
    video_comp = _component_map(ready_ids, video_macro_edges)

    # 3. Compute global anchor timestamps across connected videos via Anchor Graph Optimization
    anchor_targets_by_video = _build_global_anchor_targets(
        ready_ids=ready_ids,
        pairwise_chains=pairwise_chains,
        scenes_by_video=scenes_by_video,
        solved_vids=solved_vids,
    )

    # Identify local anchor timestamps supported only by STT (no nearby OCR anchor) so single
    # isolated STT outliers cannot trigger spurious internal scene splits.
    ocr_times_by_video: dict[str, list[float]] = defaultdict(list)
    stt_times_by_video: dict[str, list[float]] = defaultdict(list)
    precision_tiers_by_video: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for a in all_anchors:
        if a.source == "stt":
            stt_times_by_video[a.video_a_id].append(a.time_a_seconds)
            stt_times_by_video[a.video_b_id].append(a.time_b_seconds)
            tier = 2 if a.acoustic_refined else 1
            precision_tiers_by_video[a.video_a_id].append((a.time_a_seconds, tier))
            precision_tiers_by_video[a.video_b_id].append((a.time_b_seconds, tier))
        else:
            ocr_times_by_video[a.video_a_id].append(a.time_a_seconds)
            ocr_times_by_video[a.video_b_id].append(a.time_b_seconds)

    stt_only_times_by_video: dict[str, list[float]] = {}
    for fid in ready_ids:
        ocr_ts = ocr_times_by_video.get(fid, [])
        stt_only_times_by_video[fid] = [
            st
            for st in stt_times_by_video.get(fid, [])
            if not any(abs(st - ot) <= 1.5 for ot in ocr_ts)
        ]

    # 4. Split scenes with conflicting internal anchors and place scenes for all videos
    placed_scenes: dict[str, list[dict[str, Any]]] = {}
    filtered_targets_by_video: dict[str, list[tuple[float, float]]] = {}
    is_solo_session = len(target_ids) == 1 and len(ready_ids) == 1
    for fid in ready_ids:
        macro_off, macro_conf, is_synced = solved_vids.get(fid, (0.0, 0.0, False))
        scenes = scenes_by_video.get(fid, [])
        if is_solo_session:
            # Solo video plays contiguously in real time with 0 pauses
            placed_scenes[fid] = [
                {
                    "scene": s,
                    "g_start": round(s.src_start, 3),
                    "g_end": round(s.src_end, 3),
                    "status": "synced",
                    "conf": 1.0,
                }
                for s in scenes
            ]
            filtered_targets_by_video[fid] = []
            continue
        targets = anchor_targets_by_video.get(fid, [])
        scenes = _split_conflicting_scenes(
            scenes,
            targets,
            scene_events,
            scene_anchor_counts,
            stt_only_timestamps=stt_only_times_by_video.get(fid),
        )
        scenes_by_video[fid] = scenes
        filtered_targets = _filter_lingering_anchor_targets(scenes, targets, scene_events)
        filtered_targets_by_video[fid] = filtered_targets
        placed_scenes[fid] = _place_video_scenes(
            scenes,
            filtered_targets,
            macro_offset=macro_off,
            macro_conf=macro_conf,
            is_synced=is_synced,
            anchor_precision_tiers=precision_tiers_by_video.get(fid),
        )

    # 4b. Acoustic continuation probe across unanchored jump-cut pause gaps:
    # Verify whether edge unanchored scenes next to a pause gap (>2s) still share identical/co-present
    # audio with another synced POV (e.g. a shared intro tail with no lexical/OCR anchor).
    if len(audio_sources) >= 2:
        def _probe_scene_at_global(
            vid: str,
            sc: SceneInterval,
            cand_g_start: float,
        ) -> float | None:
            src_v = audio_sources.get(vid)
            if src_v is None or sc.duration_seconds < 1.8:
                return None
            cand_g_end = cand_g_start + sc.duration_seconds
            cand_off = cand_g_start - sc.src_start
            best_hit: tuple[float, float] | None = None  # (snr, refined_g_start)
            for other_vid, other_plist in placed_scenes.items():
                if other_vid == vid or other_vid not in audio_sources:
                    continue
                src_o = audio_sources[other_vid]
                for op in other_plist:
                    if op["status"] not in ("synced", "estimated"):
                        continue
                    ov_s = max(cand_g_start, float(op["g_start"]))
                    ov_e = min(cand_g_end, float(op["g_end"]))
                    ov_dur = ov_e - ov_s
                    if ov_dur < 1.8:
                        continue
                    other_sc: SceneInterval = op["scene"]
                    other_off = float(op["g_start"]) - other_sc.src_start
                    start_v = ov_s - cand_off
                    start_o = ov_s - other_off
                    res = probe_scene_acoustic_continuation(
                        src_v,
                        start_v,
                        src_o,
                        start_o,
                        ov_dur,
                        track_a=audio_tracks.get(vid),
                        track_b=audio_tracks.get(other_vid),
                    )
                    if res is None:
                        continue
                    lag_sec, snr = res
                    # Positive lag means audio arrives later in vid than other_vid, so vid's true
                    # global start is earlier by lag_sec: (ov_s - cand_off) + lag -> other's ov_s.
                    refined_g_start = round(cand_g_start - lag_sec, 3)
                    if best_hit is None or snr > best_hit[0]:
                        best_hit = (snr, refined_g_start)
            return best_hit[1] if best_hit is not None else None

        for fid in ready_ids:
            if fid not in audio_sources:
                continue
            plist = placed_scenes.get(fid, [])
            if len(plist) < 2:
                continue
            added_targets: list[tuple[float, float]] = []
            added_tiers: list[tuple[float, int]] = []
            probed_indices: set[int] = set()

            for idx in range(1, len(plist)):
                gap = float(plist[idx]["g_start"]) - float(plist[idx - 1]["g_end"])
                if gap <= 2.0:
                    continue

                # Forward walk: check if unanchored scenes at idx, idx+1, ... actually continue plist[idx-1]
                cur_prev_end = float(plist[idx - 1]["g_end"])
                k = idx
                while k < len(plist) and plist[k]["status"] == "estimated" and k not in probed_indices:
                    probed_indices.add(k)
                    sc_k: SceneInterval = plist[k]["scene"]
                    refined_gs = _probe_scene_at_global(fid, sc_k, cur_prev_end)
                    if refined_gs is None:
                        break
                    # Ensure monotonic placement without overlapping previous segment or jumping past next synced
                    refined_gs = max(cur_prev_end, refined_gs)
                    mid_local = round(sc_k.src_start + 0.5 * sc_k.duration_seconds, 3)
                    mid_global = round(refined_gs + 0.5 * sc_k.duration_seconds, 3)
                    added_targets.append((mid_local, mid_global))
                    added_tiers.append((mid_local, 2))
                    scene_anchor_counts[sc_k.scene_id] += 1
                    cur_prev_end = round(refined_gs + sc_k.duration_seconds, 3)
                    k += 1

                # Backward walk: check if unanchored scenes at idx-1, idx-2, ... actually belong right before plist[idx]
                cur_next_start = float(plist[idx]["g_start"])
                k = idx - 1
                while k >= 0 and plist[k]["status"] == "estimated" and k not in probed_indices:
                    probed_indices.add(k)
                    sc_k = plist[k]["scene"]
                    cand_gs = cur_next_start - sc_k.duration_seconds
                    if k > 0 and cand_gs < float(plist[k - 1]["g_end"]) - 0.1:
                        break
                    refined_gs = _probe_scene_at_global(fid, sc_k, cand_gs)
                    if refined_gs is None:
                        break
                    mid_local = round(sc_k.src_start + 0.5 * sc_k.duration_seconds, 3)
                    mid_global = round(refined_gs + 0.5 * sc_k.duration_seconds, 3)
                    added_targets.append((mid_local, mid_global))
                    added_tiers.append((mid_local, 2))
                    scene_anchor_counts[sc_k.scene_id] += 1
                    cur_next_start = refined_gs
                    k -= 1

            if added_targets:
                macro_off, macro_conf, is_synced = solved_vids.get(fid, (0.0, 0.0, False))
                merged_targets = sorted(filtered_targets_by_video[fid] + added_targets, key=lambda item: item[0])
                merged_tiers = precision_tiers_by_video.get(fid, []) + added_tiers
                placed_scenes[fid] = _place_video_scenes(
                    scenes_by_video[fid],
                    merged_targets,
                    macro_offset=macro_off,
                    macro_conf=macro_conf,
                    is_synced=is_synced,
                    anchor_precision_tiers=merged_tiers,
                )

    for a in all_anchors:
        sa = find_scene_for_timestamp(scenes_by_video.get(a.video_a_id, []), a.time_a_seconds)
        sb = find_scene_for_timestamp(scenes_by_video.get(a.video_b_id, []), a.time_b_seconds)
        if sa is not None:
            a.scene_a_id = sa.scene_id
        if sb is not None:
            a.scene_b_id = sb.scene_id

    _eliminate_global_dead_air(placed_scenes)

    # 5. Global normalization (shift so the earliest synced video segment starts at T=0.0)
    all_placed_items = [p for plist in placed_scenes.values() for p in plist]
    synced_items = [p for p in all_placed_items if p["status"] in ("synced", "estimated")]
    ref_items = synced_items if synced_items else all_placed_items
    min_g = min((p["g_start"] for p in ref_items), default=0.0)
    shift = -min_g if ref_items else 0.0

    segments_by_video: dict[str, list[SyncedSceneSegment]] = {}
    solved_scene_map: dict[str, tuple[float, float, bool]] = {}
    scene_comp_map: dict[str, int] = {}

    for fid in target_ids:
        plist = placed_scenes.get(fid, [])
        built: list[SyncedSceneSegment] = []
        for p in plist:
            s: SceneInterval = p["scene"]
            norm_start = round(p["g_start"] + shift, 3)
            norm_end = round(p["g_end"] + shift, 3)
            seg_off = round(norm_start - s.src_start, 3)
            built.append(
                SyncedSceneSegment(
                    scene_id=s.scene_id,
                    index=s.index,
                    src_start=round(s.src_start, 3),
                    src_end=round(s.src_end, 3),
                    duration_seconds=round(s.duration_seconds, 3),
                    global_start=norm_start,
                    global_end=norm_end,
                    offset_seconds=seg_off,
                    sync_status=p["status"],
                    confidence=p["conf"],
                    matched_anchor_count=scene_anchor_counts.get(s.scene_id, 0),
                )
            )
            solved_scene_map[s.scene_id] = (seg_off, p["conf"], p["status"] in ("synced", "estimated"))
            scene_comp_map[s.scene_id] = video_comp.get(fid, 0)
        segments_by_video[fid] = built

    proximity_intervals: list[AudioProximityInterval] = []
    if len(audio_tracks) >= 2:
        raw_prox = detect_audio_proximity_intervals(segments_by_video, audio_tracks)
        proximity_intervals = [AudioProximityInterval(**item) for item in raw_prox]
    audio_tracks.clear()

    return _SolvedCollection(
        ocr_by_id=ocr_by_id,
        scenes_by_video=scenes_by_video,
        scene_events=scene_events,
        scene_edges=video_macro_edges,
        scene_solved=solved_scene_map,
        segments_by_video=segments_by_video,
        all_anchors=all_anchors,
        video_anchor_counts=video_anchor_counts,
        scene_comp_map=scene_comp_map,
        transcript_by_id=transcript_by_id,
        video_ocr_anchor_counts=dict(video_ocr_anchor_counts),
        video_stt_anchor_counts=dict(video_stt_anchor_counts),
        proximity_intervals=proximity_intervals,
    )


def _component_map(video_ids: list[str], edges: list[tuple[str, str, float, float]]) -> dict[str, int]:
    adj: dict[str, list[str]] = defaultdict(list)
    for a, b, _, _ in edges:
        adj[a].append(b)
        adj[b].append(a)
    comp: dict[str, int] = {}
    cid = 0
    for vid in video_ids:
        if vid in comp or vid not in adj:
            continue
        queue = deque([vid])
        comp[vid] = cid
        while queue:
            curr = queue.popleft()
            for nxt in adj[curr]:
                if nxt not in comp:
                    comp[nxt] = cid
                    queue.append(nxt)
        cid += 1
    return comp


def _build_global_timeline_for_ids(
    indexed_ids: list[str],
    meta_by_id: dict[str, tuple[str, float]],
    solved_state: _SolvedCollection | None = None,
    timeline_tolerance_seconds: float = 6.0,
) -> GlobalTimeline:
    if solved_state is None:
        solved_state = _solve_collection_sync(indexed_ids, meta_by_id=meta_by_id)

    ready_ids = [fid for fid in indexed_ids if fid in solved_state.ocr_by_id]
    nodes: list[_TimelineNode] = []
    video_offsets: dict[str, float] = {}

    for fid in ready_ids:
        segments = solved_state.segments_by_video.get(fid, [])
        active_segs = [s for s in segments if s.sync_status in ("synced", "estimated")]
        video_offsets[fid] = active_segs[0].offset_seconds if active_segs else 0.0

        meta_entry = meta_by_id.get(fid)
        filename = (
            meta_entry[0]
            if meta_entry is not None
            else Path(solved_state.ocr_by_id[fid].input_video_path).name or f"{fid}.mp4"
        )

        for seg in segments:
            if seg.sync_status == "unmatched":
                continue
            comp_id = solved_state.scene_comp_map.get(seg.scene_id)
            if comp_id is None and seg.sync_status == "estimated":
                # Inherit connected component from synced neighbor
                neighbor_cids = [
                    solved_state.scene_comp_map[s.scene_id]
                    for s in segments
                    if s.scene_id in solved_state.scene_comp_map
                ]
                comp_id = neighbor_cids[0] if neighbor_cids else None
            for ev in solved_state.scene_events.get(seg.scene_id, []):
                nodes.append(
                    _TimelineNode(
                        file_id=fid,
                        filename=filename,
                        scene_id=seg.scene_id,
                        ev=ev,
                        global_time=seg.offset_seconds + ev.timestamp_seconds,
                        comp_id=comp_id,
                    )
                )

    n_nodes = len(nodes)
    parent = list(range(n_nodes))
    cluster_videos: list[set[str]] = [{nodes[i].file_id} for i in range(n_nodes)]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n_nodes):
        ni = nodes[i]
        if ni.comp_id is None:
            continue
        for j in range(i + 1, n_nodes):
            nj = nodes[j]
            if nj.file_id == ni.file_id or nj.comp_id != ni.comp_id:
                continue
            if abs(ni.global_time - nj.global_time) > timeline_tolerance_seconds:
                continue
            if _text_similarity(
                ni.ev.norm_text,
                nj.ev.norm_text,
                ni.ev.tokens,
                nj.ev.tokens,
                raw_a=ni.ev.text,
                raw_b=nj.ev.text,
            ) < 0.78:
                continue
            ri, rj = find(i), find(j)
            if ri != rj and not (cluster_videos[ri] & cluster_videos[rj]):
                parent[rj] = ri
                cluster_videos[ri] |= cluster_videos[rj]

    groups: dict[int, list[_TimelineNode]] = defaultdict(list)
    for i in range(n_nodes):
        groups[find(i)].append(nodes[i])

    entries: list[GlobalTimelineEntry] = []
    for cluster in groups.values():
        if len(cluster) < 2:
            continue
        canonical = max(cluster, key=lambda n: (n.ev.weight, n.ev.confidence, len(n.ev.text)))
        global_ts = round(sum(n.global_time for n in cluster) / len(cluster), 2)

        matches: list[GlobalTimelineVideoMatch] = []
        for n in sorted(cluster, key=lambda item: (item.global_time, item.file_id)):
            sim = _text_similarity(
                n.ev.norm_text,
                canonical.ev.norm_text,
                n.ev.tokens,
                canonical.ev.tokens,
                raw_a=n.ev.text,
                raw_b=canonical.ev.text,
            )
            matches.append(
                GlobalTimelineVideoMatch(
                    file_id=n.file_id,
                    filename=n.filename,
                    scene_id=n.scene_id,
                    local_timestamp_seconds=round(n.ev.timestamp_seconds, 2),
                    global_timestamp_seconds=round(n.global_time, 2),
                    matched_text=n.ev.text,
                    confidence=round(n.ev.confidence, 3),
                    similarity=round(sim, 3),
                )
            )

        video_ids = [m.file_id for m in matches]
        sig = f"{global_ts:.1f}|{canonical.ev.norm_text}|{'|'.join(sorted(video_ids))}"
        entry_id = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:12]
        entries.append(
            GlobalTimelineEntry(
                entry_id=entry_id,
                canonical_text=canonical.ev.text,
                normalized_text=canonical.ev.norm_text,
                global_timestamp_seconds=global_ts,
                video_count=len(matches),
                video_ids=video_ids,
                videos=matches,
            )
        )

    entries.sort(key=lambda e: (e.global_timestamp_seconds, e.normalized_text))
    return GlobalTimeline(
        total_videos_indexed=len(ready_ids),
        indexed_video_ids=ready_ids,
        video_offsets=video_offsets,
        total_matching_entries=len(entries),
        entries=entries,
    )


def _persist_global_timeline(
    timeline: GlobalTimeline,
    library_session_id: str | None = None,
) -> None:
    out_path = global_timeline_path(library_session_id)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(timeline.model_dump_json(indent=2), encoding="utf-8")


def add_video_to_global_timeline(
    file_id: str,
    library_session_id: str | None = None,
) -> GlobalTimeline:
    """Incrementally add/update a single video in the persisted OCR timeline."""
    ocr_res = load_ocr_result(file_id)
    if ocr_res is None:
        raise FileNotFoundError(f"No OCR records found for video '{file_id}'.")

    allowed_ids = _resolve_session_filter(library_session_id)
    with _timeline_lock():
        existing = load_global_timeline(library_session_id)
        indexed_ids = list(existing.indexed_video_ids) if existing else []
        if file_id not in indexed_ids and (allowed_ids is None or file_id in allowed_ids):
            indexed_ids.append(file_id)
        active_ids = [
            vid
            for vid in indexed_ids
            if (allowed_ids is None or vid in allowed_ids) and find_latest_ocr_file(vid) is not None
        ]
        meta_by_id = {fid: (name, dur) for fid, name, dur in _collect_uploaded_videos(allowed_ids)}
        timeline = _build_global_timeline_for_ids(active_ids, meta_by_id)
        _persist_global_timeline(timeline, library_session_id)
        return timeline


def rebuild_global_timeline(library_session_id: str | None = None) -> GlobalTimeline:
    """Rebuild global_timeline.json across uploaded videos (or a single session's videos) with OCR records."""
    allowed_ids = _resolve_session_filter(library_session_id)
    with _timeline_lock():
        videos_meta = _collect_uploaded_videos(allowed_ids)
        meta_by_id = {fid: (name, dur) for fid, name, dur in videos_meta}
        ready_ids = [fid for fid, _, _ in videos_meta if find_latest_ocr_file(fid) is not None]
        timeline = _build_global_timeline_for_ids(ready_ids, meta_by_id)
        _persist_global_timeline(timeline, library_session_id)
        return timeline


def compute_ocr_sync_manifest(library_session_id: str | None = None) -> SyncManifest:
    """Compute cross-video & per-scene offsets from OCR records and persist sync_manifest.json."""
    allowed_ids = _resolve_session_filter(library_session_id)
    with _timeline_lock():
        videos_meta = _collect_uploaded_videos(allowed_ids)
        target_ids = [fid for fid, _, _ in videos_meta]
        meta_by_id = {fid: (name, dur) for fid, name, dur in videos_meta}

        solved_state = _solve_collection_sync(target_ids, meta_by_id=meta_by_id)

        entries: list[VideoSyncEntry] = []
        global_duration = 0.0
        synced_count = 0

        for file_id, display_name, duration in videos_meta:
            has_ocr = file_id in solved_state.ocr_by_id
            has_stt = file_id in solved_state.transcript_by_id
            segments = solved_state.segments_by_video.get(file_id, [])
            synced_segs = [s for s in segments if s.sync_status in ("synced", "estimated")]

            if not (has_ocr or has_stt):
                status: Literal["synced", "unmatched", "pending"] = "pending"
                rep_offset = 0.0
                rep_conf = 0.0
            elif synced_segs:
                status = "synced"
                synced_count += 1
                rep_offset = segments[0].offset_seconds if segments else (synced_segs[0].offset_seconds if synced_segs else 0.0)
                rep_conf = round(max(s.confidence for s in synced_segs), 3)
            else:
                status = "unmatched"
                rep_offset = segments[0].offset_seconds if segments else 0.0
                rep_conf = 0.0

            ocr_dur = solved_state.ocr_by_id[file_id].duration_seconds if has_ocr else 0.0
            stt_dur = solved_state.transcript_by_id[file_id].duration_seconds if has_stt else 0.0
            eff_dur = duration or ocr_dur or stt_dur
            if segments:
                global_duration = max(global_duration, segments[-1].global_end)
            else:
                global_duration = max(global_duration, rep_offset + eff_dur)

            entries.append(
                VideoSyncEntry(
                    file_id=file_id,
                    filename=display_name,
                    offset_seconds=rep_offset,
                    duration_seconds=round(eff_dur, 2),
                    sync_status=status,
                    confidence=rep_conf,
                    ocr_event_count=solved_state.ocr_by_id[file_id].total_events if has_ocr else 0,
                    matched_anchor_count=solved_state.video_anchor_counts.get(file_id, 0),
                    ocr_anchor_count=solved_state.video_ocr_anchor_counts.get(file_id, 0),
                    stt_anchor_count=solved_state.video_stt_anchor_counts.get(file_id, 0),
                    scene_count=len(segments),
                    segments=segments,
                )
            )

        ocr_anchors = sorted(
            (a for a in solved_state.all_anchors if a.source != "stt"),
            key=lambda a: (-a.similarity, a.time_a_seconds),
        )
        stt_anchors = sorted(
            (a for a in solved_state.all_anchors if a.source == "stt"),
            key=lambda a: (-a.similarity, a.time_a_seconds),
        )
        ocr_cap = min(len(ocr_anchors), 70)
        stt_cap = min(len(stt_anchors), 100 - ocr_cap)
        if ocr_cap + stt_cap < 100 and len(ocr_anchors) > ocr_cap:
            ocr_cap = min(len(ocr_anchors), 100 - stt_cap)
        selected_anchors = ocr_anchors[:ocr_cap] + stt_anchors[:stt_cap]
        selected_anchors.sort(key=lambda a: (0 if a.source != "stt" else 1, -a.similarity, a.time_a_seconds))

        manifest = SyncManifest(
            global_duration_seconds=round(global_duration, 2),
            synced_count=synced_count,
            total_videos=len(entries),
            videos=entries,
            anchors=selected_anchors,
            proximity_intervals=solved_state.proximity_intervals,
        )

        out_path = sync_manifest_path(library_session_id)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

        ready_ids = [fid for fid in target_ids if fid in solved_state.ocr_by_id]
        timeline = _build_global_timeline_for_ids(
            ready_ids,
            meta_by_id,
            solved_state=solved_state,
        )
        _persist_global_timeline(timeline, library_session_id)

        return manifest
