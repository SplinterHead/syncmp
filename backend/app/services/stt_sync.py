import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from backend.app.config import settings
from backend.app.services.scene_detect import SceneInterval
from backend.app.services.stt import SegmentTiming, TranscriptionResult

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_BRACKET_NOTE_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*|♪+")

_NUMBER_WORD_MAP: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
    "hundred": "100",
    "thousand": "1000",
}

_TENS_DIGITS: frozenset[str] = frozenset({"20", "30", "40", "50", "60", "70", "80", "90"})
_ONES_DIGITS: frozenset[str] = frozenset({"1", "2", "3", "4", "5", "6", "7", "8", "9"})

# Common English function words and conversational fillers that recur across
# episodes and must never anchor spoken dialogue alignment on their own.
STT_STOPWORDS: frozenset[str] = frozenset(
    {
        "0", "1", "2", "3", "a", "about", "above", "actually", "after", "again",
        "against", "ah", "aah", "all", "also", "am", "an", "and", "any", "are",
        "arent", "as", "at", "aw", "away", "back", "bad", "basically", "be",
        "because", "been", "before", "being", "below", "best", "better", "big",
        "bit", "both", "bro", "but", "by", "bye", "came", "can", "cant", "come",
        "coming", "cool", "could", "couldnt", "did", "didnt", "do", "does",
        "doesnt", "doing", "done", "dont", "down", "dude", "each", "else",
        "enough", "even", "ever", "every", "fine", "for", "from", "funny",
        "gave", "get", "gets", "getting", "give", "go", "goes", "going",
        "gonna", "good", "got", "gotta", "great", "guy", "guys", "had", "has",
        "have", "havent", "he", "hed", "hell", "hello", "her", "here", "heres",
        "hers", "hes", "hey", "hi", "him", "his", "hm", "hmm", "hmmm", "how",
        "hows", "i", "id", "if", "ill", "im", "in", "into", "is", "isnt", "it",
        "its", "ive", "just", "keep", "kinda", "know", "left", "let", "lets",
        "like", "literally", "little", "lol", "look", "looking", "looks", "lot",
        "made", "make", "makes", "man", "many", "may", "maybe", "me", "mean",
        "might", "more", "most", "much", "must", "my", "nah", "need", "never",
        "new", "nice", "no", "nope", "not", "nothing", "now", "of", "off", "oh",
        "ok", "okay", "old", "omg", "on", "once", "one", "only", "ooh", "or",
        "other", "our", "out", "over", "own", "please", "pretty", "probably",
        "put", "quite", "really", "right", "said", "same", "saw", "say",
        "saying", "says", "see", "seeing", "seem", "seems", "she", "shes",
        "should", "shouldnt", "since", "so", "some", "something", "sometimes",
        "sorry", "sorta", "still", "stuff", "such", "sure", "take", "taking",
        "tell", "than", "thank", "thanks", "that", "thats", "the", "their",
        "them", "then", "there", "theres", "these", "they", "theyd", "theyll",
        "theyre", "theyve", "thing", "things", "think", "thinking", "this",
        "those", "though", "three", "through", "time", "to", "today",
        "together", "told", "too", "took", "try", "trying", "two", "uh", "uhh",
        "um", "umm", "up", "us", "use", "used", "using", "very", "wait",
        "wanna", "want", "wanted", "wants", "was", "wasnt", "way", "we", "wed",
        "well", "went", "were", "werent", "weve", "what", "whats", "when",
        "where", "which", "while", "who", "whoa", "whos", "why", "will", "with",
        "without", "wont", "word", "work", "would", "wouldnt", "wow", "ya",
        "yeah", "yep", "yes", "yet", "you", "youd", "youll", "your", "youre",
        "yours", "youve",
    }
)
_STT_STOPWORDS = STT_STOPWORDS

_HALLUCINATION_PHRASES: tuple[str, ...] = (
    "thank you for watching",
    "thank you all for watching",
    "thanks for watching",
    "subscribe to my channel",
    "dont forget to subscribe",
    "like and subscribe",
    "see you in the next",
    "subtitles by",
    "transcribed by",
)

# Solo YouTube intros and outros are recorded independently across POVs and often
# share series titles / episode numbers that must not lock separate recordings together.
_INTRO_OUTRO_PHRASES: tuple[str, ...] = (
    "welcome back to",
    "hello everyone welcome",
    "hey guys welcome",
    "welcome to episode",
    "hope you enjoyed",
    "hope you guys enjoyed",
    "see you next time",
    "see you guys next",
    "in todays episode",
    "this episode of",
    "last episode we",
    "previous episode",
    "leave a like",
)

_INTRO_BOUNDARY_SECONDS = 20.0
_OUTRO_BOUNDARY_SECONDS = 25.0
_MIN_DURATION_FOR_BOUNDARY_GUARD = 90.0


@dataclass(frozen=True)
class SpokenWord:
    index: int
    raw: str
    token: str
    phonetic: str
    start: float
    end: float
    probability: float
    is_stopword: bool


@dataclass(frozen=True)
class TranscriptIndex:
    words: list[SpokenWord]
    duration_seconds: float
    word_scene_ids: list[str | None]
    content_indices: list[int]
    pair_seeds: dict[tuple[str, str], list[int]]
    ngram_seeds: dict[tuple[str, str, str, str], list[int]]
    max_fanout: int


@dataclass(frozen=True)
class STTPairwiseCandidate:
    video_a_id: str
    video_b_id: str
    time_a_seconds: float
    time_b_seconds: float
    text_a: str
    text_b: str
    similarity: float
    vote_weight: float
    matched_content_count: int
    matched_word_count: int
    specificity: float
    is_boundary_intro_outro: bool = False


def find_latest_transcript_file(file_id: str) -> Path | None:
    """Locate the newest non-empty transcript.json produced for a video file_id."""
    if not settings.processing_dir.exists():
        return None
    matches = [
        p
        for p in settings.processing_dir.rglob(f"{file_id}/transcript.json")
        if p.is_file() and p.stat().st_size > 0
    ]
    if not matches:
        return None
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0]


def load_transcript_result(file_id: str) -> TranscriptionResult | None:
    """Load the latest Whisper STT transcript JSON for a video if present and valid."""
    path = find_latest_transcript_file(file_id)
    if not path:
        return None
    try:
        return TranscriptionResult.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _phonetic_key(token: str) -> str:
    """Compact English phonetic skeleton to tolerate Whisper cross-mic homophones."""
    if len(token) < 4 or token.isdigit():
        return ""
    s = token
    # Fold common English digraphs / silent prefixes before stripping interior vowels
    if s.startswith(("kn", "gn", "pn", "wr")):
        s = s[1:]
    s = (
        s.replace("ph", "f")
        .replace("gh", "")
        .replace("ck", "k")
        .replace("qu", "kw")
        .replace("sh", "x")
        .replace("ch", "x")
        .replace("th", "t")
        .replace("wh", "w")
        .replace("dg", "j")
        .replace("ci", "si")
        .replace("ce", "se")
        .replace("cy", "sy")
        .replace("c", "k")
        .replace("q", "k")
        .replace("z", "s")
        .replace("v", "f")
    )
    if not s:
        return ""
    out = [s[0]]
    vowels = set("aeiouy")
    for ch in s[1:]:
        if ch in vowels:
            continue
        if ch != out[-1]:
            out.append(ch)
    key = "".join(out)
    return key if len(key) >= 3 else ""


def _normalize_word_tokens(raw_text: str) -> list[str]:
    cleaned = _BRACKET_NOTE_RE.sub(" ", raw_text.lower())
    cleaned = cleaned.replace("'", "").replace("\u2019", "")
    parts = [p for p in _NON_ALNUM_RE.split(cleaned) if p]
    return [_NUMBER_WORD_MAP.get(p, p) for p in parts]


def _is_hallucinated_segment(seg: SegmentTiming) -> bool:
    norm = " ".join(_normalize_word_tokens(seg.text))
    if not norm:
        return True
    if any(phrase in norm for phrase in _HALLUCINATION_PHRASES):
        if not seg.words:
            return True
        avg_prob = sum(w.probability for w in seg.words) / max(1, len(seg.words))
        if avg_prob < 0.72:
            return True
    return False


def _segment_word_items(seg: SegmentTiming) -> list[tuple[str, float, float, float]]:
    if seg.words:
        return [
            (w.word, float(w.start), float(w.end), float(w.probability))
            for w in seg.words
            if w.word and w.word.strip()
        ]
    raw_parts = [p for p in seg.text.strip().split() if p]
    if not raw_parts:
        return []
    span = max(0.05, float(seg.end) - float(seg.start))
    step = span / len(raw_parts)
    return [
        (
            part,
            float(seg.start) + i * step,
            float(seg.start) + (i + 1) * step,
            0.75,
        )
        for i, part in enumerate(raw_parts)
    ]


def extract_spoken_words(transcript: TranscriptionResult) -> list[SpokenWord]:
    """Flatten Whisper segments into normalized chronologically ordered words."""
    words: list[SpokenWord] = []
    for seg in transcript.segments:
        if _is_hallucinated_segment(seg):
            continue
        for raw_word, w_start, w_end, prob in _segment_word_items(seg):
            if prob < 0.12:
                continue
            tokens = _normalize_word_tokens(raw_word)
            if not tokens:
                continue
            t0 = max(0.0, w_start)
            t1 = max(t0, w_end)
            piece_dur = (t1 - t0) / len(tokens)
            for k, tok in enumerate(tokens):
                s_k = t0 + k * piece_dur
                e_k = t0 + (k + 1) * piece_dur

                # Merge compound spoken tens + ones (e.g. "thirty" + "two" -> "32")
                if (
                    words
                    and words[-1].token in _TENS_DIGITS
                    and tok in _ONES_DIGITS
                    and (s_k - words[-1].end) <= 0.6
                ):
                    prev = words[-1]
                    combined_tok = str(int(prev.token) + int(tok))
                    words[-1] = SpokenWord(
                        index=prev.index,
                        raw=f"{prev.raw} {raw_word.strip()}",
                        token=combined_tok,
                        phonetic="",
                        start=prev.start,
                        end=max(prev.end, e_k),
                        probability=min(prev.probability, max(0.0, min(1.0, prob))),
                        is_stopword=False,
                    )
                    continue

                is_stop = tok in STT_STOPWORDS or (len(tok) < 3 and not tok.isdigit())
                # Collapse rapid Whisper stutter loops on filler/short tokens (e.g. "you you you")
                if (
                    len(words) >= 2
                    and words[-1].token == tok
                    and words[-2].token == tok
                    and (t0 - words[-2].start) <= 1.5
                ):
                    continue
                if words and is_stop and words[-1].token == tok and (t0 - words[-1].start) <= 0.35:
                    continue

                words.append(
                    SpokenWord(
                        index=len(words),
                        raw=raw_word.strip(),
                        token=tok,
                        phonetic="" if is_stop else _phonetic_key(tok),
                        start=s_k,
                        end=e_k,
                        probability=max(0.0, min(1.0, prob)),
                        is_stopword=is_stop,
                    )
                )
    return words


def _is_boundary_time(t: float, duration: float) -> bool:
    if duration < _MIN_DURATION_FOR_BOUNDARY_GUARD:
        return False
    return t <= _INTRO_BOUNDARY_SECONDS or t >= (duration - _OUTRO_BOUNDARY_SECONDS)


def compute_token_specificity(
    words_by_video: dict[str, list[SpokenWord]],
    durations_by_video: dict[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute per-video lexical specificity weights in (0, 1] with cross-video intro/outro IDF decay."""
    doc_freq: Counter[str] = Counter()
    boundary_doc_freq: Counter[str] = Counter()
    num_videos = max(1, len(words_by_video))

    for vid, words in words_by_video.items():
        dur = (
            durations_by_video.get(vid, 0.0)
            if durations_by_video
            else (words[-1].end if words else 0.0)
        )
        seen_all: set[str] = set()
        seen_boundary: set[str] = set()
        for w in words:
            if w.is_stopword:
                continue
            seen_all.add(w.token)
            if _is_boundary_time(w.start, dur):
                seen_boundary.add(w.token)
        for tok in seen_all:
            doc_freq[tok] += 1
        for tok in seen_boundary:
            boundary_doc_freq[tok] += 1

    specs: dict[str, dict[str, float]] = {}
    for vid, words in words_by_video.items():
        counts = Counter(w.token for w in words if not w.is_stopword)
        vid_spec: dict[str, float] = {}
        for tok, cnt in counts.items():
            # Within-video TF decay: tokens repeated 1..3 times stay ~1.0; repetitive topic words decay.
            tf_weight = 1.0 / math.log2(2.0 + max(0, cnt - 3) * 0.65)
            # Cross-video intro/outro boilerplate decay: words shared in multiple solo intros/outros
            # (e.g. "episode", "series", "season") cannot act as full-weight anchors.
            boundary_penalty = 0.45 if num_videos >= 2 and boundary_doc_freq[tok] >= 2 else 1.0
            # Gentle collection IDF for large multi-POV sessions when a word is ubiquitous + frequent
            idf_factor = 1.0
            if num_videos >= 4 and doc_freq[tok] >= max(3, int(0.8 * num_videos)) and cnt >= 4:
                idf_factor = 0.80
            vid_spec[tok] = round(tf_weight * boundary_penalty * idf_factor, 4)
        specs[vid] = vid_spec
    return specs


def build_transcript_index(
    words: list[SpokenWord],
    scenes: list[SceneInterval] | None = None,
    duration_seconds: float = 0.0,
) -> TranscriptIndex:
    """Pre-build reusable content-word pair and 4-gram inverted indices for a video transcript."""
    eff_dur = max(duration_seconds, words[-1].end if words else 0.0)

    # Map every word index to its containing scene_id in O(W + S)
    word_scene_ids: list[str | None] = [None] * len(words)
    if scenes:
        ordered_scenes = sorted(scenes, key=lambda s: s.src_start)
        s_idx = 0
        n_scenes = len(ordered_scenes)
        for i, w in enumerate(words):
            t = w.start
            while s_idx + 1 < n_scenes and t >= ordered_scenes[s_idx].src_end:
                s_idx += 1
            sc = ordered_scenes[s_idx]
            if sc.src_start <= t <= sc.src_end + 1e-3:
                word_scene_ids[i] = sc.scene_id

    content_indices = [w.index for w in words if not w.is_stopword]

    pair_seeds: dict[tuple[str, str], list[int]] = defaultdict(list)
    for k, idx1 in enumerate(content_indices):
        w1 = words[idx1]
        sc1 = word_scene_ids[idx1]
        for jump in (1, 2):
            if k + jump >= len(content_indices):
                break
            idx2 = content_indices[k + jump]
            w2 = words[idx2]
            if sc1 is not None and word_scene_ids[idx2] != sc1:
                break
            if w2.start - w1.start <= 3.5 and w1.token != w2.token:
                pair_seeds[(w1.token, w2.token)].append(idx1)

    ngram_seeds: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
    for i in range(len(words) - 3):
        win = words[i : i + 4]
        if win[-1].start - win[0].start > 3.5:
            continue
        sc0 = word_scene_ids[i]
        if sc0 is not None and any(word_scene_ids[i + m] != sc0 for m in (1, 2, 3)):
            continue
        content_toks = [w.token for w in win if not w.is_stopword]
        if len(content_toks) >= 2 and sum(len(t) for t in content_toks) >= 7:
            ngram_seeds[(win[0].token, win[1].token, win[2].token, win[3].token)].append(i)

    max_fanout = max(12, len(words) // 150)
    return TranscriptIndex(
        words=words,
        duration_seconds=eff_dur,
        word_scene_ids=word_scene_ids,
        content_indices=content_indices,
        pair_seeds=pair_seeds,
        ngram_seeds=ngram_seeds,
        max_fanout=max_fanout,
    )


def _token_match_score(
    wa: SpokenWord,
    wb: SpokenWord,
    spec_a: dict[str, float],
    spec_b: dict[str, float],
) -> tuple[float, bool]:
    """Return (score, is_match) between two SpokenWord instances for local alignment."""
    if wa.token == wb.token:
        if wa.is_stopword:
            return 0.70, True
        spec = min(spec_a.get(wa.token, 1.0), spec_b.get(wb.token, 1.0))
        return 1.50 + 1.00 * spec, True

    if not wa.is_stopword and not wb.is_stopword and len(wa.token) >= 4 and len(wb.token) >= 4:
        if (
            abs(len(wa.token) - len(wb.token)) <= 2
            and (wa.token[0] == wb.token[0] or wa.token[:2] == wb.token[:2])
        ):
            ratio = SequenceMatcher(None, wa.token, wb.token).ratio()
            if ratio >= 0.80:
                spec = min(spec_a.get(wa.token, 1.0), spec_b.get(wb.token, 1.0))
                return 1.05 + 0.60 * spec, True

        if wa.phonetic and wa.phonetic == wb.phonetic:
            spec = min(spec_a.get(wa.token, 1.0), spec_b.get(wb.token, 1.0))
            return 0.95 + 0.50 * spec, True

    return -1.35, False


def _extract_local_slice(
    words: list[SpokenWord],
    center_idx: int,
    *,
    word_scene_ids: list[str | None] | None = None,
    max_back_words: int = 3,
    max_forward_words: int = 15,
    max_back_seconds: float = 1.5,
    max_forward_seconds: float = 6.5,
    max_silence_gap: float = 2.2,
) -> list[SpokenWord]:
    if not words:
        return []
    center_scene = word_scene_ids[center_idx] if word_scene_ids else None
    start_idx = center_idx
    anchor_t = words[center_idx].start
    steps_back = 0
    while start_idx > 0 and steps_back < max_back_words:
        if center_scene is not None and word_scene_ids and word_scene_ids[start_idx - 1] != center_scene:
            break
        prev_w = words[start_idx - 1]
        cur_w = words[start_idx]
        if cur_w.start - prev_w.end > max_silence_gap:
            break
        if anchor_t - prev_w.start > max_back_seconds:
            break
        start_idx -= 1
        steps_back += 1

    end_idx = center_idx + 1
    steps_fwd = 0
    while end_idx < len(words) and steps_fwd < max_forward_words:
        if center_scene is not None and word_scene_ids and word_scene_ids[end_idx] != center_scene:
            break
        prev_w = words[end_idx - 1]
        nxt_w = words[end_idx]
        if nxt_w.start - prev_w.end > max_silence_gap:
            break
        if nxt_w.start - anchor_t > max_forward_seconds:
            break
        end_idx += 1
        steps_fwd += 1

    return words[start_idx:end_idx]


def _align_local_windows(
    slice_a: list[SpokenWord],
    slice_b: list[SpokenWord],
    spec_a: dict[str, float],
    spec_b: dict[str, float],
) -> tuple[list[tuple[SpokenWord, SpokenWord]], int, int] | None:
    """Run Smith-Waterman local word alignment and return aligned pairs + local span lengths."""
    na, nb = len(slice_a), len(slice_b)
    if na < 3 or nb < 3:
        return None

    dp = [[0.0] * (nb + 1) for _ in range(na + 1)]
    move = [[0] * (nb + 1) for _ in range(na + 1)]  # 0=stop, 1=diag, 2=up(skip a), 3=left(skip b)

    best_score = 0.0
    best_i = 0
    best_j = 0

    for i in range(1, na + 1):
        wa = slice_a[i - 1]
        gap_a = -0.55 if wa.is_stopword else -1.25
        for j in range(1, nb + 1):
            wb = slice_b[j - 1]
            gap_b = -0.55 if wb.is_stopword else -1.25
            sub_score, matched = _token_match_score(wa, wb, spec_a, spec_b)
            cand_diag = dp[i - 1][j - 1] + sub_score if matched else dp[i - 1][j - 1] - 1.35
            cand_up = dp[i - 1][j] + gap_a
            cand_left = dp[i][j - 1] + gap_b

            val = 0.0
            dir_code = 0
            if cand_diag > val:
                val = cand_diag
                dir_code = 1
            if cand_up > val:
                val = cand_up
                dir_code = 2
            if cand_left > val:
                val = cand_left
                dir_code = 3
            dp[i][j] = val
            move[i][j] = dir_code
            if val > best_score:
                best_score = val
                best_i = i
                best_j = j

    if best_score <= 0.0:
        return None

    pairs: list[tuple[SpokenWord, SpokenWord]] = []
    i, j = best_i, best_j
    min_i, min_j = best_i, best_j
    while i > 0 and j > 0 and move[i][j] != 0:
        m = move[i][j]
        if m == 1:
            wa, wb = slice_a[i - 1], slice_b[j - 1]
            _, matched = _token_match_score(wa, wb, spec_a, spec_b)
            if matched:
                pairs.append((wa, wb))
                min_i = i - 1
                min_j = j - 1
            i -= 1
            j -= 1
        elif m == 2:
            i -= 1
        else:
            j -= 1

    if not pairs:
        return None

    pairs.reverse()
    span_len_a = max(1, best_i - min_i)
    span_len_b = max(1, best_j - min_j)
    return pairs, span_len_a, span_len_b


def _evaluate_aligned_utterance(
    video_a_id: str,
    video_b_id: str,
    aligned_pairs: list[tuple[SpokenWord, SpokenWord]],
    span_len_a: int,
    span_len_b: int,
    spec_a: dict[str, float],
    spec_b: dict[str, float],
    min_similarity: float,
    *,
    duration_a: float = 0.0,
    duration_b: float = 0.0,
) -> STTPairwiseCandidate | None:
    if len(aligned_pairs) < 3:
        return None

    # Trim leading/trailing stopword tails so segment-initial pause stretch cannot skew anchors
    while len(aligned_pairs) > 3 and (aligned_pairs[0][0].is_stopword or aligned_pairs[0][1].is_stopword):
        aligned_pairs = aligned_pairs[1:]
        span_len_a = max(len(aligned_pairs), span_len_a - 1)
        span_len_b = max(len(aligned_pairs), span_len_b - 1)
    while len(aligned_pairs) > 3 and (aligned_pairs[-1][0].is_stopword or aligned_pairs[-1][1].is_stopword):
        aligned_pairs = aligned_pairs[:-1]
        span_len_a = max(len(aligned_pairs), span_len_a - 1)
        span_len_b = max(len(aligned_pairs), span_len_b - 1)

    matched_words = len(aligned_pairs)
    content_pairs = [(wa, wb) for wa, wb in aligned_pairs if not wa.is_stopword and not wb.is_stopword]
    if len(content_pairs) < 2:
        return None

    unique_content: dict[str, float] = {}
    for wa, wb in content_pairs:
        s_val = min(spec_a.get(wa.token, 1.0), spec_b.get(wb.token, 1.0))
        prev = unique_content.get(wa.token, 0.0)
        if s_val > prev:
            unique_content[wa.token] = s_val

    unique_cnt = len(unique_content)
    total_content_chars = sum(len(tok) for tok in unique_content)
    specificity_sum = sum(unique_content.values())

    # Guard against short filler or overly common conversational loops
    if unique_cnt >= 3:
        if total_content_chars < 9 or specificity_sum < 1.85:
            return None
    elif unique_cnt == 2:
        if matched_words < 5 or total_content_chars < 11 or min(unique_content.values()) < 0.70 or specificity_sum < 1.55:
            return None
    else:
        return None

    first_wa, first_wb = aligned_pairs[0]
    last_wa, last_wb = aligned_pairs[-1]
    dur_a = max(0.0, last_wa.end - first_wa.start)
    dur_b = max(0.0, last_wb.end - first_wb.start)
    if abs(dur_a - dur_b) > max(1.6, 0.35 * max(dur_a, dur_b)):
        return None

    # Measure intra-utterance word-timestamp delta precision via MAD across content words
    delta_samples = sorted(wa.start - wb.start for wa, wb in content_pairs)
    mid = len(delta_samples) // 2
    median_delta = (
        delta_samples[mid]
        if len(delta_samples) % 2 == 1
        else 0.5 * (delta_samples[mid - 1] + delta_samples[mid])
    )
    abs_devs = sorted(abs(d - median_delta) for d in delta_samples)
    mad = abs_devs[len(abs_devs) // 2]
    if mad > 0.75:
        return None

    density = matched_words / max(span_len_a, span_len_b)
    if density < 0.60:
        return None

    phrase_a = " ".join(wa.raw for wa, _ in aligned_pairs)
    phrase_b = " ".join(wb.raw for _, wb in aligned_pairs)
    norm_joined_a = " ".join(wa.token for wa, _ in aligned_pairs)
    norm_joined_b = " ".join(wb.token for _, wb in aligned_pairs)

    if any(h in norm_joined_a or h in norm_joined_b for h in _HALLUCINATION_PHRASES):
        return None
    if any(p in norm_joined_a or p in norm_joined_b for p in _INTRO_OUTRO_PHRASES):
        return None

    exact_ratio = sum(1.0 if wa.token == wb.token else 0.85 for wa, wb in aligned_pairs) / matched_words
    sim = min(0.99, 0.65 * density + 0.35 * exact_ratio)
    if unique_cnt >= 4 and density >= 0.75:
        sim = max(sim, min(0.98, 0.84 + 0.025 * min(5, unique_cnt)))
    if sim < min_similarity:
        return None

    # Anchor on the aligned content-word pair whose delta is closest to median_delta
    # so t_a - t_b matches median_delta cleanly without clamping bias or onset stretch.
    anchor_wa, anchor_wb = min(
        content_pairs,
        key=lambda pair: (abs((pair[0].start - pair[1].start) - median_delta), pair[0].start),
    )
    t_a = round(anchor_wa.start, 3)
    t_b = round(max(0.0, anchor_wa.start - median_delta), 3)

    is_boundary = _is_boundary_time(t_a, duration_a) or _is_boundary_time(t_b, duration_b)
    boundary_scale = 0.65 if is_boundary else 1.0
    vote_weight = (
        sim
        * min(2.35, 0.70 + 0.34 * unique_cnt + 0.12 * min(3.5, specificity_sum))
        * boundary_scale
    )

    return STTPairwiseCandidate(
        video_a_id=video_a_id,
        video_b_id=video_b_id,
        time_a_seconds=t_a,
        time_b_seconds=t_b,
        text_a=phrase_a,
        text_b=phrase_b,
        similarity=round(sim, 3),
        vote_weight=round(vote_weight, 4),
        matched_content_count=unique_cnt,
        matched_word_count=matched_words,
        specificity=round(specificity_sum, 3),
        is_boundary_intro_outro=is_boundary,
    )


def thin_stt_candidates(
    candidates: list[STTPairwiseCandidate],
    *,
    min_spacing_seconds: float = 12.0,
    offset_tolerance_seconds: float = 2.5,
) -> list[STTPairwiseCandidate]:
    """Thin dense consistent-offset STT stretches while keeping boundary & high-specificity anchors."""
    if len(candidates) <= 2:
        return candidates

    # Group candidates into runs that share a similar offset (delta = t_a - t_b)
    # so repeated phrases at distinct offsets remain available for causal DP disambiguation.
    ordered = sorted(candidates, key=lambda c: (c.time_a_seconds, c.time_b_seconds))
    kept: list[STTPairwiseCandidate] = []
    # Track last kept candidate per coarse offset band
    bands: list[list[STTPairwiseCandidate]] = []

    for cand in ordered:
        delta = cand.time_a_seconds - cand.time_b_seconds
        placed = False
        for band in bands:
            ref_delta = band[-1].time_a_seconds - band[-1].time_b_seconds
            if abs(delta - ref_delta) <= offset_tolerance_seconds:
                band.append(cand)
                placed = True
                break
        if not placed:
            bands.append([cand])

    for band in bands:
        if len(band) <= 2:
            kept.extend(band)
            continue
        # Always preserve the first and last anchors of an offset run (protects cut boundaries),
        # and keep the strongest anchor inside each intermediate min_spacing_seconds window.
        kept.append(band[0])
        last_t = band[0].time_a_seconds
        window_best: STTPairwiseCandidate | None = None
        for cand in band[1:-1]:
            if cand.time_a_seconds - last_t < min_spacing_seconds:
                if window_best is None or cand.vote_weight > window_best.vote_weight:
                    window_best = cand
            else:
                if window_best is not None and (window_best.time_a_seconds - last_t) >= 0.5 * min_spacing_seconds:
                    kept.append(window_best)
                    last_t = window_best.time_a_seconds
                    window_best = None
                if cand.time_a_seconds - last_t >= min_spacing_seconds:
                    kept.append(cand)
                    last_t = cand.time_a_seconds
                else:
                    window_best = cand
        if window_best is not None and (band[-1].time_a_seconds - window_best.time_a_seconds) >= 0.5 * min_spacing_seconds:
            kept.append(window_best)
        if band[-1].time_a_seconds - kept[-1].time_a_seconds >= 3.0 or len(kept) == 1:
            kept.append(band[-1])

    kept.sort(key=lambda c: (c.time_a_seconds, c.time_b_seconds))
    return kept


def find_stt_lexical_candidates(
    video_a_id: str,
    words_a: list[SpokenWord],
    spec_a: dict[str, float],
    video_b_id: str,
    words_b: list[SpokenWord],
    spec_b: dict[str, float],
    *,
    min_similarity: float = 0.78,
    index_a: TranscriptIndex | None = None,
    index_b: TranscriptIndex | None = None,
    thin_spacing_seconds: float = 12.0,
) -> list[STTPairwiseCandidate]:
    """Match shared spoken dialogue windows between two POV transcripts using word timestamps."""
    idx_a_obj = index_a or build_transcript_index(words_a)
    idx_b_obj = index_b or build_transcript_index(words_b)

    wa_list = idx_a_obj.words
    wb_list = idx_b_obj.words
    if len(wa_list) < 3 or len(wb_list) < 3:
        return []
    if len(idx_a_obj.content_indices) < 2 or len(idx_b_obj.content_indices) < 2:
        return []

    seed_b = idx_b_obj.pair_seeds
    ngram_b = idx_b_obj.ngram_seeds
    max_fanout = idx_b_obj.max_fanout

    # Collect prioritized seed hits (distinctive content seeds first so strong seeds align before weak ones)
    prioritized_hits: list[tuple[float, int, int]] = []
    seen_exact_pairs: set[tuple[int, int]] = set()

    for k, i1 in enumerate(idx_a_obj.content_indices):
        w1 = wa_list[i1]
        sc1 = idx_a_obj.word_scene_ids[i1]
        for jump in (1, 2):
            if k + jump >= len(idx_a_obj.content_indices):
                break
            i2 = idx_a_obj.content_indices[k + jump]
            w2 = wa_list[i2]
            if sc1 is not None and idx_a_obj.word_scene_ids[i2] != sc1:
                break
            if w2.start - w1.start > 3.5 or w1.token == w2.token:
                continue
            matches_b = seed_b.get((w1.token, w2.token))
            if not matches_b or len(matches_b) > max_fanout:
                continue
            prio = min(spec_a.get(w1.token, 1.0), spec_b.get(w1.token, 1.0)) + min(
                spec_a.get(w2.token, 1.0), spec_b.get(w2.token, 1.0)
            )
            for ib in matches_b:
                pair_key = (i1, ib)
                if pair_key not in seen_exact_pairs:
                    seen_exact_pairs.add(pair_key)
                    prioritized_hits.append((prio, i1, ib))

    for i in range(len(wa_list) - 3):
        win = wa_list[i : i + 4]
        if win[-1].start - win[0].start > 3.5:
            continue
        key4 = (win[0].token, win[1].token, win[2].token, win[3].token)
        matches_b = ngram_b.get(key4)
        if not matches_b or len(matches_b) > max_fanout:
            continue
        prio = 0.5 + sum(
            min(spec_a.get(w.token, 1.0), spec_b.get(w.token, 1.0))
            for w in win
            if not w.is_stopword
        )
        for ib in matches_b:
            pair_key = (i, ib)
            if pair_key not in seen_exact_pairs:
                seen_exact_pairs.add(pair_key)
                prioritized_hits.append((prio, i, ib))

    if not prioritized_hits:
        return []

    prioritized_hits.sort(key=lambda item: (-item[0], item[1], item[2]))

    # Track already-aligned word-index spans to avoid redundant Smith-Waterman runs on the same sentence
    # while never letting a failed or weak seed block a stronger seed in the same time bucket.
    covered_spans: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)

    def _is_span_covered(ia: int, ib: int) -> bool:
        b_key = ia // 16
        for bk in (b_key - 1, b_key, b_key + 1):
            for a0, a1, b0, b1 in covered_spans.get(bk, ()):
                if a0 - 1 <= ia <= a1 + 1 and b0 - 1 <= ib <= b1 + 1:
                    return True
        return False

    raw_candidates: list[STTPairwiseCandidate] = []
    for _, ia, ib in prioritized_hits:
        if _is_span_covered(ia, ib):
            continue
        slice_a = _extract_local_slice(wa_list, ia, word_scene_ids=idx_a_obj.word_scene_ids)
        slice_b = _extract_local_slice(wb_list, ib, word_scene_ids=idx_b_obj.word_scene_ids)
        aligned = _align_local_windows(slice_a, slice_b, spec_a, spec_b)
        if aligned is None:
            continue
        pairs, span_len_a, span_len_b = aligned
        cand = _evaluate_aligned_utterance(
            video_a_id=video_a_id,
            video_b_id=video_b_id,
            aligned_pairs=pairs,
            span_len_a=span_len_a,
            span_len_b=span_len_b,
            spec_a=spec_a,
            spec_b=spec_b,
            min_similarity=min_similarity,
            duration_a=idx_a_obj.duration_seconds,
            duration_b=idx_b_obj.duration_seconds,
        )
        if cand is not None:
            raw_candidates.append(cand)
            a0, a1 = pairs[0][0].index, pairs[-1][0].index
            b0, b1 = pairs[0][1].index, pairs[-1][1].index
            covered_spans[a0 // 16].append((a0, a1, b0, b1))

    if not raw_candidates:
        return []

    # 2D non-maximum suppression within +/- 3.5s neighborhoods across (time_a, time_b)
    raw_candidates.sort(key=lambda c: (-c.vote_weight, -c.similarity, c.time_a_seconds))
    kept: list[STTPairwiseCandidate] = []
    for cand in raw_candidates:
        if any(
            abs(cand.time_a_seconds - k.time_a_seconds) <= 3.5
            and abs(cand.time_b_seconds - k.time_b_seconds) <= 3.5
            for k in kept
        ):
            continue
        kept.append(cand)

    if thin_spacing_seconds > 0.0:
        kept = thin_stt_candidates(kept, min_spacing_seconds=thin_spacing_seconds)
    else:
        kept.sort(key=lambda c: (c.time_a_seconds, c.time_b_seconds))
    return kept
