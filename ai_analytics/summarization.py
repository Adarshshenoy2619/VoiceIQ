import gc
import json
import logging
import re
import threading
from pathlib import Path

import ctranslate2
from transformers import Qwen2Tokenizer


logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "qwen2.5_1.5b_instruct_ct2_int8"
MODEL_LABEL = "Qwen2.5-1.5B-Instruct (CPU INT8)"

MAX_CHUNK_TOKENS = 1800
MAX_GENERATION_TOKENS = 650
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।؟。])\s+")

SUMMARY_LIST_FIELDS = (
    "key_discussion_points",
    "customer_requirements",
    "questions_asked",
    "promises_and_commitments",
    "action_items",
    "unresolved_issues",
    "important_dates_and_deadlines",
)

ALL_SUMMARY_FIELDS = (
    "short_summary",
    "detailed_summary",
    *SUMMARY_LIST_FIELDS,
)

PLACEHOLDER_VALUES = {
    "",
    "none",
    "n/a",
    "na",
    "nil",
    "not mentioned",
    "not specified",
    "none mentioned",
    "no data",
}

EXTRACTION_SYSTEM_PROMPT = """You are a precise business conversation analyst. Extract structured insights strictly from the provided transcript.

Rules:
1. Return ONLY a valid JSON object with exactly these 9 keys:
   - "short_summary": string (1-2 concise sentences summarizing the call)
   - "detailed_summary": string (a clear paragraph covering context, discussion, and outcome)
   - "key_discussion_points": array of strings
   - "customer_requirements": array of strings
   - "questions_asked": array of strings (ONLY actual questions asked during the conversation)
   - "promises_and_commitments": array of strings (ONLY firm, explicit promises or commitments agreed to; do NOT include optional suggestions, conditional checks, or unconfirmed possibilities)
   - "action_items": array of strings (ONLY concrete next steps explicitly stated, with owner if stated)
   - "unresolved_issues": array of strings (open questions, pending checks, blockers, or unconfirmed items)
   - "important_dates_and_deadlines": array of strings (explicitly stated dates/deadlines with context)
2. Evidence-based only: never invent customer names, prices, dates, owners, or commitments not explicitly stated in the transcript.
3. If a list category has no explicit evidence in the transcript, return an empty array [].
4. Output valid JSON only, with no markdown fences or extra commentary."""

MERGE_SYSTEM_PROMPT = """You are a precise business conversation analyst. Combine the intermediate JSON summaries from sequential segments of one conversation into a single unified JSON summary.

Rules:
1. Return ONLY a valid JSON object with the exact 9 keys:
   "short_summary", "detailed_summary", "key_discussion_points", "customer_requirements", "questions_asked", "promises_and_commitments", "action_items", "unresolved_issues", "important_dates_and_deadlines".
2. Deduplicate overlapping items across segments while preserving every distinct, verified detail.
3. Never invent facts, names, dates, or commitments absent from the intermediate summaries.
4. Keep explicit commitments separate from unresolved checks or optional suggestions.
5. Return [] for any list category with no items. Output valid JSON only."""

_generator = None
_tokenizer = None
_engine_lock = threading.Lock()
_tokenizer_lock = threading.Lock()


def _get_summarization_engine():
    """Load and cache the local CTranslate2 INT8 Qwen2.5 generator and tokenizer once."""
    global _generator, _tokenizer

    if _generator is not None and _tokenizer is not None:
        return _generator, _tokenizer

    with _engine_lock:
        if _generator is not None and _tokenizer is not None:
            return _generator, _tokenizer

        if not MODEL_DIR.exists():
            raise FileNotFoundError("Local summarization model directory is missing.")

        try:
            _tokenizer = Qwen2Tokenizer.from_pretrained(
                str(MODEL_DIR),
                local_files_only=True,
                fix_mistral_regex=True,
            )
        except TypeError:
            _tokenizer = Qwen2Tokenizer.from_pretrained(
                str(MODEL_DIR),
                local_files_only=True,
            )

        _generator = ctranslate2.Generator(
            str(MODEL_DIR),
            device="cpu",
            compute_type="int8",
        )

    return _generator, _tokenizer


def unload_summarization_engine() -> None:
    """Release cached summarization model instances to free system RAM if needed."""
    global _generator, _tokenizer

    with _engine_lock:
        _generator = None
        _tokenizer = None
        gc.collect()


def _split_long_piece(tokenizer, text: str, max_tokens: int) -> list[str]:
    """Split an oversized sentence by words/tokens within max_tokens."""
    words = text.split()
    if len(words) <= 1:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        return [
            tokenizer.decode(token_ids[i : i + max_tokens], skip_special_tokens=True).strip()
            for i in range(0, len(token_ids), max_tokens)
            if tokenizer.decode(token_ids[i : i + max_tokens], skip_special_tokens=True).strip()
        ]

    chunks = []
    current_words = []
    for word in words:
        candidate = " ".join(current_words + [word])
        if len(tokenizer.encode(candidate, add_special_tokens=False)) <= max_tokens:
            current_words.append(word)
        else:
            if current_words:
                chunks.append(" ".join(current_words))
                current_words = [word]
            else:
                chunks.extend(_split_long_piece(tokenizer, word, max_tokens))
                current_words = []

    if current_words:
        chunks.append(" ".join(current_words))

    return chunks


def _chunk_transcript(tokenizer, transcript: str, max_tokens: int = MAX_CHUNK_TOKENS) -> list[str]:
    """Split a transcript into token-bounded chunks preserving paragraph and sentence boundaries."""
    if len(tokenizer.encode(transcript, add_special_tokens=False)) <= max_tokens:
        return [transcript]

    paragraphs = [p.strip() for p in re.split(r"\r?\n\s*\r?\n", transcript) if p.strip()]
    chunks = []
    current_parts = []

    for paragraph in paragraphs:
        candidate_para = "\n\n".join(current_parts + [paragraph])
        if len(tokenizer.encode(candidate_para, add_special_tokens=False)) <= max_tokens:
            current_parts.append(paragraph)
            continue

        if len(tokenizer.encode(paragraph, add_special_tokens=False)) <= max_tokens:
            if current_parts:
                chunks.append("\n\n".join(current_parts))
            current_parts = [paragraph]
            continue

        sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(paragraph) if s.strip()]
        for sentence in sentences:
            candidate_sent = " ".join(current_parts + [sentence])
            if len(tokenizer.encode(candidate_sent, add_special_tokens=False)) <= max_tokens:
                current_parts.append(sentence)
                continue

            if current_parts:
                chunks.append("\n\n".join(current_parts))
                current_parts = []

            if len(tokenizer.encode(sentence, add_special_tokens=False)) <= max_tokens:
                current_parts = [sentence]
            else:
                chunks.extend(_split_long_piece(tokenizer, sentence, max_tokens))

    if current_parts:
        chunks.append("\n\n".join(current_parts))

    return chunks


def _run_chat_generation(generator, tokenizer, system_prompt: str, user_prompt: str) -> str:
    """Run deterministic local CTranslate2 generation with Qwen2.5 ChatML formatting."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    with _tokenizer_lock:
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        prompt_tokens = tokenizer.convert_ids_to_tokens(prompt_ids)
        stop_tokens = [tok for tok in ("<|im_end|>", tokenizer.eos_token) if tok]

    results = generator.generate_batch(
        [prompt_tokens],
        sampling_temperature=0.0,
        max_length=MAX_GENERATION_TOKENS,
        end_token=stop_tokens,
        include_prompt_in_result=False,
    )

    output_tokens = results[0].sequences[0]
    with _tokenizer_lock:
        output_ids = tokenizer.convert_tokens_to_ids(output_tokens)
        decoded = tokenizer.decode(output_ids, skip_special_tokens=True).strip()

    if not decoded:
        raise RuntimeError("Summarization model returned empty output.")

    return decoded


def _extract_json_object(raw_text: str) -> dict:
    """Parse a JSON object from model output, tolerating markdown code fences or surrounding text."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch == "{":
            try:
                parsed, _ = decoder.raw_decode(text[idx:])
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue

    raise ValueError("Model output did not contain a valid JSON object.")


def _normalize_list_field(value) -> list[str]:
    """Normalize a list field to deduplicated non-placeholder strings."""
    if value is None:
        return []
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        return []

    cleaned = []
    seen = set()
    for item in items:
        if isinstance(item, dict):
            text = " - ".join(f"{k}: {v}" for k, v in item.items() if v is not None)
        else:
            text = str(item)
        text = re.sub(r"\s+", " ", text).strip()
        if text.lower() in PLACEHOLDER_VALUES:
            continue
        key = text.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(text)
    return cleaned


def _normalize_summary(raw_dict: dict) -> dict:
    """Ensure all 9 required summary keys exist with expected types."""
    short_summary = str(raw_dict.get("short_summary") or "").strip()
    detailed_summary = str(raw_dict.get("detailed_summary") or "").strip()

    normalized = {
        "short_summary": short_summary,
        "detailed_summary": detailed_summary,
    }
    for field in SUMMARY_LIST_FIELDS:
        normalized[field] = _normalize_list_field(raw_dict.get(field))

    # Move clearly unconfirmed/pending statements out of explicit commitments
    confirmed_commitments = []
    extra_unresolved = list(normalized["unresolved_issues"])
    for item in normalized["promises_and_commitments"]:
        if re.search(r"\b(unresolved|not confirmed|unconfirmed|remains pending)\b", item.lower()):
            extra_unresolved.append(item)
        else:
            confirmed_commitments.append(item)
    normalized["promises_and_commitments"] = confirmed_commitments
    normalized["unresolved_issues"] = _normalize_list_field(extra_unresolved)

    if not normalized["short_summary"] and normalized["detailed_summary"]:
        normalized["short_summary"] = normalized["detailed_summary"].split(".")[0].strip()
    if not normalized["detailed_summary"] and normalized["short_summary"]:
        normalized["detailed_summary"] = normalized["short_summary"]

    if not normalized["short_summary"] and not any(normalized[f] for f in SUMMARY_LIST_FIELDS):
        raise ValueError("Model output lacked usable summary content.")

    return normalized


def _deterministic_merge(chunk_summaries: list[dict]) -> dict:
    """Fallback merge of parsed chunk summaries if synthesis JSON fails."""
    short_parts = [c["short_summary"] for c in chunk_summaries if c.get("short_summary")]
    detailed_parts = [c["detailed_summary"] for c in chunk_summaries if c.get("detailed_summary")]

    merged = {
        "short_summary": short_parts[0] if short_parts else "",
        "detailed_summary": " ".join(detailed_parts),
    }
    for field in SUMMARY_LIST_FIELDS:
        combined = []
        for summary in chunk_summaries:
            combined.extend(summary.get(field, []))
        merged[field] = _normalize_list_field(combined)
    return merged


def _summarize_single_chunk(generator, tokenizer, chunk_text: str) -> dict:
    """Extract the 9-field summary for one chunk, retrying once with strict JSON reminder on parse error."""
    user_prompt = f"Transcript:\n{chunk_text}"
    last_error = None

    for attempt in range(2):
        prompt = (
            user_prompt
            if attempt == 0
            else f"{user_prompt}\n\nIMPORTANT: Output ONLY valid JSON matching the 9 required keys."
        )
        raw_output = _run_chat_generation(generator, tokenizer, EXTRACTION_SYSTEM_PROMPT, prompt)
        try:
            parsed = _extract_json_object(raw_output)
            return _normalize_summary(parsed)
        except ValueError as exc:
            last_error = exc
            logger.warning("Summarization JSON parse attempt %d failed: %s", attempt + 1, exc)

    raise RuntimeError("Summarization model produced malformed output.") from last_error


def summarize_transcript(transcript: str) -> dict:
    """Generate a 9-section evidence-based business summary from a transcript locally."""
    if not isinstance(transcript, str) or not transcript.strip():
        raise ValueError("Cannot summarize an empty transcript.")

    cleaned_transcript = transcript.strip()
    generator, tokenizer = _get_summarization_engine()

    with _tokenizer_lock:
        chunks = _chunk_transcript(tokenizer, cleaned_transcript)

    if len(chunks) == 1:
        summary = _summarize_single_chunk(generator, tokenizer, chunks[0])
    else:
        chunk_summaries = [
            _summarize_single_chunk(generator, tokenizer, chunk)
            for chunk in chunks
        ]
        merge_payload = json.dumps(chunk_summaries, ensure_ascii=False, indent=2)
        try:
            raw_merged = _run_chat_generation(
                generator,
                tokenizer,
                MERGE_SYSTEM_PROMPT,
                f"Intermediate segment summaries:\n{merge_payload}",
            )
            summary = _normalize_summary(_extract_json_object(raw_merged))
        except Exception as exc:
            logger.warning("Synthesis pass fallback to deterministic merge: %s", exc)
            summary = _deterministic_merge(chunk_summaries)

    return {
        **summary,
        "chunks_processed": len(chunks),
        "model": MODEL_LABEL,
    }
