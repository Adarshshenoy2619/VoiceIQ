import re
import threading
from pathlib import Path

import ctranslate2
from transformers import M2M100Tokenizer


MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "m2m100_418M_ct2_int8"

SUPPORTED_LANGUAGES = {
    "hi": "Hindi",
    "mr": "Marathi",
    "gu": "Gujarati",
    "bn": "Bengali",
    "ta": "Tamil",
    "kn": "Kannada",
    "ml": "Malayalam",
    "pa": "Punjabi",
    "en": "English",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "zh": "Chinese",
    "ar": "Arabic",
}

MAX_CHUNK_TOKENS = 180
MAX_DECODE_LENGTH = 512
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।؟。])\s+")

_translator = None
_tokenizer = None
_engine_lock = threading.Lock()
_tokenizer_lock = threading.Lock()


def _get_translation_engine():
    """Load and cache the local CTranslate2 M2M100 translator and tokenizer once."""
    global _translator, _tokenizer

    if _translator is not None and _tokenizer is not None:
        return _translator, _tokenizer

    with _engine_lock:
        if _translator is not None and _tokenizer is not None:
            return _translator, _tokenizer

        if not MODEL_DIR.exists():
            raise FileNotFoundError(f"Local translation model not found: {MODEL_DIR}")

        _tokenizer = M2M100Tokenizer.from_pretrained(
            str(MODEL_DIR),
            local_files_only=True,
        )
        _translator = ctranslate2.Translator(
            str(MODEL_DIR),
            device="cpu",
            compute_type="int8",
        )

    return _translator, _tokenizer


def _normalize_language_code(language_code: str, role: str) -> str:
    """Validate and normalize a language code against SUPPORTED_LANGUAGES."""
    if not isinstance(language_code, str) or not language_code.strip():
        raise ValueError(f"{role} language code is required.")

    normalized = language_code.strip().lower()
    if normalized not in SUPPORTED_LANGUAGES:
        supported_list = ", ".join(SUPPORTED_LANGUAGES.keys())
        raise ValueError(
            f"Unsupported {role} language '{language_code}'. Supported codes: {supported_list}"
        )
    return normalized


def _split_long_piece(tokenizer, text: str, max_tokens: int) -> list[str]:
    """Split a single long sentence or token run into pieces within max_tokens."""
    words = text.split()
    if len(words) <= 1:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) <= max_tokens:
            return [text]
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


def _chunk_paragraph(tokenizer, paragraph: str, max_tokens: int = MAX_CHUNK_TOKENS) -> list[str]:
    """Split a paragraph into token-bounded chunks at sentence boundaries."""
    if len(tokenizer.encode(paragraph, add_special_tokens=False)) <= max_tokens:
        return [paragraph]

    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(paragraph) if s.strip()]
    chunks = []
    current_chunk = []

    for sentence in sentences:
        candidate = " ".join(current_chunk + [sentence])
        if len(tokenizer.encode(candidate, add_special_tokens=False)) <= max_tokens:
            current_chunk.append(sentence)
            continue

        if current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = []

        if len(tokenizer.encode(sentence, add_special_tokens=False)) <= max_tokens:
            current_chunk = [sentence]
        else:
            chunks.extend(_split_long_piece(tokenizer, sentence, max_tokens))

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


def _translate_chunk(translator, tokenizer, chunk: str, source_language: str, target_language: str) -> str:
    """Translate a single text chunk and verify non-empty decoded output."""
    target_token = tokenizer.lang_code_to_token[target_language]

    with _tokenizer_lock:
        tokenizer.src_lang = source_language
        input_ids = tokenizer.encode(chunk)
        source_tokens = tokenizer.convert_ids_to_tokens(input_ids)

    results = translator.translate_batch(
        [source_tokens],
        target_prefix=[[target_token]],
        beam_size=5,
        max_decoding_length=MAX_DECODE_LENGTH,
    )

    output_tokens = results[0].hypotheses[0]
    content_tokens = (
        output_tokens[1:] if output_tokens and output_tokens[0] == target_token else output_tokens
    )

    with _tokenizer_lock:
        output_ids = tokenizer.convert_tokens_to_ids(content_tokens)
        translated = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        special_ids = set(tokenizer.all_special_ids)

    non_special_ids = [tid for tid in output_ids if tid not in special_ids]
    if not translated or not non_special_ids:
        raise RuntimeError("Translation produced empty output.")

    return translated


def translate_text(text: str, source_language: str, target_language: str) -> dict:
    """Translate text locally using the CTranslate2 INT8 M2M100 model."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Cannot translate empty text.")

    src_lang = _normalize_language_code(source_language, "source")
    tgt_lang = _normalize_language_code(target_language, "target")

    cleaned_text = text.strip()
    if src_lang == tgt_lang:
        return {
            "translated_text": cleaned_text,
            "source_language": src_lang,
            "target_language": tgt_lang,
            "chunks_translated": 0,
        }

    translator, tokenizer = _get_translation_engine()

    for code in (src_lang, tgt_lang):
        if code not in tokenizer.lang_code_to_token:
            raise ValueError(f"Language code '{code}' is missing from the local tokenizer.")

    paragraphs = [p.strip() for p in re.split(r"\r?\n\s*\r?\n", cleaned_text) if p.strip()]
    translated_paragraphs = []
    total_chunks = 0

    for paragraph in paragraphs:
        with _tokenizer_lock:
            tokenizer.src_lang = src_lang
            chunks = _chunk_paragraph(tokenizer, paragraph)

        translated_chunks = [
            _translate_chunk(translator, tokenizer, chunk, src_lang, tgt_lang)
            for chunk in chunks
        ]
        total_chunks += len(chunks)
        translated_paragraphs.append(" ".join(translated_chunks))

    return {
        "translated_text": "\n\n".join(translated_paragraphs),
        "source_language": src_lang,
        "target_language": tgt_lang,
        "chunks_translated": total_chunks,
    }
