import re

SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")


def split_text(text: str, target_size: int, overlap: int) -> list[str]:
    """Split text using the boundary cascade: paragraph -> line -> sentence -> hard cut.

    Uses character counts for target_size and overlap.
    """
    if len(text) <= target_size:
        return [text]

    segments = _split_paragraphs(text)
    raw_chunks = _merge_segments(segments, target_size)
    return _apply_overlap(raw_chunks, text, overlap)


def _split_paragraphs(text: str) -> list[str]:
    return [s for s in text.split("\n\n") if s.strip()]


def _split_lines(text: str) -> list[str]:
    return [s for s in text.split("\n") if s.strip()]


def _split_sentences(text: str) -> list[str]:
    parts = SENTENCE_PATTERN.split(text)
    return [s for s in parts if s.strip()]


def _hard_split(text: str, target_size: int) -> list[str]:
    chunks = []
    for i in range(0, len(text), target_size):
        chunks.append(text[i : i + target_size])
    return chunks


def _merge_segments(segments: list[str], target_size: int) -> list[str]:
    """Merge small segments and split large ones to stay near target_size."""
    chunks: list[str] = []
    current = ""

    for segment in segments:
        candidate = f"{current}\n\n{segment}".strip() if current else segment

        if len(candidate) <= target_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(segment) <= target_size:
                current = segment
            else:
                sub_parts = _split_further(segment, target_size)
                chunks.extend(sub_parts[:-1])
                current = sub_parts[-1] if sub_parts else ""

    if current:
        chunks.append(current)
    return chunks


def _split_further(text: str, target_size: int) -> list[str]:
    """Try line splits, then sentence splits, then hard character cut."""
    lines = _split_lines(text)
    if len(lines) > 1:
        merged = _merge_segments(lines, target_size)
        result = []
        for m in merged:
            if len(m) <= target_size:
                result.append(m)
            else:
                result.extend(_split_sentences_or_hard(m, target_size))
        return result

    return _split_sentences_or_hard(text, target_size)


def _split_sentences_or_hard(text: str, target_size: int) -> list[str]:
    sentences = _split_sentences(text)
    if len(sentences) > 1:
        merged = _merge_segments_flat(sentences, target_size, sep=" ")
        result = []
        for m in merged:
            if len(m) <= target_size:
                result.append(m)
            else:
                result.extend(_hard_split(m, target_size))
        return result

    return _hard_split(text, target_size)


def _merge_segments_flat(segments: list[str], target_size: int, sep: str) -> list[str]:
    chunks: list[str] = []
    current = ""
    for segment in segments:
        candidate = f"{current}{sep}{segment}".strip() if current else segment
        if len(candidate) <= target_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = segment
    if current:
        chunks.append(current)
    return chunks


def _apply_overlap(chunks: list[str], original_text: str, overlap: int) -> list[str]:
    if overlap <= 0 or len(chunks) <= 1:
        return chunks

    result = [chunks[0]]
    for i in range(1, len(chunks)):
        prev_text = chunks[i - 1]
        overlap_text = prev_text[-overlap:] if len(prev_text) > overlap else prev_text

        break_pos = overlap_text.find(" ")
        if break_pos > 0:
            overlap_text = overlap_text[break_pos + 1 :]

        result.append(f"{overlap_text} {chunks[i]}".strip())

    return result
