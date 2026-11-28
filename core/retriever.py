import re


def chunk_text(text: str, chunk_size: int = 3500, overlap: int = 400) -> list[str]:
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    step = max(500, chunk_size - overlap)
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            split_pos = cleaned.rfind("\n", start + step // 2, end)
            if split_pos != -1:
                end = split_pos
        part = cleaned[start:end].strip()
        if part:
            chunks.append(part)
        if end >= len(cleaned):
            break
        start += step
    return chunks


def select_relevant_context(text: str, query: str = "", max_chars: int = 36000) -> str:
    cleaned = (text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned

    chunks = chunk_text(cleaned)
    if not query.strip():
        # Sample evenly across the document so early, middle, and late sections are represented
        if len(chunks) <= 8:
            selected = chunks
        else:
            indices = sorted({int(i * (len(chunks) - 1) / 7) for i in range(8)})
            selected = [chunks[i] for i in indices]
    else:
        tokens = set(re.findall(r"\w{3,}", query.lower()))
        scored = []
        for idx, ch in enumerate(chunks):
            ch_lower = ch.lower()
            overlap_score = sum(1 for tok in tokens if tok in ch_lower)
            scored.append((overlap_score, -idx, ch))
        scored.sort(reverse=True)
        selected = [item[2] for item in scored[:10]]

    assembled: list[str] = []
    total = 0
    for block in selected:
        if total + len(block) + 8 > max_chars:
            break
        assembled.append(block)
        total += len(block) + 8
    return "\n\n---\n\n".join(assembled)
