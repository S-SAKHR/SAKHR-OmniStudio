import json
from typing import AsyncIterator
import httpx
from google import genai
from groq import Groq
from pydantic import BaseModel, Field
from config import (
    GEMINI_LITE_MODEL,
    GEMINI_MODEL,
    GROQ_TEXT_MODEL,
    OPENROUTER_FREE_MODEL,
)
from core.retriever import chunk_text, select_relevant_context


class ExamQuestion(BaseModel):
    number: int
    question: str
    options: list[str] = Field(default_factory=list)
    answer: str
    explanation: str


class ExamPayload(BaseModel):
    title: str
    questions: list[ExamQuestion]


class DiagramPayload(BaseModel):
    diagram_type: str
    mermaid_code: str


class FlashcardItem(BaseModel):
    front: str
    back: str


class FlashcardDeck(BaseModel):
    deck_title: str
    cards: list[FlashcardItem]


def _gemini_client(api_key: str) -> genai.Client:
    cleaned = (api_key or "").strip()
    if not cleaned:
        raise ValueError("Gemini API key is required.")
    return genai.Client(api_key=cleaned)


def _call_groq_text(prompt: str, groq_key: str) -> str:
    if not groq_key:
        raise ValueError("No Groq API key configured.")
    client = Groq(api_key=groq_key.strip())
    resp = client.chat.completions.create(
        model=GROQ_TEXT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return (resp.choices[0].message.content or "").strip()


def _call_openrouter_free(prompt: str, openrouter_key: str) -> str:
    if not openrouter_key:
        raise ValueError("No OpenRouter API key configured.")
    resp = httpx.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {openrouter_key.strip()}",
            "Content-Type": "application/json",
        },
        json={
            "model": OPENROUTER_FREE_MODEL,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=60.0,
    )
    resp.raise_for_status()
    data = resp.json()
    return (data["choices"][0]["message"]["content"] or "").strip()


def _generate_with_free_router(
    prompt: str,
    gemini_key: str,
    groq_key: str = "",
    openrouter_key: str = "",
    config: dict | None = None,
) -> str:
    last_err: Exception | None = None

    if gemini_key:
        client = _gemini_client(gemini_key)
        for model_name in (GEMINI_MODEL, GEMINI_LITE_MODEL):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                if resp.text:
                    return resp.text.strip()
            except Exception as exc:
                last_err = exc

    if config is None and groq_key:
        try:
            return _call_groq_text(prompt, groq_key)
        except Exception as exc:
            last_err = exc

    if config is None and openrouter_key:
        try:
            return _call_openrouter_free(prompt, openrouter_key)
        except Exception as exc:
            last_err = exc

    raise RuntimeError(f"All free AI providers failed: {last_err}")


async def stream_gemini_text(
    prompt: str,
    gemini_key: str,
    groq_key: str = "",
    openrouter_key: str = "",
) -> AsyncIterator[str]:
    streamed_any = False
    if gemini_key:
        client = _gemini_client(gemini_key)
        try:
            for chunk in client.models.generate_content_stream(model=GEMINI_MODEL, contents=prompt):
                if chunk.text:
                    streamed_any = True
                    yield chunk.text
            if streamed_any:
                return
        except Exception:
            if streamed_any:
                raise

    fallback_text = _generate_with_free_router(
        prompt, gemini_key=gemini_key, groq_key=groq_key, openrouter_key=openrouter_key
    )
    if fallback_text:
        yield fallback_text


def _condense_long_lecture(text: str, gemini_key: str, groq_key: str = "", openrouter_key: str = "") -> str:
    cleaned = (text or "").strip()
    if len(cleaned) <= 35000:
        return cleaned

    sections = chunk_text(cleaned, chunk_size=18000, overlap=800)[:10]
    section_notes: list[str] = []
    for idx, sec in enumerate(sections, start=1):
        map_prompt = (
            f"Extract all key facts, definitions, mechanisms, numbers, and clinical/business takeaways "
            f"from Part {idx}/{len(sections)} of this long lecture. Be thorough and structured:\n\n{sec}"
        )
        note = _generate_with_free_router(
            map_prompt, gemini_key=gemini_key, groq_key=groq_key, openrouter_key=openrouter_key
        )
        section_notes.append(f"### Part {idx}\n{note}")
    return "\n\n".join(section_notes)


async def stream_summary(
    text: str, style: str, gemini_key: str, groq_key: str = "", openrouter_key: str = ""
) -> AsyncIterator[str]:
    prepared = _condense_long_lecture(text, gemini_key, groq_key, openrouter_key)
    prompt = (
        f"Create a highly organized, complete study/executive guide in the style: {style}.\n"
        "Use clear headings, bullet points, comparison tables where helpful, and bold key terms.\n\n"
        f"Source Material:\n{prepared[:45000]}"
    )
    async for token in stream_gemini_text(prompt, gemini_key, groq_key, openrouter_key):
        yield token


async def stream_qa(
    text: str, question: str, gemini_key: str, groq_key: str = "", openrouter_key: str = ""
) -> AsyncIterator[str]:
    context = select_relevant_context(text, query=question, max_chars=40000)
    prompt = (
        "Answer the user's question thoroughly and accurately using ONLY the provided source material. "
        "If the answer is not present in the source material, state clearly that it is not covered.\n\n"
        f"Source Material:\n{context}\n\n"
        f"Question: {question}"
    )
    async for token in stream_gemini_text(prompt, gemini_key, groq_key, openrouter_key):
        yield token


def generate_summary(
    text: str, style: str, gemini_key: str, groq_key: str = "", openrouter_key: str = ""
) -> str:
    prepared = _condense_long_lecture(text, gemini_key, groq_key, openrouter_key)
    prompt = (
        f"Create a highly organized, complete study/executive guide in the style: {style}.\n"
        "Use clear headings, bullet points, comparison tables where helpful, and bold key terms.\n\n"
        f"Source Material:\n{prepared[:45000]}"
    )
    return _generate_with_free_router(prompt, gemini_key, groq_key, openrouter_key)


def answer_from_context(
    text: str, question: str, gemini_key: str, groq_key: str = "", openrouter_key: str = ""
) -> str:
    context = select_relevant_context(text, query=question, max_chars=40000)
    prompt = (
        "Answer the user's question thoroughly using ONLY the provided source material.\n\n"
        f"Source Material:\n{context}\n\n"
        f"Question: {question}"
    )
    return _generate_with_free_router(prompt, gemini_key, groq_key, openrouter_key)


def generate_exam(text: str, count: int, difficulty: str, gemini_key: str) -> str:
    safe_count = max(1, min(int(count), 30))
    context = select_relevant_context(text, query="", max_chars=42000)
    prompt = (
        f"Create {safe_count} comprehension questions ({difficulty}) strictly based on the source material.\n"
        "Return valid JSON matching the schema with clear questions, options (if MCQ), answer, and detailed explanation.\n\n"
        f"Source Material:\n{context}"
    )
    raw = _generate_with_free_router(
        prompt,
        gemini_key=gemini_key,
        config={
            "response_mime_type": "application/json",
            "response_schema": ExamPayload,
        },
    )
    data = ExamPayload.model_validate(json.loads(raw))
    lines = [f"# {data.title}", ""]
    answer_lines = ["## Answer Key and Explanations", ""]
    for item in data.questions:
        lines.append(f"{item.number}. {item.question}")
        for opt in item.options:
            lines.append(f"   {opt}")
        lines.append("")
        answer_lines.append(f"{item.number}. **Answer:** {item.answer}")
        answer_lines.append(f"   **Explanation:** {item.explanation}")
        answer_lines.append("")
    return "\n".join(lines + answer_lines).strip()


def generate_mermaid_diagram(text: str, goal: str, diagram_style: str, gemini_key: str) -> str:
    context = select_relevant_context(text, query=goal, max_chars=30000)
    style_instructions = {
        "flowchart": "Use 'flowchart TD' showing step-by-step causality, pathways, or decision logic.",
        "pyramid": (
            "Create a hierarchical pyramid diagram using 'flowchart TD' with subgraphs or ranked tiers "
            "from Apex/Top Tier at the top down to Foundation/Base Tier at the bottom (e.g. T1[Top] --> T2[Middle] --> T3[Base])."
        ),
        "mindmap": "Use 'mindmap' with a central root node and clean indented branches for key topics.",
        "analytics_pie": "Use 'pie title Data Breakdown' with numeric values/percentages extracted or estimated from the source.",
        "sequence": "Use 'sequenceDiagram' showing interactions between components, organs, or business actors.",
    }
    chosen_guide = style_instructions.get(diagram_style, style_instructions["flowchart"])
    prompt = (
        f"Based on the source material, generate valid Mermaid.js code illustrating: {goal}.\n"
        f"Diagram format instruction: {chosen_guide}\n"
        "Keep node labels concise inside square brackets without quotes or nested parentheses. Do NOT include ```mermaid fences.\n\n"
        f"Source Material:\n{context}"
    )
    raw = _generate_with_free_router(
        prompt,
        gemini_key=gemini_key,
        config={
            "response_mime_type": "application/json",
            "response_schema": DiagramPayload,
        },
    )
    parsed = DiagramPayload.model_validate(json.loads(raw))
    return parsed.mermaid_code.replace("```mermaid", "").replace("```", "").strip()


def generate_flashcards(text: str, count: int, gemini_key: str) -> dict:
    safe_count = max(1, min(int(count), 40))
    context = select_relevant_context(text, query="", max_chars=42000)
    prompt = (
        f"Create {safe_count} high-yield active-recall flashcards strictly from the source material.\n"
        "Each card must have a focused 'front' prompt and a concise, accurate 'back' answer/explanation.\n\n"
        f"Source Material:\n{context}"
    )
    raw = _generate_with_free_router(
        prompt,
        gemini_key=gemini_key,
        config={
            "response_mime_type": "application/json",
            "response_schema": FlashcardDeck,
        },
    )
    deck = FlashcardDeck.model_validate(json.loads(raw))
    return {
        "deck_title": deck.deck_title,
        "cards": [{"front": c.front, "back": c.back} for c in deck.cards],
    }
