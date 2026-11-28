import asyncio
import json
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import DEFAULT_GEMINI_KEY, DEFAULT_GROQ_KEY, DEFAULT_OPENROUTER_KEY
from core.ai_engine import (
    answer_from_context,
    generate_exam,
    generate_flashcards,
    generate_mermaid_diagram,
    generate_summary,
    stream_qa,
    stream_summary,
)
from core.anki_exporter import build_anki_apkg_bytes
from core.cache_db import get_cached_transcript, list_recent_transcripts
from core.exporter import text_to_docx_bytes
from core.ingestor import (
    extract_text_from_image,
    extract_text_from_upload,
    transcribe_audio_bytes,
)
from core.youtube_extractor import get_youtube_transcript

app = FastAPI(title="SAKHR OmniStudio")
app.mount("/static", StaticFiles(directory="static"), name="static")


class SummaryRequest(BaseModel):
    text: str
    style: str
    gemini_key: str = ""
    groq_key: str = ""
    openrouter_key: str = ""


class QARequest(BaseModel):
    text: str
    question: str
    gemini_key: str = ""
    groq_key: str = ""
    openrouter_key: str = ""


class ExamRequest(BaseModel):
    text: str
    count: int = 10
    difficulty: str = "Application & Analysis MCQs"
    gemini_key: str = ""


class DiagramRequest(BaseModel):
    text: str
    goal: str = "Key concepts and relationships"
    diagram_style: str = "flowchart"
    gemini_key: str = ""


class FlashcardRequest(BaseModel):
    text: str
    count: int = 15
    gemini_key: str = ""


class ExportDocxRequest(BaseModel):
    title: str
    content: str


class AnkiCardInput(BaseModel):
    front: str
    back: str


class ExportApkgRequest(BaseModel):
    deck_title: str = "SAKHR Study Deck"
    tag: str = "SAKHR-OmniStudio"
    cards: list[AnkiCardInput] = Field(default_factory=list)


class YouTubeRequest(BaseModel):
    url: str
    gemini_key: str = ""
    groq_key: str = ""


def resolve_gemini(provided: str) -> str:
    return (provided or DEFAULT_GEMINI_KEY).strip()


def resolve_groq(provided: str) -> str:
    return (provided or DEFAULT_GROQ_KEY).strip()


def resolve_openrouter(provided: str) -> str:
    return (provided or DEFAULT_OPENROUTER_KEY).strip()


def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.get("/")
def serve_home():
    return FileResponse("static/index.html")


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "SAKHR-OmniStudio"}


@app.get("/api/history")
async def api_list_history(limit: int = 30):
    try:
        items = await asyncio.to_thread(list_recent_transcripts, limit)
        return {"items": items}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/history/item")
async def api_get_history_item(cache_key: str):
    key = (cache_key or "").strip()
    if not key:
        raise HTTPException(status_code=400, detail="cache_key is required.")
    text = await asyncio.to_thread(get_cached_transcript, key)
    if text is None:
        raise HTTPException(status_code=404, detail="Cached transcript not found.")
    return {"cache_key": key, "text": text, "chars": len(text)}


@app.post("/api/ingest-doc")
async def api_ingest_doc(file: UploadFile = File(...)):
    try:
        data = await file.read()
        text = await asyncio.to_thread(extract_text_from_upload, file.filename or "doc.txt", data)
        return {"text": text, "chars": len(text)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/ingest-image")
async def api_ingest_image(
    file: UploadFile = File(...),
    gemini_key: str = Form(""),
):
    try:
        data = await file.read()
        text = await asyncio.to_thread(
            extract_text_from_image, file.filename or "slide.png", data, resolve_gemini(gemini_key)
        )
        return {"text": text, "chars": len(text)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/transcribe-audio")
async def api_transcribe_audio(
    file: UploadFile = File(...),
    groq_key: str = Form(""),
):
    try:
        data = await file.read()
        resolved_key = resolve_groq(groq_key)
        text = await asyncio.to_thread(
            transcribe_audio_bytes, file.filename or "audio.mp3", data, resolved_key
        )
        return {"text": text, "chars": len(text)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/transcribe-youtube")
async def api_transcribe_youtube(req: YouTubeRequest):
    try:
        text, source = await asyncio.to_thread(
            get_youtube_transcript,
            req.url,
            resolve_gemini(req.gemini_key),
            resolve_groq(req.groq_key),
        )
        return {"text": text, "chars": len(text), "source": source}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/stream/summary")
async def api_stream_summary(req: SummaryRequest):
    g_key = resolve_gemini(req.gemini_key)
    gr_key = resolve_groq(req.groq_key)
    or_key = resolve_openrouter(req.openrouter_key)

    async def event_gen():
        try:
            async for chunk in stream_summary(req.text, req.style, g_key, gr_key, or_key):
                yield _sse_event({"delta": chunk})
            yield _sse_event({"done": True})
        except Exception as exc:
            yield _sse_event({"error": str(exc)})

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.post("/api/stream/qa")
async def api_stream_qa(req: QARequest):
    g_key = resolve_gemini(req.gemini_key)
    gr_key = resolve_groq(req.groq_key)
    or_key = resolve_openrouter(req.openrouter_key)

    async def event_gen():
        try:
            async for chunk in stream_qa(req.text, req.question, g_key, gr_key, or_key):
                yield _sse_event({"delta": chunk})
            yield _sse_event({"done": True})
        except Exception as exc:
            yield _sse_event({"error": str(exc)})

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.post("/api/summarize")
async def api_summarize(req: SummaryRequest):
    try:
        result = await asyncio.to_thread(
            generate_summary,
            req.text,
            req.style,
            resolve_gemini(req.gemini_key),
            resolve_groq(req.groq_key),
            resolve_openrouter(req.openrouter_key),
        )
        return {"result": result}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/qa")
async def api_qa(req: QARequest):
    try:
        result = await asyncio.to_thread(
            answer_from_context,
            req.text,
            req.question,
            resolve_gemini(req.gemini_key),
            resolve_groq(req.groq_key),
            resolve_openrouter(req.openrouter_key),
        )
        return {"result": result}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/exam")
async def api_exam(req: ExamRequest):
    try:
        result = await asyncio.to_thread(
            generate_exam, req.text, req.count, req.difficulty, resolve_gemini(req.gemini_key)
        )
        return {"result": result}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/diagram")
async def api_diagram(req: DiagramRequest):
    try:
        mermaid_code = await asyncio.to_thread(
            generate_mermaid_diagram,
            req.text,
            req.goal,
            req.diagram_style,
            resolve_gemini(req.gemini_key),
        )
        return {"mermaid": mermaid_code}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/flashcards")
async def api_flashcards(req: FlashcardRequest):
    try:
        deck = await asyncio.to_thread(
            generate_flashcards, req.text, req.count, resolve_gemini(req.gemini_key)
        )
        return deck
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/export-docx")
async def api_export_docx(req: ExportDocxRequest):
    docx_bytes = await asyncio.to_thread(text_to_docx_bytes, req.title, req.content)
    return Response(
        content=docx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": 'attachment; filename="sakhr_output.docx"'},
    )


@app.post("/api/export-apkg")
async def api_export_apkg(req: ExportApkgRequest):
    try:
        payload = [{"front": c.front, "back": c.back} for c in req.cards]
        apkg_bytes = await asyncio.to_thread(
            build_anki_apkg_bytes, req.deck_title, payload, req.tag
        )
        return Response(
            content=apkg_bytes,
            media_type="application/octet-stream",
            headers={"Content-Disposition": 'attachment; filename="sakhr_deck.apkg"'},
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
