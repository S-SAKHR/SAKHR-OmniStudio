import asyncio
import re
import tempfile
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field
from pypdf import PdfReader
from youtube_transcript_api import YouTubeTranscriptApi
from core.anki_export import flashcards_to_csv
from core.gemini_youtube import transcribe_youtube_via_gemini
from core.llm_router import LLMRouter
from core.storage import delete_entry, get_entry, init_db, list_entries, save_entry

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".webm", ".mp4", ".flac", ".aac", ".amr", ".3gp", ".opus", ".wma"}
TEXT_EXTS = {".txt", ".md"}
CHUNK_SECONDS = 900  # 15 minutes per chunk

MODE_PROMPTS = {
    "verbatim_transcript": (
        "You are an expert multilingual & Arabic-dialect verbatim transcript editor. "
        "Clean up the raw transcript below by fixing punctuation, spelling, and misheard medical/technical terms.\n"
        "STRICT RULES:\n"
        "- Keep EVERY sentence, example, and detail the speaker said in the exact original order.\n"
        "- Do NOT summarize, shorten, or omit anything.\n"
        "- If the speaker uses any Arabic dialect (Yemeni, Egyptian, Levantine, Gulf, Maghrebi, etc.), "
        "accurately understand the dialect and write it in clear, faithful Modern Standard Arabic (الفصحى) "
        "while keeping all English medical/technical terms intact.\n"
        "- Do NOT add introductions or commentary—only organize into clean paragraphs.\n\n"
        "Raw Transcript:\n"
    ),
    "lecture_notes": (
        "You are an expert medical and technical lecture organizer fluent in English and all Arabic dialects "
        "(Yemeni, Egyptian, Levantine, Gulf, Maghrebi, and MSA). Read the entire transcript below and produce "
        "comprehensive, well-organized study notes covering EVERY topic without skipping important details.\n"
        "Respond in the same primary language as the lecture (using clear Modern Standard Arabic for Arabic lectures "
        "while keeping English medical/coding terms). Structure your response with:\n"
        "1. Table of Contents (all topics in order)\n"
        "2. Detailed Topic-by-Topic Breakdown (mechanisms, definitions, drug/disease names, and speaker's emphasis)\n"
        "3. High-Yield Clinical & Exam Takeaways\n\n"
        "Transcript:\n"
    ),
    "summary": "Create a structured, high-yield study summary with key definitions and takeaways (understand any Arabic dialect accurately and write in clear Arabic or English matching the source):\n\n",
    "flashcards": "Generate 10 concise Q&A flashcards (format: Q: ... / A: ...) covering the most important concepts in the following content:\n\n",
    "mcq": "Write 5 multiple-choice exam questions (4 options A-D each) with the correct answer and a 1-sentence explanation for each based on the following content:\n\n",
}


def extract_youtube_id(url: str) -> str:
    match = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})", url)
    if not match:
        raise ValueError("Invalid YouTube URL.")
    return match.group(1)


def fetch_youtube_transcript(video_id: str) -> str:
    api = YouTubeTranscriptApi()
    if hasattr(api, "fetch"):
        snippets = api.fetch(video_id, languages=["ar", "en"])
        return " ".join(s.text for s in snippets).strip()
    snippets = YouTubeTranscriptApi.get_transcript(video_id, languages=["ar", "en"])
    return " ".join(s["text"] for s in snippets).strip()


async def download_youtube_audio(url: str) -> tuple[bytes, str]:
    with tempfile.TemporaryDirectory() as tmpdir:
        out_template = str(Path(tmpdir) / "yt_audio.%(ext)s")
        proc = await asyncio.create_subprocess_exec(
            "yt-dlp",
            "-f", "bestaudio/best",
            "--no-playlist", "--js-runtimes", "node",
            "-o", out_template,
            url,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"yt-dlp download failed: {stderr.decode(errors='ignore')[:200]}")

        files = list(Path(tmpdir).glob("yt_audio.*"))
        if not files:
            raise RuntimeError("yt-dlp did not produce an audio file.")
        audio_file = files[0]
        return audio_file.read_bytes(), audio_file.suffix.lower() or ".webm"


async def split_audio_into_chunks(raw_bytes: bytes, ext: str) -> list[tuple[str, bytes]]:
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / f"input{ext}"
        out_pattern = Path(tmpdir) / "chunk_%03d.mp3"
        in_path.write_bytes(raw_bytes)

        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-y", "-i", str(in_path),
            "-ar", "16000", "-ac", "1", "-b:a", "32k",
            "-f", "segment", "-segment_time", str(CHUNK_SECONDS),
            str(out_pattern),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"Audio chunking failed: {stderr.decode(errors='ignore')[:150]}")

        chunk_files = sorted(Path(tmpdir).glob("chunk_*.mp3"))
        if not chunk_files:
            raise RuntimeError("No audio chunks were produced.")
        return [(f.name, f.read_bytes()) for f in chunk_files]


async def transcribe_long_audio(llm: LLMRouter, raw_bytes: bytes, ext: str) -> str:
    chunks = await split_audio_into_chunks(raw_bytes, ext)
    parts: list[str] = []
    for idx, (chunk_name, chunk_bytes) in enumerate(chunks, start=1):
        print(f"[3/4] Transcribing audio chunk {idx}/{len(chunks)} via Groq Whisper...", flush=True)
        text = await llm.transcribe_audio(chunk_name, chunk_bytes)
        if text:
            parts.append(f"[Part {idx}]\n{text}")
    return "\n\n".join(parts).strip()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    app.state.llm = LLMRouter(timeout=180.0)
    yield
    await app.state.llm.close()


app = FastAPI(title="SAKHR OmniStudio LLM API", lifespan=lifespan)


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    system_prompt: str = "You are a concise, accurate medical and software study assistant."
    temperature: float = Field(default=0.3, ge=0.0, le=1.5)
    max_tokens: int = Field(default=2048, ge=1, le=8192)


class YouTubeRequest(BaseModel):
    url: str = Field(..., min_length=10)
    mode: str = "lecture_notes"


@app.get("/")
async def home():
    return FileResponse("static/index.html")


@app.get("/health")
async def health(request: Request):
    active = [p.name for p in request.app.state.llm.providers]
    return {"status": "ok", "providers": active}


@app.get("/history")
async def history_list():
    return {"items": list_entries()}


@app.get("/history/{entry_id}")
async def history_detail(entry_id: int):
    entry = get_entry(entry_id)
    if not entry:
        raise HTTPException(status_code=404, detail="History item not found.")
    return entry


@app.delete("/history/{entry_id}")
async def history_delete(entry_id: int):
    if not delete_entry(entry_id):
        raise HTTPException(status_code=404, detail="History item not found.")
    return {"status": "deleted", "id": entry_id}


@app.get("/history/{entry_id}/download")
async def history_download(entry_id: int):
    entry = get_entry(entry_id)
    if not entry:
        raise HTTPException(status_code=404, detail="History item not found.")
    safe_name = f"SAKHR_{entry['mode']}_{entry['id']}.md"
    return PlainTextResponse(
        content=entry["content"],
        headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
    )


@app.get("/history/{entry_id}/anki")
async def history_anki_export(entry_id: int):
    entry = get_entry(entry_id)
    if not entry:
        raise HTTPException(status_code=404, detail="History item not found.")
    csv_data = flashcards_to_csv(entry["content"])
    if not csv_data.strip():
        raise HTTPException(status_code=422, detail="No Q:/A: flashcards found in this entry.")
    safe_name = f"SAKHR_anki_{entry['id']}.csv"
    return PlainTextResponse(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
    )


@app.post("/chat")
async def chat(payload: ChatRequest, request: Request):
    try:
        result = await request.app.state.llm.generate(
            prompt=payload.prompt,
            system_prompt=payload.system_prompt,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
        )
        entry_id = save_entry(payload.prompt[:50], "chat", result["provider"], result["text"])
        result["id"] = entry_id
        return result
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.post("/youtube")
async def process_youtube(payload: YouTubeRequest, request: Request):
    try:
        video_id = extract_youtube_id(payload.url)
        try:
            transcript = await asyncio.to_thread(fetch_youtube_transcript, video_id)
        except Exception:
            try:
                transcript = await transcribe_youtube_via_gemini(payload.url)
            except Exception as gem_exc:
                print(f"[Fallback] Gemini direct YouTube failed ({gem_exc}); trying yt-dlp...", flush=True)
            print("[1/4] Captions unavailable. Downloading YouTube audio via yt-dlp...", flush=True)
            raw_audio, ext = await download_youtube_audio(payload.url)
            print(f"[2/4] Downloaded {len(raw_audio)//1024} KB. Splitting & transcribing...", flush=True)
            transcript = await transcribe_long_audio(request.app.state.llm, raw_audio, ext)

        if not transcript:
            raise HTTPException(status_code=422, detail="Could not extract speech or captions from this video.")

        instruction = MODE_PROMPTS.get(payload.mode, MODE_PROMPTS["lecture_notes"])
        token_limit = 8192 if payload.mode == "verbatim_transcript" else (4096 if payload.mode == "lecture_notes" else 1800)

        print(f"[4/4] Formatting output ({payload.mode}) with LLM...", flush=True)
        result = await request.app.state.llm.generate(
            prompt=instruction + transcript[:150000],
            temperature=0.1 if payload.mode == "verbatim_transcript" else 0.3,
            max_tokens=token_limit,
        )
        title = f"YT:{video_id}"
        entry_id = save_entry(title, payload.mode, result["provider"], result["text"])
        return {
            "id": entry_id,
            "filename": title,
            "mode": payload.mode,
            "provider": result["provider"],
            "model": result["model"],
            "text": result["text"],
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"YouTube processing failed: {exc}")


@app.post("/upload")
async def upload_file(
    request: Request,
    file: UploadFile = File(...),
    mode: str = Form("lecture_notes"),
):
    filename = file.filename or "upload"
    ext = Path(filename).suffix.lower()
    raw = await file.read()

    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        if ext in AUDIO_EXTS:
            extracted_text = await transcribe_long_audio(request.app.state.llm, raw, ext)
        elif ext == ".pdf":
            reader = PdfReader(BytesIO(raw))
            extracted_text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
        elif ext in TEXT_EXTS:
            extracted_text = raw.decode("utf-8", errors="ignore").strip()
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}'. Use PDF, TXT, or audio.",
            )

        if not extracted_text:
            raise HTTPException(status_code=422, detail="Could not extract text from this file.")

        instruction = MODE_PROMPTS.get(mode, MODE_PROMPTS["lecture_notes"])
        token_limit = 8192 if mode == "verbatim_transcript" else (4096 if mode == "lecture_notes" else 1800)

        result = await request.app.state.llm.generate(
            prompt=instruction + extracted_text[:150000],
            temperature=0.1 if mode == "verbatim_transcript" else 0.3,
            max_tokens=token_limit,
        )
        entry_id = save_entry(filename, mode, result["provider"], result["text"])
        return {
            "id": entry_id,
            "filename": filename,
            "mode": mode,
            "provider": result["provider"],
            "model": result["model"],
            "text": result["text"],
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))
