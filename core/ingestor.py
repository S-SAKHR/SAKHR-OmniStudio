import glob
import hashlib
import io
import os
import shutil
import subprocess
import tempfile
from google import genai
from google.genai import types
from groq import Groq
from pypdf import PdfReader
from docx import Document
from config import GEMINI_MODEL, WHISPER_MODEL
from core.cache_db import get_cached_transcript, save_cached_transcript


def extract_text_from_upload(filename: str, content: bytes) -> str:
    lower = filename.lower()
    stream = io.BytesIO(content)

    if lower.endswith(".pdf"):
        reader = PdfReader(stream)
        return "\n".join((page.extract_text() or "") for page in reader.pages).strip()

    if lower.endswith(".docx"):
        doc = Document(stream)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip()).strip()

    if lower.endswith(".txt"):
        return content.decode("utf-8", errors="ignore").strip()

    raise ValueError("Unsupported file type. Use PDF, DOCX, or TXT.")


def extract_text_from_image(filename: str, content: bytes, gemini_api_key: str) -> str:
    if not gemini_api_key:
        raise ValueError("Gemini API key is required for image/slide extraction.")
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else "png"
    mime_map = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}
    mime_type = mime_map.get(ext, "image/png")

    client = genai.Client(api_key=gemini_api_key)
    prompt = (
        "Extract every piece of text, formula, table, and diagram relationship visible in this image. "
        "Organize the extracted content clearly with headings and bullet points so it can be used for study or analysis."
    )
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            types.Part.from_bytes(data=content, mime_type=mime_type),
            prompt,
        ],
    )
    return (resp.text or "").strip()


def _split_audio_with_ffmpeg(input_path: str, out_dir: str, segment_seconds: int = 900) -> list[str]:
    if not shutil.which("ffmpeg"):
        return [input_path]
    pattern = os.path.join(out_dir, "chunk_%03d.mp3")
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k",
        "-f", "segment", "-segment_time", str(segment_seconds),
        pattern,
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    chunks = sorted(glob.glob(os.path.join(out_dir, "chunk_*.mp3")))
    return chunks if chunks else [input_path]


def transcribe_audio_bytes(filename: str, content: bytes, groq_api_key: str) -> str:
    digest = hashlib.sha256(content).hexdigest()[:24]
    cache_key = f"audio:{digest}"
    cached = get_cached_transcript(cache_key)
    if cached:
        return cached

    if not groq_api_key:
        raise ValueError("Groq API key is required for audio transcription.")

    client = Groq(api_key=groq_api_key)
    with tempfile.TemporaryDirectory() as tmpdir:
        ext = os.path.splitext(filename)[1] or ".mp3"
        src_path = os.path.join(tmpdir, f"input{ext}")
        with open(src_path, "wb") as f:
            f.write(content)

        chunk_paths = _split_audio_with_ffmpeg(src_path, tmpdir, segment_seconds=900)
        transcripts: list[str] = []
        for idx, cpath in enumerate(chunk_paths, start=1):
            with open(cpath, "rb") as cf:
                chunk_bytes = cf.read()
            res = client.audio.transcriptions.create(
                file=(f"part_{idx}.mp3", chunk_bytes),
                model=WHISPER_MODEL,
                response_format="text",
            )
            part_text = str(res).strip()
            if part_text:
                transcripts.append(part_text)

    full_text = "\n\n".join(transcripts).strip()
    if full_text:
        save_cached_transcript(cache_key, "groq_whisper_chunked", full_text)
    return full_text
