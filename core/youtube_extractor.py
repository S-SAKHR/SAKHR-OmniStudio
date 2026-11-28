import os
import re
import tempfile
from google import genai
from google.genai import types
from youtube_transcript_api import YouTubeTranscriptApi
import yt_dlp
from config import GEMINI_MODEL
from core.cache_db import get_cached_transcript, save_cached_transcript
from core.ingestor import transcribe_audio_bytes


def extract_video_id(url: str) -> str:
    cleaned = (url or "").strip()
    patterns = [
        r"(?:v=|/v/|/embed/|/shorts/|/live/)([A-Za-z0-9_-]{11})",
        r"(?:youtu\.be/)([A-Za-z0-9_-]{11})",
        r"^([A-Za-z0-9_-]{11})$",
    ]
    for pattern in patterns:
        match = re.search(pattern, cleaned)
        if match:
            return match.group(1)
    raise ValueError("Could not extract a valid 11-character YouTube video ID from the URL.")


def _fetch_captions_transcript(video_id: str) -> str:
    ytt = YouTubeTranscriptApi()
    transcript = ytt.fetch(video_id, languages=["en", "ar"])
    lines = [snippet.text.strip() for snippet in transcript if snippet.text and snippet.text.strip()]
    text = "\n".join(lines).strip()
    if not text:
        raise ValueError("Empty caption track returned.")
    return text


def _fetch_gemini_youtube_transcript(watch_url: str, gemini_api_key: str) -> str:
    if not gemini_api_key:
        raise ValueError("Gemini API key is required for direct YouTube fallback.")
    client = genai.Client(api_key=gemini_api_key)
    prompt = (
        "Transcribe the complete spoken content of this YouTube lecture accurately and in order. "
        "Keep all technical, medical, and scientific terms exact. Output clean transcript text only."
    )
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=types.Content(
            parts=[
                types.Part.from_uri(file_uri=watch_url, mime_type="video/mp4"),
                types.Part.from_text(text=prompt),
            ]
        ),
    )
    text = (response.text or "").strip()
    if not text:
        raise ValueError("Gemini returned an empty transcript for this video.")
    return text


def _fetch_ytdlp_groq_transcript(watch_url: str, groq_api_key: str) -> str:
    if not groq_api_key:
        raise ValueError("Groq API key is required for yt-dlp audio fallback.")
    with tempfile.TemporaryDirectory() as tmpdir:
        out_tmpl = os.path.join(tmpdir, "lecture.%(ext)s")
        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": out_tmpl,
            "quiet": True,
            "no_warnings": True,
            "postprocessors": [{
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "64",
            }],
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([watch_url])
        mp3_path = os.path.join(tmpdir, "lecture.mp3")
        with open(mp3_path, "rb") as f:
            audio_bytes = f.read()
    return transcribe_audio_bytes("lecture.mp3", audio_bytes, groq_api_key)


def get_youtube_transcript(url: str, gemini_api_key: str = "", groq_api_key: str = "") -> tuple[str, str]:
    video_id = extract_video_id(url)
    cache_key = f"yt:{video_id}"

    cached = get_cached_transcript(cache_key)
    if cached:
        return cached, "sqlite_cache"

    watch_url = f"https://www.youtube.com/watch?v={video_id}"

    try:
        text = _fetch_captions_transcript(video_id)
        save_cached_transcript(cache_key, "youtube_transcript_api", text)
        return text, "youtube_transcript_api"
    except Exception:
        pass

    try:
        text = _fetch_gemini_youtube_transcript(watch_url, gemini_api_key)
        save_cached_transcript(cache_key, "gemini_direct_youtube", text)
        return text, "gemini_direct_youtube"
    except Exception:
        text = _fetch_ytdlp_groq_transcript(watch_url, groq_api_key)
        save_cached_transcript(cache_key, "ytdlp_groq_whisper", text)
        return text, "ytdlp_groq_whisper"
