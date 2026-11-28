import asyncio
import os
from google import genai
from google.genai import types


async def get_youtube_duration(url: str) -> int | None:
    proc = await asyncio.create_subprocess_exec(
        "yt-dlp",
        "--print", "duration",
        "--no-playlist",
        "--js-runtimes", "node",
        url,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, _ = await proc.communicate()
    if proc.returncode == 0:
        lines = stdout.decode(errors="ignore").strip().splitlines()
        if lines and lines[0].isdigit():
            return int(lines[0])
    return None


async def transcribe_youtube_via_gemini(
    url: str,
    segment_minutes: int = 35,
    max_concurrency: int = 2,
) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required for Gemini YouTube transcription.")

    client = genai.Client(api_key=api_key)
    model_name = os.getenv("GEMINI_VIDEO_MODEL", "gemini-2.5-flash")
    prompt = (
        "Transcribe the spoken audio in this video segment verbatim. "
        "Accurately handle Arabic dialects (Yemeni, Egyptian, Levantine, Gulf, Maghrebi, MSA) "
        "and preserve all English medical or technical terms. Output only the transcript."
    )

    duration = await get_youtube_duration(url)
    segment_seconds = segment_minutes * 60

    if not duration or duration <= segment_seconds:
        ranges = [(None, None)]
    else:
        ranges = [
            (start, min(start + segment_seconds, duration))
            for start in range(0, duration, segment_seconds)
        ]

    total = len(ranges)
    sem = asyncio.Semaphore(max_concurrency)

    async def _transcribe_segment(idx: int, start: int | None, end: int | None) -> str:
        async with sem:
            if start is None:
                print("[Gemini 1/1] Transcribing full YouTube video...", flush=True)
                video_part = types.Part(file_data=types.FileData(file_uri=url))
            else:
                print(
                    f"[Gemini {idx}/{total}] Transcribing {start // 60}m-{end // 60}m...",
                    flush=True,
                )
                video_part = types.Part(
                    file_data=types.FileData(file_uri=url),
                    video_metadata=types.VideoMetadata(
                        start_offset=f"{start}s",
                        end_offset=f"{end}s",
                    ),
                )

            response = await asyncio.to_thread(
                client.models.generate_content,
                model=model_name,
                contents=types.Content(parts=[video_part, types.Part(text=prompt)]),
            )
            text = (response.text or "").strip()
            if not text:
                return ""

            header = (
                f"[Segment {idx}: {start // 60}m-{end // 60}m]\n"
                if start is not None
                else ""
            )
            return f"{header}{text}"

    tasks = [
        _transcribe_segment(idx, start, end)
        for idx, (start, end) in enumerate(ranges, start=1)
    ]
    results = await asyncio.gather(*tasks)
    return "\n\n".join(part for part in results if part).strip()
