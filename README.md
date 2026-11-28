# SAKHR OmniStudio

A mobile-friendly AI study assistant built with **FastAPI**, **SQLite**, and multi-provider LLM routing (**Gemini** + **Groq**).

## Features
- **Multi-Provider LLM Router:** Automatic fallback between Gemini and Groq.
- **Long-Lecture Audio Pipeline:** Splits 2+ hour recordings with `ffmpeg`, transcribes via Groq Whisper, and organizes all topics.
- **Study Modes:** Full Lecture Notes, Exact Transcript, Summary, Flashcards, and Exam MCQs.
- **YouTube Processing:** Extracts transcripts from YouTube URLs.
- **SQLite History & Exports:** Local `omnistudio.db` storage with `.md` and AnkiDroid `.csv` exports.

## Quick Start
1. Install dependencies: `pip install -r requirements.txt` (requires `ffmpeg`).
2. Add `GEMINI_API_KEY` and `GROQ_API_KEY` to `.env`.
3. Start the server: `./start.sh` (or `./start.sh 8001`).
4. Run tests: `pytest -v`.
