import os
from dataclasses import dataclass
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()


@dataclass
class ProviderConfig:
    name: str
    base_url: str
    api_key: str
    model: str


class LLMRouter:
    def __init__(self, timeout: float = 30.0) -> None:
        self.providers: list[ProviderConfig] = []

        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        if gemini_key:
            self.providers.append(
                ProviderConfig(
                    name="GeminiLite",
                    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                    api_key=gemini_key,
                    model="gemini-3.5-flash-lite",
                )
            )

        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        if groq_key:
            self.providers.append(
                ProviderConfig(
                    name="Groq",
                    base_url="https://api.groq.com/openai/v1",
                    api_key=groq_key,
                    model="openai/gpt-oss-120b",
                )
            )

        if not self.providers:
            raise RuntimeError("No API keys found. Set GEMINI_API_KEY or GROQ_API_KEY in .env.")

        self.clients = {
            p.name: AsyncOpenAI(
                base_url=p.base_url,
                api_key=p.api_key,
                timeout=timeout,
                max_retries=0,
            )
            for p in self.providers
        }

    async def generate(
        self,
        prompt: str,
        system_prompt: str = "You are a concise, accurate medical and software study assistant.",
        temperature: float = 0.3,
        max_tokens: int = 1500,
    ) -> dict:
        errors: list[str] = []

        for provider in self.providers:
            client = self.clients[provider.name]
            try:
                response = await client.chat.completions.create(
                    model=provider.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                content = response.choices[0].message.content or ""
                if not content.strip():
                    raise ValueError("Empty response returned.")

                return {
                    "provider": provider.name,
                    "model": provider.model,
                    "text": content.strip(),
                }
            except Exception as exc:
                errors.append(f"{provider.name}: {exc}")

        raise RuntimeError("All LLM providers failed:\n" + "\n".join(errors))

    async def transcribe_audio(self, filename: str, audio_bytes: bytes) -> str:
        groq_client = self.clients.get("Groq")
        if not groq_client:
            raise RuntimeError("GROQ_API_KEY is required for Whisper audio transcription.")

        transcript = await groq_client.audio.transcriptions.create(
            model="whisper-large-v3-turbo",
            file=(filename, audio_bytes),
        )
        return transcript.text.strip()

    async def close(self) -> None:
        for client in self.clients.values():
            await client.close()
