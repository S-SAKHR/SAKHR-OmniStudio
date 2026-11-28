import asyncio
import os
import time
from dataclasses import dataclass
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()


@dataclass
class ProbeTarget:
    provider: str
    env_var: str
    base_url: str
    model: str
    extra_kwargs: dict


TARGETS: list[ProbeTarget] = [
    ProbeTarget(
        provider="GeminiLite",
        env_var="GEMINI_API_KEY",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        model="gemini-3.5-flash-lite",
        extra_kwargs={},
    ),
    ProbeTarget(
        provider="Gemini4",
        env_var="GEMINI_API_KEY",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        model="gemini-4-hydrogen",
        extra_kwargs={"reasoning_effort": "low"},
    ),
    ProbeTarget(
        provider="Groq",
        env_var="GROQ_API_KEY",
        base_url="https://api.groq.com/openai/v1",
        model="openai/gpt-oss-120b",
        extra_kwargs={},
    ),
]

TEST_PROMPT = (
    "Explain in 3 concise bullet points how osmotic pressure drives fluid "
    "movement across a capillary membrane."
)


async def probe_target(target: ProbeTarget) -> dict:
    api_key = os.getenv(target.env_var, "").strip()
    if not api_key:
        return {
            "provider": target.provider,
            "model": target.model,
            "status": "SKIPPED (no key)",
            "latency_s": "-",
            "tok_per_s": "-",
            "preview": f"Set {target.env_var} in .env to test",
        }

    client = AsyncOpenAI(base_url=target.base_url, api_key=api_key)
    start = time.perf_counter()
    first_token_time = None
    chunks: list[str] = []

    try:
        stream = await client.chat.completions.create(
            model=target.model,
            messages=[{"role": "user", "content": TEST_PROMPT}],
            max_tokens=500,
            temperature=0.2,
            stream=True,
            **target.extra_kwargs,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                chunks.append(delta)

        end = time.perf_counter()
        total_time = end - start
        ttft = (first_token_time - start) if first_token_time else total_time
        text = "".join(chunks).strip()
        est_tokens = max(1, int(len(text.split()) * 1.33))
        gen_time = max(0.05, end - (first_token_time or start))
        tps = round(est_tokens / gen_time, 1)

        return {
            "provider": target.provider,
            "model": target.model,
            "status": f"OK (TTFT {ttft:.2f}s)",
            "latency_s": f"{total_time:.2f}s",
            "tok_per_s": f"{tps} tok/s",
            "preview": text.replace("\n", " ")[:75] + "...",
        }
    except Exception as exc:
        elapsed = time.perf_counter() - start
        return {
            "provider": target.provider,
            "model": target.model,
            "status": f"ERROR ({elapsed:.2f}s)",
            "latency_s": "-",
            "tok_per_s": "-",
            "preview": str(exc)[:80],
        }
    finally:
        await client.close()


async def main() -> None:
    print("Probing providers concurrently...\n")
    results = await asyncio.gather(*(probe_target(t) for t in TARGETS))

    header = f"{'Provider':<13} {'Status':<20} {'Total':<8} {'Speed':<12} {'Model / Details'}"
    print(header)
    print("-" * 92)
    for r in results:
        print(
            f"{r['provider']:<13} "
            f"{r['status']:<20} "
            f"{r['latency_s']:<8} "
            f"{r['tok_per_s']:<12} "
            f"{r['model']} -> {r['preview']}"
        )


if __name__ == "__main__":
    asyncio.run(main())
