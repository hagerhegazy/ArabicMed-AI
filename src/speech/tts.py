# """
# Text-to-Speech (TTS) — Arabic voice synthesis.

# Provider order (env TTS_PROVIDER = edge | gtts, default edge with automatic fallback):
#   1. edge-tts : Microsoft neural Arabic voices (natural, free, no API key). Unofficial endpoint.
#   2. gTTS     : Google Translate voice (robotic, free, no key). Unofficial endpoint.

# Both need internet access. Voice: env TTS_VOICE (default ar-EG-SalmaNeural;
# others: ar-EG-ShakirNeural, ar-SA-ZariyahNeural, ar-SA-HamedNeural).
# """

# from __future__ import annotations

# import asyncio
# import io
# import os
# import re


# def prepare_text_for_speech(text: str) -> str:
#     """Remove [N] citation markers and markdown so the voice reads smoothly."""
#     cleaned = re.sub(r"\[\d+\]", "", text)
#     cleaned = re.sub(r"[*_`#>]+", " ", cleaned)
#     cleaned = re.sub(r"(?m)^\s*-\s+", "", cleaned)
#     return re.sub(r"\s+", " ", cleaned).strip()


# def _edge(text: str, voice: str) -> bytes:
#     import edge_tts  # pip install edge-tts

#     async def run() -> bytes:
#         buf = bytearray()
#         async for chunk in edge_tts.Communicate(text, voice).stream():
#             if chunk["type"] == "audio":
#                 buf.extend(chunk["data"])
#         return bytes(buf)

#     try:
#         return asyncio.run(run())
#     except RuntimeError:                      # an event loop is already running in this thread
#         loop = asyncio.new_event_loop()
#         try:
#             return loop.run_until_complete(run())
#         finally:
#             loop.close()


# def _gtts(text: str, lang: str, slow: bool) -> bytes:
#     from gtts import gTTS

#     buf = io.BytesIO()
#     gTTS(text=text, lang=lang, slow=slow).write_to_fp(buf)
#     return buf.getvalue()


# def synthesize(text: str, lang: str = "ar", slow: bool = False, max_chars: int = 1500) -> bytes:
#     """Return MP3 bytes for the given Arabic text. Raises RuntimeError with both causes if all providers fail."""
#     spoken = prepare_text_for_speech(text)
#     if not spoken:
#         raise ValueError("Cannot synthesize empty speech text.")
#     if len(spoken) > max_chars:
#         spoken = spoken[:max_chars].rsplit(" ", 1)[0].strip()

#     order = ["edge", "gtts"] if os.getenv("TTS_PROVIDER", "edge").lower() == "edge" else ["gtts", "edge"]
#     voice = os.getenv("TTS_VOICE", "ar-EG-SalmaNeural")
#     errors: list[str] = []
#     for provider in order:
#         try:
#             audio = _edge(spoken, voice) if provider == "edge" else _gtts(spoken, lang, slow)
#             if audio:
#                 return audio
#             errors.append(f"{provider}: empty audio")
#         except Exception as exc:  # noqa: BLE001
#             errors.append(f"{provider}: {type(exc).__name__}: {exc}")
#     raise RuntimeError("TTS failed -> " + " | ".join(errors))





from __future__ import annotations

import asyncio
import os
import re


def prepare_text_for_speech(text: str) -> str:
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"[*_`#>]+", " ", text)
    text = re.sub(r"(?m)^\s*-\s+", "", text)
    return re.sub(r"\s+", " ", text).strip()


async def _edge(text: str, voice: str) -> bytes:
    import edge_tts

    audio = bytearray()

    async for chunk in edge_tts.Communicate(text, voice).stream():
        if chunk["type"] == "audio":
            audio.extend(chunk["data"])

    return bytes(audio)


def synthesize(
    text: str,
    lang: str = "ar",
    slow: bool = False,
    max_chars: int = 1500
) -> bytes:

    spoken = prepare_text_for_speech(text)

    if not spoken:
        raise ValueError("Cannot synthesize empty speech text.")

    if len(spoken) > max_chars:
        spoken = spoken[:max_chars].rsplit(" ", 1)[0]

    voice = os.getenv("TTS_VOICE", "ar-SA-ZariyahNeural")

    try:
        return asyncio.run(_edge(spoken, voice))
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(_edge(spoken, voice))
        finally:
            loop.close()
