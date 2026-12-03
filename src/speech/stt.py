# """
# Speech-to-Text (STT) — Whisper-based Arabic transcription.
# """

# from __future__ import annotations

# import os
# import re
# import shutil
# import tempfile
# import wave
# from pathlib import Path

# from dotenv import load_dotenv

# load_dotenv()

# _WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "small")
# _whisper_model = None

# _MIN_AUDIO_BYTES = 4_000
# _MIN_DURATION_SEC = 0.4

# # Common silence / low-energy Arabic & English Whisper hallucinations
# _HALLUCINATION_PHRASES = {
#     "نحن",
#     "شكرا",
#     "شكراً",
#     "شكرا لكم",
#     "شكراً لكم",
#     "شكرا للمشاهدة",
#     "شكراً للمشاهدة",
#     "اشتركوا في القناة",
#     "ترجمة",
#     "الله",
#     "سبحان الله",
#     "you",
#     "thank you",
#     "thanks for watching",
#     "subscribe",
# }


# def find_ffmpeg() -> str | None:
#     """Return path to ffmpeg executable if available on PATH or common locations."""
#     found = shutil.which("ffmpeg")
#     if found:
#         return found

#     if os.name == "nt":
#         winget_glob = list(
#             Path.home().glob(
#                 "AppData/Local/Microsoft/WinGet/Packages/**/ffmpeg.exe"
#             )
#         )
#         if winget_glob:
#             return str(winget_glob[0])

#     return None


# def is_ffmpeg_available() -> bool:
#     return find_ffmpeg() is not None


# def _ensure_ffmpeg_on_path() -> str:
#     ffmpeg_path = find_ffmpeg()
#     if not ffmpeg_path:
#         raise RuntimeError(
#             "ffmpeg is not installed or not on PATH. "
#             "Install it via `winget install Gyan.FFmpeg` (Windows) or "
#             "`brew install ffmpeg` (macOS), then restart your terminal and app."
#         )

#     ffmpeg_dir = str(Path(ffmpeg_path).parent)
#     current_path = os.environ.get("PATH", "")
#     if ffmpeg_dir.lower() not in current_path.lower():
#         os.environ["PATH"] = f"{ffmpeg_dir}{os.pathsep}{current_path}"

#     return ffmpeg_path


# def _get_model():
#     global _whisper_model
#     if _whisper_model is None:
#         _ensure_ffmpeg_on_path()
#         try:
#             import whisper
#         except ImportError as exc:
#             raise ImportError(
#                 "openai-whisper is not installed. Run: pip install openai-whisper"
#             ) from exc

#         device = "cuda" if _has_cuda() else "cpu"
#         _whisper_model = whisper.load_model(_WHISPER_MODEL_NAME, device=device)
#     return _whisper_model


# def _has_cuda() -> bool:
#     try:
#         import torch
#         return bool(torch.cuda.is_available())
#     except Exception:
#         return False


# def _wav_duration_seconds(path: Path) -> float | None:
#     try:
#         with wave.open(str(path), "rb") as wf:
#             frames = wf.getnframes()
#             rate = wf.getframerate()
#             if rate > 0:
#                 return frames / float(rate)
#     except Exception:
#         return None
#     return None


# def _normalize_for_check(text: str) -> str:
#     text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text.lower())
#     return re.sub(r"\s+", " ", text).strip()


# def _is_hallucination(text: str) -> bool:
#     cleaned = _normalize_for_check(text)
#     if not cleaned:
#         return True

#     words = cleaned.split()
#     if len(words) == 1 and words[0] in _HALLUCINATION_PHRASES:
#         return True

#     # Detect single-word or short-phrase repetition loops like "ونحن نحن نحن..."
#     if len(words) >= 4:
#         unique_ratio = len(set(words)) / len(words)
#         if unique_ratio < 0.35:
#             return True

#         # Check repeated n-grams (1 to 3 words)
#         for n in (1, 2, 3):
#             if len(words) >= n * 3:
#                 ngrams = [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]
#                 most_common_count = max(ngrams.count(ng) for ng in set(ngrams))
#                 if most_common_count >= 3 and (most_common_count * n) / len(words) >= 0.5:
#                     return True

#     if cleaned in _HALLUCINATION_PHRASES:
#         return True

#     return False


# def transcribe_file(path: str | Path, language: str = "ar") -> str:
#     file_path = Path(path)
#     if not file_path.exists():
#         return ""

#     if file_path.suffix.lower() == ".wav":
#         duration = _wav_duration_seconds(file_path)
#         if duration is not None and duration < _MIN_DURATION_SEC:
#             return ""

#     model = _get_model()
#     use_fp16 = _has_cuda()

#     result = model.transcribe(
#         str(file_path),
#         language=language,
#         fp16=use_fp16,
#         task="transcribe",
#         condition_on_previous_text=False,
#         no_speech_threshold=0.65,
#         logprob_threshold=-0.8,
#         compression_ratio_threshold=2.2,
#         initial_prompt="أسئلة طبية باللغة العربية الفصحى مثل الأعراض والأسباب والوقاية.",
#     )

#     text = (result.get("text") or "").strip()
#     if _is_hallucination(text):
#         return ""

#     return text

# def stt_ready() -> bool:
#     if os.getenv("STT_PROVIDER", "local").lower() == "groq":
#         return bool(os.getenv("GROQ_API_KEY"))
#     return is_ffmpeg_available()


# def _transcribe_groq(path, language="ar"):
#     from groq import Groq
#     with open(path, "rb") as f:
#         out = Groq(api_key=os.environ["GROQ_API_KEY"]).audio.transcriptions.create(
#             file=(Path(path).name, f.read()),
#             model=os.getenv("GROQ_STT_MODEL", "whisper-large-v3"),
#             language=language,
#             response_format="text",
#             temperature=0.0,
#             prompt="سؤال طبي بالعربية عن الأعراض أو الأسباب أو الوقاية.",
#         )
#     return (out if isinstance(out, str) else getattr(out, "text", "")).strip()

# def transcribe_bytes(
#     audio_bytes: bytes,
#     suffix: str = ".wav",
#     language: str = "ar",
# ) -> str:
#     if not audio_bytes or len(audio_bytes) < _MIN_AUDIO_BYTES:
#         return ""

#     safe_suffix = suffix if suffix.startswith(".") else f".{suffix}"
#     with tempfile.NamedTemporaryFile(suffix=safe_suffix, delete=False) as tmp:
#         tmp.write(audio_bytes)
#         tmp_path = tmp.name

#     try:
#         return transcribe_file(tmp_path, language=language)
#     finally:
#         Path(tmp_path).unlink(missing_ok=True)




from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

_MIN_AUDIO_BYTES = 4_000
_MIN_DURATION_SEC = 0.4

AZURE_MODEL = os.getenv("STT_MODEL", "MAI-Transcribe-2")
AZURE_API_VERSION = "2025-10-15"

_HALLUCINATION_PHRASES = {
    "نحن", "شكرا", "شكراً", "شكرا لكم", "شكراً لكم",
    "شكرا للمشاهدة", "شكراً للمشاهدة", "اشتركوا في القناة",
    "ترجمة", "الله", "سبحان الله",
    "you", "thank you", "thanks for watching", "subscribe",
}

_whisper_model = None


def find_ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def is_ffmpeg_available() -> bool:
    return find_ffmpeg() is not None


def _ensure_ffmpeg_on_path() -> str:
    ffmpeg_path = find_ffmpeg()

    if not ffmpeg_path:
        raise RuntimeError(
            "ffmpeg is not installed or not on PATH. "
            "Install it via winget install Gyan.FFmpeg "
            "on Windows, then restart your terminal."
        )

    ffmpeg_dir = str(Path(ffmpeg_path).parent)
    current_path = os.environ.get("PATH", "")

    if ffmpeg_dir.lower() not in current_path.lower():
        os.environ["PATH"] = f"{ffmpeg_dir}{os.pathsep}{current_path}"

    return ffmpeg_path


def _wav_duration_seconds(path: Path) -> float | None:
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()

            if rate > 0:
                return frames / float(rate)
    except Exception:
        return None

    return None


def _normalize_for_check(text: str) -> str:
    text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def _is_hallucination(text: str) -> bool:
    cleaned = _normalize_for_check(text)

    if not cleaned:
        return True

    words = cleaned.split()

    if len(words) == 1 and words[0] in _HALLUCINATION_PHRASES:
        return True

    if len(words) >= 4:
        unique_ratio = len(set(words)) / len(words)

        if unique_ratio < 0.35:
            return True

    for n in (1, 2, 3):
        if len(words) >= n * 3:
            ngrams = [
                " ".join(words[i:i + n])
                for i in range(len(words) - n + 1)
            ]

            most_common_count = max(
                ngrams.count(ng) for ng in set(ngrams)
            )

            if (
                most_common_count >= 3
                and (most_common_count * n) / len(words) >= 0.5
            ):
                return True

    return cleaned in _HALLUCINATION_PHRASES


def _convert_to_wav(path: Path) -> Path:
    """Convert unsupported audio formats to WAV for Azure."""
    if path.suffix.lower() in {".wav", ".mp3", ".flac"}:
        return path

    ffmpeg = _ensure_ffmpeg_on_path()

    output = Path(tempfile.mktemp(suffix=".wav"))

    result = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i", str(path),
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            str(output),
        ],
        capture_output=True,
        check=False,
    )

    if result.returncode != 0 or not output.exists():
        output.unlink(missing_ok=True)
        raise RuntimeError(
            f"Audio conversion failed: {result.stderr.decode(errors='replace')}"
        )

    return output


def _transcribe_azure(path: Path, language: str = "ar") -> str:
    api_key = os.getenv("AZURE_SPEECH_KEY")
    endpoint = os.getenv("AZURE_SPEECH_ENDPOINT", "").rstrip("/")

    if not api_key or not endpoint:
        raise ValueError(
            "AZURE_SPEECH_KEY and AZURE_SPEECH_ENDPOINT must be configured."
        )

    converted_path = _convert_to_wav(path)

    try:
        definition = {
            "locales": [language],
            "enhancedMode": {
                "enabled": True,
                "model": AZURE_MODEL,
            },
        }

        mime_types = {
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".flac": "audio/flac",
        }

        with open(converted_path, "rb") as audio_file:
            response = httpx.post(
                (
                    f"{endpoint}/speechtotext/transcriptions:transcribe"
                    f"?api-version={AZURE_API_VERSION}"
                ),
                headers={
                    "Ocp-Apim-Subscription-Key": api_key,
                },
                data={
                    "definition": json.dumps(definition),
                },
                files={
                    "audio": (
                        converted_path.name,
                        audio_file,
                        mime_types.get(
                            converted_path.suffix.lower(),
                            "application/octet-stream",
                        ),
                    )
                },
                timeout=300,
            )

        response.raise_for_status()
        result = response.json()

        combined = result.get("combinedPhrases", [])

        if combined:
            return " ".join(
                item.get("text", "").strip()
                for item in combined
                if item.get("text")
            ).strip()

        phrases = result.get("phrases", [])

        return " ".join(
            item.get("text", "").strip()
            for item in phrases
            if item.get("text")
        ).strip()

    finally:
        if converted_path != path:
            converted_path.unlink(missing_ok=True)


def _transcribe_groq(path: Path, language: str = "ar") -> str:
    from groq import Groq

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing.")

    with open(path, "rb") as f:
        result = Groq(api_key=api_key).audio.transcriptions.create(
            file=(path.name, f.read()),
            model=os.getenv("STT_MODEL", "whisper-large-v3"),
            language=language,
            response_format="text",
            temperature=0,
            prompt=os.getenv("STT_PROMPT", ""),
        )

    text = (
        result
        if isinstance(result, str)
        else getattr(result, "text", "")
    ).strip()

    print("STT RESULT:", repr(text))
    return text


def _get_model():
    global _whisper_model

    if _whisper_model is None:
        _ensure_ffmpeg_on_path()

        try:
            import whisper
        except ImportError as exc:
            raise ImportError(
                "openai-whisper is not installed. "
                "Run: pip install openai-whisper"
            ) from exc

        device = "cuda" if _has_cuda() else "cpu"
        _whisper_model = whisper.load_model(
            os.getenv("WHISPER_MODEL", "small"),
            device=device,
        )

    return _whisper_model


def _has_cuda() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def transcribe_file(path: str | Path, language: str = "ar") -> str:
    file_path = Path(path)

    if not file_path.exists():
        return ""

    if file_path.stat().st_size < _MIN_AUDIO_BYTES:
        return ""

    if file_path.suffix.lower() == ".wav":
        duration = _wav_duration_seconds(file_path)

        if duration is not None and duration < _MIN_DURATION_SEC:
            return ""

    provider = os.getenv("STT_PROVIDER", "groq").lower()

    if provider == "groq":
        text = _transcribe_groq(file_path, language)

    elif provider == "azure":
        text = _transcribe_azure(file_path, language)

    elif provider == "local":
        model = _get_model()

        result = model.transcribe(
            str(file_path),
            language=language,
            fp16=_has_cuda(),
            task="transcribe",
            condition_on_previous_text=False,
            no_speech_threshold=0.65,
            logprob_threshold=-0.8,
            compression_ratio_threshold=2.2,
        )

        text = (result.get("text") or "").strip()

    else:
        raise ValueError(f"Unsupported STT_PROVIDER: {provider}")

    if _is_hallucination(text):
        return ""

    return text


def stt_ready() -> bool:
    provider = os.getenv("STT_PROVIDER", "groq").lower()

    if provider == "groq":
        return bool(os.getenv("GROQ_API_KEY"))

    if provider == "azure":
        return bool(
            os.getenv("AZURE_SPEECH_KEY")
            and os.getenv("AZURE_SPEECH_ENDPOINT")
        )

    if provider == "local":
        return is_ffmpeg_available()

    return False


def transcribe_bytes(
    audio_bytes: bytes,
    suffix: str = ".wav",
    language: str = "ar",
) -> str:
    if not audio_bytes or len(audio_bytes) < _MIN_AUDIO_BYTES:
        return ""

    safe_suffix = suffix if suffix.startswith(".") else f".{suffix}"

    with tempfile.NamedTemporaryFile(
        suffix=safe_suffix,
        delete=False,
    ) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        return transcribe_file(tmp_path, language=language)
    finally:
        Path(tmp_path).unlink(missing_ok=True)