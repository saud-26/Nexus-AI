"""
NEXUS AI — Voice Agent
Speech-to-text (Whisper) and text-to-speech (Piper TTS) pipeline.
Records audio via sounddevice, transcribes with Whisper, and synthesizes speech.
"""

from __future__ import annotations

import asyncio
import io
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from loguru import logger

from backend.config import get_settings

settings = get_settings()

# Audio recording parameters optimized for Whisper
SAMPLE_RATE = 16000
CHANNELS = 1
DTYPE = "float32"


def record_audio(duration: float = 5.0) -> np.ndarray:
    """
    Record audio from the default microphone.

    Args:
        duration: Recording duration in seconds.

    Returns:
        NumPy array of audio samples at 16kHz.
    """
    try:
        import sounddevice as sd

        logger.info(f"Recording {duration}s of audio at {SAMPLE_RATE}Hz...")
        audio = sd.rec(
            int(duration * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype=DTYPE,
        )
        sd.wait()  # Block until recording completes
        logger.info(f"Recording complete: {len(audio)} samples")
        return audio.flatten()

    except ImportError:
        logger.error("sounddevice not installed")
        raise RuntimeError("sounddevice library not available")
    except Exception as exc:
        logger.error(f"Audio recording failed: {exc}")
        raise


def transcribe(audio: np.ndarray, model_size: str = "base") -> Dict[str, Any]:
    """
    Transcribe audio using OpenAI Whisper.

    Uses the 'base' model by default (~139MB, runs efficiently on CPU with 16GB RAM).

    Args:
        audio: NumPy array of audio samples (16kHz, mono).
        model_size: Whisper model size ('tiny', 'base', 'small', 'medium').

    Returns:
        Dict with text, language, and segments.
    """
    try:
        import whisper

        logger.info(f"Loading Whisper '{model_size}' model (CPU)...")
        model = whisper.load_model(model_size, device="cpu")

        # Whisper expects float32 audio normalized to [-1, 1]
        audio_float = audio.astype(np.float32)
        if np.max(np.abs(audio_float)) > 1.0:
            audio_float = audio_float / np.max(np.abs(audio_float))

        logger.info("Transcribing audio...")
        result = model.transcribe(
            audio_float,
            fp16=False,  # CPU doesn't support fp16
            language=None,  # Auto-detect language
        )

        logger.info(f"Transcription: '{result['text'][:80]}…' (lang={result.get('language', '?')})")

        return {
            "text": result["text"].strip(),
            "language": result.get("language", "unknown"),
            "segments": [
                {
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": seg["text"],
                }
                for seg in result.get("segments", [])
            ],
        }

    except ImportError:
        logger.error("openai-whisper not installed")
        raise RuntimeError("Whisper library not available")
    except Exception as exc:
        logger.error(f"Transcription failed: {exc}")
        raise


def transcribe_file(file_path: str, model_size: str = "base") -> Dict[str, Any]:
    """
    Transcribe an audio file using Whisper.

    Args:
        file_path: Path to the audio file (WAV, MP3, etc.).
        model_size: Whisper model size.

    Returns:
        Transcription result dict.
    """
    try:
        import whisper

        model = whisper.load_model(model_size, device="cpu")
        result = model.transcribe(file_path, fp16=False)

        return {
            "text": result["text"].strip(),
            "language": result.get("language", "unknown"),
            "segments": [
                {"start": s["start"], "end": s["end"], "text": s["text"]}
                for s in result.get("segments", [])
            ],
        }

    except Exception as exc:
        logger.error(f"File transcription failed: {exc}")
        raise


def text_to_speech(text: str, output_path: Optional[str] = None, voice: str = "en_US-lessac-medium") -> str:
    """
    Convert text to speech using Piper TTS via subprocess.

    Piper is a fast, lightweight neural TTS that runs entirely on CPU.
    Uses subprocess to avoid blocking the event loop.

    Args:
        text: Text to synthesize.
        output_path: Optional output WAV file path.
        voice: Piper voice model name.

    Returns:
        Path to the generated WAV file.
    """
    if output_path is None:
        output_path = str(Path(settings.CACHE_DIR) / "tts_output.wav")

    try:
        # Check if piper is available
        result = subprocess.run(
            ["piper", "--version"],
            capture_output=True,
            text=True,
            timeout=5,
        )

        # Generate speech
        process = subprocess.run(
            ["piper", "--model", voice, "--output_file", output_path],
            input=text,
            capture_output=True,
            text=True,
            timeout=30,
        )

        if process.returncode != 0:
            logger.error(f"Piper TTS failed: {process.stderr}")
            raise RuntimeError(f"Piper TTS error: {process.stderr}")

        logger.info(f"TTS generated: {output_path}")
        return output_path

    except FileNotFoundError:
        logger.warning("Piper TTS not installed — attempting espeak fallback")
        return _espeak_fallback(text, output_path)
    except Exception as exc:
        logger.error(f"TTS failed: {exc}")
        raise


def _espeak_fallback(text: str, output_path: str) -> str:
    """
    Fallback TTS using espeak-ng if Piper is not available.

    Args:
        text: Text to synthesize.
        output_path: Output WAV file path.

    Returns:
        Path to the generated WAV file.
    """
    try:
        subprocess.run(
            ["espeak-ng", "-w", output_path, text],
            capture_output=True,
            text=True,
            timeout=15,
        )
        logger.info(f"espeak-ng TTS generated: {output_path}")
        return output_path

    except FileNotFoundError:
        logger.error("Neither Piper nor espeak-ng is installed for TTS")
        raise RuntimeError("No TTS engine available. Install Piper or espeak-ng.")


def play_audio(file_path: str) -> None:
    """
    Play an audio file using sounddevice.

    Args:
        file_path: Path to the WAV file to play.
    """
    try:
        import sounddevice as sd
        import soundfile as sf

        data, sample_rate = sf.read(file_path)
        sd.play(data, sample_rate)
        sd.wait()
        logger.debug(f"Audio playback complete: {file_path}")

    except ImportError:
        logger.error("sounddevice/soundfile not installed for audio playback")
    except Exception as exc:
        logger.error(f"Audio playback failed: {exc}")


async def voice_pipeline(duration: float = 5.0, model: Optional[str] = None) -> Dict[str, Any]:
    """
    Full voice pipeline: record → transcribe → LLM response → TTS → play.

    Args:
        duration: Recording duration in seconds.
        model: Ollama model for generating response.

    Returns:
        Dict with transcript, response, and audio_path.
    """
    import ollama as ollama_client

    model = model or settings.MODEL_CHAT

    # 1. Record
    audio = await asyncio.to_thread(record_audio, duration)

    # 2. Transcribe
    transcription = await asyncio.to_thread(transcribe, audio)
    transcript = transcription["text"]

    if not transcript.strip():
        return {
            "transcript": "",
            "response": "I didn't catch that. Could you try again?",
            "audio_path": None,
        }

    # 3. Get LLM response
    try:
        client = ollama_client.Client(host=settings.OLLAMA_BASE_URL)
        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": "You are Nexus AI, a helpful voice assistant. Keep responses concise (2-3 sentences)."},
                {"role": "user", "content": transcript},
            ],
            options={"temperature": 0.7, "num_predict": 256},
        )
        reply = response["message"]["content"]
    except Exception as exc:
        logger.error(f"Ollama voice response failed: {exc}")
        reply = "I understood your message but had trouble generating a response."

    # 4. TTS
    try:
        audio_path = await asyncio.to_thread(text_to_speech, reply)
    except Exception:
        audio_path = None

    # 5. Play (optional, non-blocking)
    if audio_path:
        try:
            await asyncio.to_thread(play_audio, audio_path)
        except Exception:
            pass

    return {
        "transcript": transcript,
        "language": transcription.get("language", "unknown"),
        "response": reply,
        "audio_path": audio_path,
    }
