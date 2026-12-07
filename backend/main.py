"""Local-only FastAPI backend for offline Tamil audio-to-text using faster-whisper."""

from __future__ import annotations

import gc
import json
import logging
import mimetypes
import os
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel
from google import genai
from google.genai import types
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("audiototext")

app = FastAPI(
    title="Tamil AudioToText Local API",
    description="100% local offline speech-to-text powered by faster-whisper.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SAMPLE_RATE = 16000
CHUNK_SECONDS = 20

MODEL_CATALOG: list[dict[str, Any]] = [
    {
        "id": "tiny",
        "label": "Tiny (~75 MB) · Ultra Fast",
        "repo_id": "Systran/faster-whisper-tiny",
        "tamil_quality": "Fastest on CPU (~8x real-time)",
        "recommended": False,
    },
    {
        "id": "base",
        "label": "Base (~145 MB) · Fast",
        "repo_id": "Systran/faster-whisper-base",
        "tamil_quality": "Fast on CPU · good for long Tamil audio",
        "recommended": False,
    },
    {
        "id": "small",
        "label": "Small (~465 MB) · Balanced",
        "repo_id": "Systran/faster-whisper-small",
        "tamil_quality": "Best CPU balance for Tamil accuracy & speed",
        "recommended": True,
    },
    {
        "id": "medium",
        "label": "Medium (~1.5 GB) · Very Slow on CPU",
        "repo_id": "Systran/faster-whisper-medium",
        "tamil_quality": "High accuracy, very slow on 2-core CPU",
        "recommended": False,
    },
    {
        "id": "large-v3-turbo",
        "label": "Large v3 Turbo (~1.6 GB) · Slowest on CPU",
        "repo_id": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        "tamil_quality": "Highest accuracy, very slow on CPU",
        "recommended": False,
    },
]

MODEL_IDS = {m["id"] for m in MODEL_CATALOG}
MMS_TAMIL_ID = "mms_tamil"
MMS_TAMIL_REPO = "facebook/mms-1b-all"
MMS_TARGET_LANG = "tam"
NLLB_ID = "nllb_1_3b"
NLLB_REPO = "facebook/nllb-200-distilled-1.3B"
NLLB_SRC_LANG = "tam_Taml"
NLLB_TGT_LANG = "eng_Latn"
_model_cache: dict[str, WhisperModel] = {}
_mms_cache: dict[str, tuple[Any, Any]] = {}
_model_lock = threading.Lock()
_inference_lock = threading.Lock()

_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()
MAX_JOB_HISTORY = 50


def _hf_cache_dir() -> Path:
    hub_cache = os.environ.get("HF_HUB_CACHE")
    if hub_cache:
        return Path(hub_cache)
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def is_model_cached(repo_id: str) -> bool:
    """Check whether a HuggingFace model snapshot already exists locally."""
    folder_name = f"models--{repo_id.replace('/', '--')}"
    snapshots_dir = _hf_cache_dir() / folder_name / "snapshots"
    if not snapshots_dir.exists():
        return False
    return any(snapshots_dir.iterdir())


def get_or_load_model(model_id: str, offline_only: bool = False) -> WhisperModel:
    """Return a cached WhisperModel instance, evicting older models to save RAM."""
    if model_id not in MODEL_IDS:
        raise ValueError(f"Unsupported model: {model_id}")

    with _model_lock:
        if model_id in _model_cache:
            return _model_cache[model_id]

        repo_id = next(m["repo_id"] for m in MODEL_CATALOG if m["id"] == model_id)
        cached = is_model_cached(repo_id)
        if offline_only and not cached:
            raise RuntimeError(
                f"Model '{model_id}' is not cached locally yet. "
                "Download it once while online or disable Strict Offline Mode."
            )

        if _model_cache or _mms_cache:
            _model_cache.clear()
            _mms_cache.clear()
            gc.collect()

        logger.info("Loading Whisper model '%s' (cached=%s)...", model_id, cached)
        model = WhisperModel(
            model_id,
            device="cpu",
            compute_type="int8",
            cpu_threads=os.cpu_count() or 2,
            local_files_only=offline_only,
        )
        _model_cache[model_id] = model
        return model


def get_or_load_mms_tamil(offline_only: bool = False) -> tuple[Any, Any]:
    """Return a cached (processor, model) pair for Meta MMS Tamil (tam), evicting other models."""
    with _model_lock:
        if MMS_TAMIL_ID in _mms_cache:
            return _mms_cache[MMS_TAMIL_ID]

        cached = is_model_cached(MMS_TAMIL_REPO)
        if offline_only and not cached:
            raise RuntimeError(
                f"MMS Tamil model '{MMS_TAMIL_REPO}' is not cached locally yet. "
                "Download it once while online or disable Strict Offline Mode."
            )

        if _model_cache or _mms_cache:
            _model_cache.clear()
            _mms_cache.clear()
            gc.collect()

        from transformers import AutoProcessor, Wav2Vec2ForCTC

        logger.info("Loading Meta MMS Tamil model '%s' (cached=%s)...", MMS_TAMIL_REPO, cached)
        processor = AutoProcessor.from_pretrained(
            MMS_TAMIL_REPO,
            target_lang=MMS_TARGET_LANG,
            local_files_only=offline_only,
        )
        model = Wav2Vec2ForCTC.from_pretrained(
            MMS_TAMIL_REPO,
            target_lang=MMS_TARGET_LANG,
            ignore_mismatched_sizes=True,
            local_files_only=offline_only,
        )
        model.eval()
        _mms_cache[MMS_TAMIL_ID] = (processor, model)
        return processor, model


def _set_job(job_id: str, **updates: Any) -> None:
    with _jobs_lock:
        if job_id in _jobs:
            _jobs[job_id].update(updates)
            _jobs[job_id]["updated_at"] = time.time()


def _is_cancelled(job_id: str) -> bool:
    with _jobs_lock:
        job = _jobs.get(job_id)
        return bool(job and job.get("cancelled"))


def _create_job(kind: str, **initial: Any) -> str:
    job_id = uuid.uuid4().hex[:12]
    now = time.time()
    with _jobs_lock:
        if len(_jobs) >= MAX_JOB_HISTORY:
            oldest_key = min(_jobs.keys(), key=lambda k: _jobs[k]["created_at"])
            _jobs.pop(oldest_key, None)
        _jobs[job_id] = {
            "job_id": job_id,
            "kind": kind,
            "status": "queued",
            "stage": "queued",
            "message": "Queued...",
            "progress": 0,
            "cancelled": False,
            "created_at": now,
            "updated_at": now,
            "error": None,
            "result": None,
            **initial,
        }
    return job_id


GEMINI_MODELS = [
    {
        "id": "gemini-3.8-flash",
        "label": "Gemini 3.8 Flash (Fast & Accurate Tamil)",
    },
    {
        "id": "gemini-3.5-transcribe",
        "label": "Gemini 3.5 Transcribe (Dedicated STT)",
    },
]


class GeminiSegment(BaseModel):
    start: float
    end: float
    text: str


class GeminiTranscriptSchema(BaseModel):
    text: str
    segments: list[GeminiSegment]


def _probe_audio_duration(file_path: str) -> float:
    """Return audio duration in seconds via ffprobe, or 0.0 if unavailable."""
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                file_path,
            ],
            stderr=subprocess.DEVNULL,
        )
        return round(float(out.decode().strip()), 2)
    except Exception:
        return 0.0


def _run_gemini_job(
    job_id: str,
    tmp_path: str,
    filename: str,
    gemini_model: str,
    language: str,
    task: str,
    api_key: str,
) -> None:
    uploaded_file = None
    client = None
    try:
        resolved_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
        if not resolved_key:
            raise RuntimeError(
                "Gemini API key is required for Cloud SDK mode. Paste your key in the UI or set GEMINI_API_KEY."
            )

        _set_job(
            job_id,
            status="running",
            stage="uploading",
            message="Uploading audio to Gemini Files API...",
            progress=20,
        )

        client = genai.Client(api_key=resolved_key)
        mime_type = mimetypes.guess_type(filename)[0] or "audio/webm"
        duration = _probe_audio_duration(tmp_path)

        uploaded_file = client.files.upload(
            file=tmp_path,
            config=types.UploadFileConfig(mime_type=mime_type),
        )

        # Wait briefly if file is still processing on Gemini side
        while getattr(uploaded_file, "state", None) and str(uploaded_file.state).endswith("PROCESSING"):
            time.sleep(1)
            uploaded_file = client.files.get(name=uploaded_file.name)

        _set_job(
            job_id,
            stage="transcribing",
            message=f"Transcribing with {gemini_model}...",
            progress=55,
            duration=duration,
        )

        lang_label = (
            "Tamil (தமிழ் script)"
            if language == "ta"
            else ("English" if language == "en" else "the spoken language")
        )
        if task == "translate":
            instruction = (
                f"Listen to this audio and translate the speech accurately into English. "
                f"Return JSON with 'text' (full English translation) and 'segments' "
                f"(chronological list of objects with start seconds, end seconds, and text)."
            )
        else:
            instruction = (
                f"Transcribe this audio verbatim in {lang_label}. "
                f"Preserve proper Unicode script and punctuation. "
                f"Return JSON with 'text' (full transcript) and 'segments' "
                f"(chronological list of objects with start seconds, end seconds, and text)."
            )

        start_time = time.perf_counter()
        resp = client.models.generate_content(
            model=gemini_model,
            contents=[instruction, uploaded_file],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=GeminiTranscriptSchema,
                temperature=0.1,
            ),
        )
        elapsed = round(time.perf_counter() - start_time, 2)

        parsed = json.loads(resp.text or "{}")
        raw_segments = parsed.get("segments") or []
        segments = [
            {
                "id": idx,
                "start": round(float(s.get("start", 0.0)), 2),
                "end": round(float(s.get("end", 0.0)), 2),
                "text": str(s.get("text", "")).strip(),
            }
            for idx, s in enumerate(raw_segments)
            if str(s.get("text", "")).strip()
        ]
        full_text = str(parsed.get("text") or "").strip()
        if not full_text and segments:
            full_text = " ".join(s["text"] for s in segments)

        final_result = {
            "text": full_text,
            "language": "en" if task == "translate" else (language if language != "auto" else "ta"),
            "language_probability": 1.0,
            "duration": duration,
            "processing_time": elapsed,
            "model": gemini_model,
            "task": task,
            "segments": segments,
        }
        _set_job(
            job_id,
            status="completed",
            stage="completed",
            message=f"Completed in {elapsed}s via {gemini_model}",
            progress=100,
            result=final_result,
            partial_result=final_result,
        )
    except Exception as exc:
        logger.exception("Gemini SDK job %s failed", job_id)
        _set_job(
            job_id,
            status="failed",
            stage="failed",
            message=str(exc),
            error=str(exc),
        )
    finally:
        if client and uploaded_file and getattr(uploaded_file, "name", None):
            try:
                client.files.delete(name=uploaded_file.name)
            except Exception:
                pass
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _run_download_job(job_id: str, model_id: str) -> None:
    try:
        _set_job(
            job_id,
            status="running",
            stage="downloading",
            message=f"Downloading and loading '{model_id}' model locally...",
            progress=20,
        )
        if model_id == MMS_TAMIL_ID:
            get_or_load_mms_tamil(offline_only=False)
        elif model_id == NLLB_ID:
            from huggingface_hub import snapshot_download

            snapshot_download(repo_id=NLLB_REPO)
        else:
            get_or_load_model(model_id, offline_only=False)
        _set_job(
            job_id,
            status="completed",
            stage="completed",
            message=f"Model '{model_id}' is ready for offline use.",
            progress=100,
            result={"status": "ready", "model": model_id, "cached": True},
        )
    except Exception as exc:
        logger.exception("Model download job %s failed", job_id)
        _set_job(
            job_id,
            status="failed",
            stage="failed",
            message=str(exc),
            error=str(exc),
        )


def decode_audio_to_pcm(tmp_path: str) -> np.ndarray:
    """Decode any ffmpeg-supported audio file to 16 kHz mono float32 PCM."""
    ffmpeg_cmd = [
        "ffmpeg",
        "-nostdin",
        "-threads",
        "0",
        "-i",
        tmp_path,
        "-f",
        "s16le",
        "-ac",
        "1",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(SAMPLE_RATE),
        "-",
    ]
    ffmpeg_proc = subprocess.run(
        ffmpeg_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if ffmpeg_proc.returncode != 0 or not ffmpeg_proc.stdout:
        err_msg = ffmpeg_proc.stderr.decode(errors="ignore").strip()
        raise RuntimeError(
            f"Could not decode audio file with ffmpeg: {err_msg or 'invalid media'}"
        )
    return np.frombuffer(ffmpeg_proc.stdout, np.int16).flatten().astype(np.float32) / 32768.0


def _run_transcribe_job(
    job_id: str,
    tmp_path: str,
    model_id: str,
    language: str,
    task: str,
    vad_filter: bool,
    offline_only: bool,
) -> None:
    try:
        _set_job(
            job_id,
            status="running",
            stage="decoding",
            message="Decoding audio to 16kHz mono PCM...",
            progress=5,
        )
        audio_array = decode_audio_to_pcm(tmp_path)
        audio_duration = round(len(audio_array) / float(SAMPLE_RATE), 2)

        if _is_cancelled(job_id):
            _set_job(job_id, status="cancelled", stage="cancelled", message="Cancelled by user.")
            return

        repo_id = next(m["repo_id"] for m in MODEL_CATALOG if m["id"] == model_id)
        cached = is_model_cached(repo_id)
        _set_job(
            job_id,
            stage="loading_model",
            message=(
                f"Loading cached '{model_id}' model..."
                if cached
                else f"Downloading '{model_id}' model (1-time setup)..."
            ),
            progress=10,
            duration=audio_duration,
        )

        whisper_model = get_or_load_model(model_id, offline_only=offline_only)
        lang_arg = None if language in ("", "auto") else language

        chunk_samples = CHUNK_SECONDS * SAMPLE_RATE
        total_samples = len(audio_array)
        num_chunks = max(1, (total_samples + chunk_samples - 1) // chunk_samples)

        with _inference_lock:
            start_time = time.perf_counter()
            segments: list[dict[str, Any]] = []
            full_text_parts: list[str] = []
            detected_lang = lang_arg or "ta"
            lang_prob = 1.0

            for chunk_idx in range(num_chunks):
                if _is_cancelled(job_id):
                    _set_job(
                        job_id,
                        status="cancelled",
                        stage="cancelled",
                        message="Cancelled by user.",
                    )
                    return

                start_sample = chunk_idx * chunk_samples
                end_sample = min(total_samples, start_sample + chunk_samples)
                chunk_audio = audio_array[start_sample:end_sample]
                chunk_offset = start_sample / float(SAMPLE_RATE)

                _set_job(
                    job_id,
                    stage="transcribing",
                    message=f"Transcribing chunk {chunk_idx + 1}/{num_chunks} ({round(chunk_offset)}s–{round(end_sample / SAMPLE_RATE)}s)...",
                    progress=min(95, max(12, int(12 + (chunk_idx / num_chunks) * 85))),
                )

                segments_iter, info = whisper_model.transcribe(
                    chunk_audio,
                    language=lang_arg,
                    task=task,
                    vad_filter=vad_filter,
                    beam_size=1,
                    condition_on_previous_text=False,
                )

                if chunk_idx == 0:
                    detected_lang = info.language
                    lang_prob = float(info.language_probability)

                for seg in segments_iter:
                    clean_text = seg.text.strip()
                    if clean_text:
                        full_text_parts.append(clean_text)
                    segments.append(
                        {
                            "id": len(segments),
                            "start": round(chunk_offset + seg.start, 2),
                            "end": round(chunk_offset + seg.end, 2),
                            "text": clean_text,
                        }
                    )

                partial = {
                    "text": " ".join(full_text_parts).strip(),
                    "language": detected_lang,
                    "language_probability": round(lang_prob, 3),
                    "duration": audio_duration,
                    "processing_time": round(time.perf_counter() - start_time, 2),
                    "model": model_id,
                    "task": task,
                    "segments": list(segments),
                }
                pct = min(98, int(12 + ((chunk_idx + 1) / num_chunks) * 86))
                _set_job(
                    job_id,
                    progress=pct,
                    message=f"Chunk {chunk_idx + 1}/{num_chunks} done ({len(segments)} segments)",
                    partial_result=partial,
                )

            elapsed = round(time.perf_counter() - start_time, 2)
            final_result = {
                "text": " ".join(full_text_parts).strip(),
                "language": detected_lang,
                "language_probability": round(lang_prob, 3),
                "duration": audio_duration,
                "processing_time": elapsed,
                "model": model_id,
                "task": task,
                "segments": segments,
            }
            _set_job(
                job_id,
                status="completed",
                stage="completed",
                message=f"Completed in {elapsed}s",
                progress=100,
                result=final_result,
                partial_result=final_result,
            )
    except Exception as exc:
        logger.exception("Transcription job %s failed", job_id)
        _set_job(
            job_id,
            status="failed",
            stage="failed",
            message=str(exc),
            error=str(exc),
        )
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _clear_model_caches() -> None:
    """Evict cached Whisper and MMS models from RAM."""
    with _model_lock:
        _model_cache.clear()
        _mms_cache.clear()
        gc.collect()


def _translate_segments_with_nllb(
    job_id: str,
    segments: list[dict[str, Any]],
    offline_only: bool,
    audio_duration: float,
    start_time: float,
) -> list[dict[str, Any]]:
    """Load NLLB-200 1.3B on-demand, translate Tamil segments to English, and free RAM immediately."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    cached = is_model_cached(NLLB_REPO)
    if offline_only and not cached:
        raise RuntimeError(
            f"NLLB-200 1.3B model '{NLLB_REPO}' is not cached locally yet. "
            "Download it once while online or disable Strict Offline Mode."
        )

    _clear_model_caches()
    _set_job(
        job_id,
        stage="loading_translator",
        message=(
            "Loading cached NLLB-200 1.3B translator..."
            if cached
            else "Downloading NLLB-200 1.3B translator (5.13 GB, 1-time setup)..."
        ),
        progress=62,
    )

    tokenizer = None
    nllb_model = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            NLLB_REPO,
            src_lang=NLLB_SRC_LANG,
            local_files_only=offline_only,
        )
        nllb_model = AutoModelForSeq2SeqLM.from_pretrained(
            NLLB_REPO,
            low_cpu_mem_usage=True,
            local_files_only=offline_only,
        )
        nllb_model.eval()
        forced_bos_token_id = tokenizer.convert_tokens_to_ids(NLLB_TGT_LANG)

        translated_segments: list[dict[str, Any]] = []
        total = max(1, len(segments))
        for idx, seg in enumerate(segments):
            if _is_cancelled(job_id):
                raise RuntimeError("Cancelled by user.")

            src_text = seg["text"].strip()
            if src_text:
                inputs = tokenizer(src_text, return_tensors="pt", truncation=True, max_length=512)
                with torch.no_grad():
                    out_tokens = nllb_model.generate(
                        **inputs,
                        forced_bos_token_id=forced_bos_token_id,
                        max_new_tokens=256,
                    )
                eng_text = tokenizer.batch_decode(out_tokens, skip_special_tokens=True)[0].strip()
            else:
                eng_text = ""

            translated_segments.append(
                {
                    "id": seg["id"],
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": eng_text or src_text,
                }
            )
            pct = min(98, int(65 + ((idx + 1) / total) * 33))
            _set_job(
                job_id,
                stage="translating",
                progress=pct,
                message=f"Translating segment {idx + 1}/{total} with NLLB-200 1.3B...",
                partial_result={
                    "text": " ".join(s["text"] for s in translated_segments if s["text"]).strip(),
                    "language": "en",
                    "language_probability": 1.0,
                    "duration": audio_duration,
                    "processing_time": round(time.perf_counter() - start_time, 2),
                    "model": f"{MMS_TAMIL_REPO} + {NLLB_REPO}",
                    "task": "translate",
                    "segments": list(translated_segments),
                },
            )
        return translated_segments
    finally:
        del nllb_model
        del tokenizer
        gc.collect()


def _run_mms_job(
    job_id: str,
    tmp_path: str,
    task: str = "transcribe",
    offline_only: bool = False,
) -> None:
    """Run local offline Tamil transcription via Meta MMS, optionally translating via NLLB-200 1.3B."""
    try:
        import torch

        _set_job(
            job_id,
            status="running",
            stage="decoding",
            message="Decoding audio to 16 kHz mono PCM...",
            progress=4,
        )
        audio_array = decode_audio_to_pcm(tmp_path)
        if audio_array.size == 0:
            raise ValueError("Uploaded audio contains no decodable samples.")

        audio_duration = round(len(audio_array) / float(SAMPLE_RATE), 2)
        if _is_cancelled(job_id):
            _set_job(job_id, status="cancelled", stage="cancelled", message="Cancelled by user.")
            return

        cached = is_model_cached(MMS_TAMIL_REPO)
        _set_job(
            job_id,
            stage="loading_model",
            message=(
                "Loading cached Meta MMS Tamil model..."
                if cached
                else "Downloading Meta MMS Tamil model (1-time setup)..."
            ),
            progress=10,
            duration=audio_duration,
        )

        processor, mms_model = get_or_load_mms_tamil(offline_only=offline_only)

        chunk_samples = CHUNK_SECONDS * SAMPLE_RATE
        total_samples = len(audio_array)
        num_chunks = max(1, (total_samples + chunk_samples - 1) // chunk_samples)

        with _inference_lock:
            start_time = time.perf_counter()
            segments: list[dict[str, Any]] = []
            full_text_parts: list[str] = []

            for chunk_idx in range(num_chunks):
                if _is_cancelled(job_id):
                    _set_job(
                        job_id,
                        status="cancelled",
                        stage="cancelled",
                        message="Cancelled by user.",
                    )
                    return

                start_sample = chunk_idx * chunk_samples
                end_sample = min(total_samples, start_sample + chunk_samples)
                chunk_audio = audio_array[start_sample:end_sample]
                chunk_offset = round(start_sample / float(SAMPLE_RATE), 2)
                chunk_end = round(end_sample / float(SAMPLE_RATE), 2)

                _set_job(
                    job_id,
                    stage="transcribing",
                    message=f"MMS Tamil chunk {chunk_idx + 1}/{num_chunks} ({round(chunk_offset)}s–{round(chunk_end)}s)...",
                    progress=min(95, max(12, int(12 + (chunk_idx / num_chunks) * 85))),
                )

                inputs = processor(chunk_audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
                with torch.no_grad():
                    logits = mms_model(**inputs).logits
                pred_ids = torch.argmax(logits, dim=-1)[0]
                clean_text = processor.decode(pred_ids).strip()

                if clean_text:
                    full_text_parts.append(clean_text)
                    segments.append(
                        {
                            "id": len(segments),
                            "start": chunk_offset,
                            "end": chunk_end,
                            "text": clean_text,
                        }
                    )

                partial = {
                    "text": " ".join(full_text_parts).strip(),
                    "language": "ta",
                    "language_probability": 1.0,
                    "duration": audio_duration,
                    "processing_time": round(time.perf_counter() - start_time, 2),
                    "model": MMS_TAMIL_REPO,
                    "task": "transcribe",
                    "segments": list(segments),
                }
                pct = min(98, int(12 + ((chunk_idx + 1) / num_chunks) * 86))
                _set_job(
                    job_id,
                    progress=pct,
                    message=f"MMS chunk {chunk_idx + 1}/{num_chunks} done ({len(segments)} segments)",
                    partial_result=partial,
                )

            elapsed = round(time.perf_counter() - start_time, 2)
            out_segments = segments
            out_text = " ".join(full_text_parts).strip()
            out_lang = "ta"
            out_model = MMS_TAMIL_REPO

            if task == "translate" and out_segments:
                out_segments = _translate_segments_with_nllb(
                    job_id=job_id,
                    segments=segments,
                    offline_only=offline_only,
                    audio_duration=audio_duration,
                    start_time=start_time,
                )
                out_text = " ".join(s["text"] for s in out_segments if s["text"]).strip()
                out_lang = "en"
                out_model = f"{MMS_TAMIL_REPO} + {NLLB_REPO}"
                elapsed = round(time.perf_counter() - start_time, 2)

            final_result = {
                "text": out_text,
                "language": out_lang,
                "language_probability": 1.0,
                "duration": audio_duration,
                "processing_time": elapsed,
                "model": out_model,
                "task": task,
                "segments": out_segments,
            }
            _set_job(
                job_id,
                status="completed",
                stage="completed",
                message=f"Completed in {elapsed}s",
                progress=100,
                result=final_result,
                partial_result=final_result,
            )
    except Exception as exc:
        logger.exception("MMS Tamil transcription job %s failed", job_id)
        _set_job(
            job_id,
            status="failed",
            stage="failed",
            message=str(exc),
            error=str(exc),
        )
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.get("/api/health")
def health(response: Response) -> dict[str, Any]:
    """Report local backend status, cached offline models, and Gemini SDK availability."""
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    cached = [m["id"] for m in MODEL_CATALOG if is_model_cached(m["repo_id"])]
    return {
        "status": "ok",
        "mode": "local",
        "device": "cpu",
        "compute_type": "int8",
        "cached_models": cached,
        "loaded_models": list(_model_cache.keys()) + list(_mms_cache.keys()),
        "mms_tamil_cached": is_model_cached(MMS_TAMIL_REPO),
        "mms_tamil_loaded": bool(_mms_cache),
        "nllb_1_3b_cached": is_model_cached(NLLB_REPO),
        "gemini_server_key": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
    }


@app.get("/api/models")
def list_models(response: Response) -> dict[str, Any]:
    """List supported Whisper, Meta MMS Tamil, and Gemini SDK models."""
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    models = []
    for item in MODEL_CATALOG:
        models.append(
            {
                **item,
                "cached": is_model_cached(item["repo_id"]),
                "loaded": item["id"] in _model_cache,
            }
        )
    return {
        "models": models,
        "gemini_models": GEMINI_MODELS,
        "mms_tamil": {
            "id": MMS_TAMIL_ID,
            "label": "Meta MMS 1B · Tamil (tam)",
            "repo_id": MMS_TAMIL_REPO,
            "cached": is_model_cached(MMS_TAMIL_REPO),
            "loaded": bool(_mms_cache),
        },
        "nllb_1_3b": {
            "id": NLLB_ID,
            "label": "Meta NLLB-200 1.3B · Tamil→English (5.13 GB)",
            "repo_id": NLLB_REPO,
            "cached": is_model_cached(NLLB_REPO),
            "loaded": False,
        },
    }


@app.post("/api/models/download")
def download_model(model: str = Form("small")) -> dict[str, Any]:
    """Start a background job to pre-download a Whisper, MMS Tamil, or NLLB-200 1.3B model."""
    if model not in MODEL_IDS and model not in {MMS_TAMIL_ID, NLLB_ID}:
        raise HTTPException(status_code=400, detail=f"Unsupported model: {model}")
    job_id = _create_job("download", model=model)
    thread = threading.Thread(target=_run_download_job, args=(job_id, model), daemon=True)
    thread.start()
    return {"job_id": job_id, "status": "queued", "model": model}


@app.post("/api/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    engine: str = Form("local_whisper"),
    model: str = Form("small"),
    gemini_model: str = Form("gemini-3.8-flash"),
    api_key: str = Form(""),
    language: str = Form("ta"),
    task: str = Form("transcribe"),
    vad_filter: bool = Form(True),
    offline_only: bool = Form(False),
) -> dict[str, Any]:
    """Queue a transcription job using local faster-whisper, local Meta MMS Tamil, or Gemini SDK."""
    if engine not in {"local_whisper", "mms_tamil", "gemini_sdk"}:
        raise HTTPException(
            status_code=400,
            detail="engine must be 'local_whisper', 'mms_tamil', or 'gemini_sdk'",
        )
    if task not in {"transcribe", "translate"}:
        raise HTTPException(status_code=400, detail="task must be 'transcribe' or 'translate'")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    suffix = Path(file.filename or "audio.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    if engine == "gemini_sdk":
        allowed_gemini = {m["id"] for m in GEMINI_MODELS}
        if gemini_model not in allowed_gemini:
            os.remove(tmp_path)
            raise HTTPException(status_code=400, detail=f"Unsupported Gemini model: {gemini_model}")
        job_id = _create_job("transcribe", engine="gemini_sdk", model=gemini_model, language=language, task=task)
        thread = threading.Thread(
            target=_run_gemini_job,
            args=(job_id, tmp_path, file.filename or "audio.webm", gemini_model, language, task, api_key),
            daemon=True,
        )
        thread.start()
        return {"job_id": job_id, "status": "queued", "engine": "gemini_sdk"}

    if engine == "mms_tamil":
        job_id = _create_job("transcribe", engine="mms_tamil", model=MMS_TAMIL_REPO, language="ta", task=task)
        thread = threading.Thread(
            target=_run_mms_job,
            args=(job_id, tmp_path, task, offline_only),
            daemon=True,
        )
        thread.start()
        return {"job_id": job_id, "status": "queued", "engine": "mms_tamil"}

    if model not in MODEL_IDS:
        os.remove(tmp_path)
        raise HTTPException(status_code=400, detail=f"Unsupported model: {model}")

    job_id = _create_job("transcribe", engine="local_whisper", model=model, language=language, task=task)
    thread = threading.Thread(
        target=_run_transcribe_job,
        args=(job_id, tmp_path, model, language, task, vad_filter, offline_only),
        daemon=True,
    )
    thread.start()
    return {"job_id": job_id, "status": "queued", "engine": "local_whisper"}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, Any]:
    """Request cancellation of an active transcription job."""
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        job["cancelled"] = True
    return {"job_id": job_id, "cancelled": True}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str, response: Response) -> dict[str, Any]:
    """Return current progress, live partial segments, or final result for a job."""
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return dict(job)
