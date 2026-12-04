# தமிழ் குரல் எழுத்து — Offline Tamil Audio-to-Text Webapp

A privacy-first, **100% local/offline** AI speech-to-text web application designed for **Tamil (`ta`)** audio transcription.

## Why It Works Offline (No External API)

- **Local AI Inference**: Runs OpenAI Whisper via [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) (CTranslate2 `int8`) locally on your own machine (`http://127.0.0.1:8010`).
- **Zero External Audio Transmission**: Your audio files and microphone recordings never leave your computer.
- **One-Time Model Cache**: Once a Whisper model (e.g., `small`, ~465 MB) is downloaded to `~/.cache/huggingface`, you can disconnect from the internet and enable **Strict Offline Mode** in the UI.

## Features

- Live browser microphone recording (`MediaRecorder`) & drag-and-drop audio upload (`WAV`, `MP3`, `M4A`, `OGG`, `WEBM`, `FLAC`)
- Tamil-first defaults (`language="ta"`, Tamil Unicode UTF-8 output) with optional Auto-detect or English translation
- Whisper model selector (`tiny`, `base`, `small`, `medium`, `large-v3-turbo`) with offline cache status
- Clickable timestamped segments synced to the audio player
- Export transcripts to `.TXT`, `.SRT`, and `.VTT`

## Quick Start

```bash
chmod +x start.sh
./start.sh
```

Then open `http://localhost:5173` in your browser.
