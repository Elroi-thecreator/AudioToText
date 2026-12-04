# GitHub Copilot Instructions — AudioToText

Before suggesting or generating changes:
- Inspect `knowledge/index.yaml` and the linked knowledge units in `knowledge/`.
- Adhere to `ARCH-001` (100% local offline inference via `faster-whisper` on localhost; never send audio to external APIs).
- Synchronize `knowledge/` and `knowledge/index.yaml` after any architectural, product, or development changes and validate with `akbo validate .`.
