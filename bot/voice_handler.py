from __future__ import annotations

import logging
from pathlib import Path

import whisper

logger = logging.getLogger(__name__)


class WhisperTranscriber:
    def __init__(self, model_name: str = "small"):
        self.model_name = model_name
        self._model = None

    def transcribe_file(self, audio_path: str) -> str:
        p = Path(audio_path)
        if not p.exists():
            return ""

        if self._model is None:
            logger.info("Loading Whisper model: %s", self.model_name)
            self._model = whisper.load_model(self.model_name)

        result = self._model.transcribe(str(p))
        return str(result.get("text") or "").strip()

