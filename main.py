import logging

from bot.config import Settings
from bot.debrief import DebriefStore
from bot.rag_engine import AiGolfBrainRAG
from bot.voice_handler import WhisperTranscriber
from bot.x_listener import XListener


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )

    settings = Settings.from_env()

    rag = AiGolfBrainRAG(
        knowledge_base_dir=settings.knowledge_base_dir,
        chroma_dir=settings.vectorstore_dir,
        embedding_model=settings.embedding_model,
        grok_base_url=settings.xai_base_url,
        grok_model=settings.xai_model,
        grok_api_key=settings.xai_api_key,
    )
    rag.build_or_load_index()

    debrief_store = DebriefStore(db_path=settings.sqlite_path)
    transcriber = WhisperTranscriber(model_name=settings.whisper_model)

    listener = XListener(
        settings=settings,
        rag=rag,
        debrief_store=debrief_store,
        transcriber=transcriber,
    )
    listener.run_forever()


if __name__ == "__main__":
    main()

