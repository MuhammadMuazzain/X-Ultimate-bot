# Ai Golf Brain (X-native RAG bot)

**Ai Golf Brain – Powered by Knowledge – Love Your Game**

This bot lives inside X (Twitter) DMs and replies, and answers **only** from the JSON knowledge base you provide.

## Setup

### 1) Create a virtualenv + install deps

```bash
cd ai-golf-brain
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Configure environment variables

- Copy `ai-golf-brain/.env.example` to `ai-golf-brain/.env`
- Fill in:
  - `XAI_API_KEY`
  - X API credentials: `X_API_KEY`, `X_API_SECRET`, `X_ACCESS_TOKEN`, `X_ACCESS_SECRET`, `X_BEARER_TOKEN`

### 3) Add knowledge base JSON files

Put one or more files in `ai-golf-brain/knowledge_base/*.json` with this schema:

```json
{
  "title": "string",
  "category": "string",
  "content": "string",
  "tags": ["string"]
}
```

On startup the bot chunks + embeds all documents and stores vectors in `ai-golf-brain/vectorstore/`.

## Running locally

```bash
cd ai-golf-brain
python main.py
```

## Behavior

- **RAG-only answers**: responses are generated only from retrieved knowledge base context.
- **Out-of-scope**: the bot replies with:
  - `That's outside my knowledge base. Try asking about your golf game! 🏌️ – Ai Golf Brain`
- **Debrief flow (DM only)**:
  - Send `debrief` or `post round`
  - After you answer (yes/no), the bot logs the round to SQLite (`ai-golf-brain/database/ai_golf_brain.sqlite3`)
  - After **5+ rounds**, it also sends your last-10-round Quiet Eye routine rate
- **Membership card (DM only)**:
  - Send `my card` or `membership card`
  - Bot generates a PNG and sends it back via X media upload
- **Voice (DM only)**:
  - If a DM includes an audio/video attachment URL, the bot downloads it, transcribes via local Whisper `small`, then answers via RAG.

## Notes on X API access

DM endpoints and attachments can require elevated access and may differ by account/app permissions. The listener is implemented with:
- Mentions/replies: X API v2 via Tweepy `Client`
- DMs + media upload: Tweepy v1.1 `API` endpoints (best-effort)

## Environment variables

- **xAI**
  - `XAI_API_KEY` (required)
  - `XAI_BASE_URL` (default `https://api.x.ai/v1`)
  - `XAI_MODEL` (default `grok-3-mini`)
- **X**
  - `X_API_KEY`, `X_API_SECRET`
  - `X_ACCESS_TOKEN`, `X_ACCESS_SECRET`
  - `X_BEARER_TOKEN`
- **Paths**
  - `KNOWLEDGE_BASE_DIR` (default `knowledge_base`)
  - `VECTORSTORE_DIR` (default `vectorstore`)
  - `SQLITE_PATH` (default `database/ai_golf_brain.sqlite3`)
- **Models**
  - `EMBEDDING_MODEL`
  - `WHISPER_MODEL` (default `small`)
- **Polling**
  - `POLL_SECONDS` (default `6.0`)

