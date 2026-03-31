from __future__ import annotations

import logging
import os
import tempfile
import time
from dataclasses import dataclass
from typing import Any

import requests
import tweepy

from .card_generator import CardGenerator
from .config import Settings
from .debrief import DebriefFlow, DebriefStore
from .prompts import OUT_OF_SCOPE_MESSAGE
from .rag_engine import AiGolfBrainRAG
from .voice_handler import WhisperTranscriber

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IncomingMessage:
    user_id: str
    display_name: str
    text: str
    is_dm: bool
    reply_to_tweet_id: str | None = None
    audio_url: str | None = None


class XListener:
    """
    Polling-based listener for:
    - @mentions (X API v2 via Tweepy Client)
    - DMs (X API: varies by access level; implemented best-effort via v1.1 endpoints)
    """

    def __init__(
        self,
        settings: Settings,
        rag: AiGolfBrainRAG,
        debrief_store: DebriefStore,
        transcriber: WhisperTranscriber,
    ):
        self.settings = settings
        self.rag = rag
        self.debrief_store = debrief_store
        self.transcriber = transcriber

        self._debrief = DebriefFlow()
        self._card = CardGenerator()

        # v2 client (mentions/replies)
        self.client_v2 = tweepy.Client(
            bearer_token=settings.x_bearer_token or None,
            consumer_key=settings.x_api_key or None,
            consumer_secret=settings.x_api_secret or None,
            access_token=settings.x_access_token or None,
            access_token_secret=settings.x_access_secret or None,
            wait_on_rate_limit=True,
        )

        # v1.1 API (DMs + media uploads)
        auth = tweepy.OAuth1UserHandler(
            settings.x_api_key,
            settings.x_api_secret,
            settings.x_access_token,
            settings.x_access_secret,
        )
        self.api_v1 = tweepy.API(auth, wait_on_rate_limit=True)

        self._me_id: str | None = None
        self._me_username: str | None = None

        self._last_mention_id_file = ".x_state_last_mention_id"
        self._last_dm_id_file = ".x_state_last_dm_id"

    def run_forever(self) -> None:
        logger.info("Starting X listener (polling).")
        self._bootstrap_me()

        while True:
            try:
                self._poll_mentions()
            except Exception as e:
                logger.exception("Mentions poll failed: %s", e)

            try:
                self._poll_dms()
            except Exception as e:
                logger.debug("DM poll unavailable or failed: %s", e)

            time.sleep(self.settings.poll_seconds)

    def _bootstrap_me(self) -> None:
        me = self.client_v2.get_me(user_fields=["username", "name"])
        if me and me.data:
            self._me_id = str(me.data.id)
            self._me_username = str(me.data.username)
            logger.info("Authenticated as @%s (id=%s)", self._me_username, self._me_id)
        else:
            raise RuntimeError("Could not fetch bot account identity via X API.")

    # -----------------
    # Mentions (v2)
    # -----------------
    def _poll_mentions(self) -> None:
        if not self._me_id:
            return

        since_id = self._read_state(self._last_mention_id_file)
        resp = self.client_v2.get_users_mentions(
            id=self._me_id,
            since_id=since_id or None,
            max_results=10,
            expansions=["author_id", "in_reply_to_user_id"],
            tweet_fields=["author_id", "conversation_id", "created_at"],
            user_fields=["name", "username"],
        )
        if not resp or not resp.data:
            return

        # Build author lookup
        users_by_id: dict[str, dict[str, str]] = {}
        if resp.includes and "users" in resp.includes:
            for u in resp.includes["users"]:
                users_by_id[str(u.id)] = {"name": str(u.name), "username": str(u.username)}

        # Process oldest -> newest
        for tw in reversed(resp.data):
            author_id = str(tw.author_id)
            author = users_by_id.get(author_id, {"name": "Member", "username": ""})
            msg = IncomingMessage(
                user_id=author_id,
                display_name=author.get("name") or "Member",
                text=str(tw.text or ""),
                is_dm=False,
                reply_to_tweet_id=str(tw.id),
            )
            self._handle_message(msg)
            self._write_state(self._last_mention_id_file, str(tw.id))

    # -----------------
    # DMs (best-effort v1.1)
    # -----------------
    def _poll_dms(self) -> None:
        """
        X DM APIs depend on access level. This implementation uses Tweepy v1.1
        `get_direct_messages()` which may be unavailable for some apps/accounts.
        """
        since_id = self._read_state(self._last_dm_id_file)
        dms = self.api_v1.get_direct_messages(count=20)
        if not dms:
            return

        # process oldest -> newest
        for ev in reversed(dms):
            try:
                ev_id = str(ev.id)
                if since_id and int(ev_id) <= int(since_id):
                    continue

                message = ev.message_create.get("message_data", {})
                sender_id = str(ev.message_create.get("sender_id"))
                text = str(message.get("text") or "")

                # display name lookup
                try:
                    u = self.api_v1.get_user(user_id=sender_id)
                    display_name = str(getattr(u, "name", "") or "Member")
                except Exception:
                    display_name = "Member"

                audio_url = self._extract_audio_url_from_dm_event(ev)

                msg = IncomingMessage(
                    user_id=sender_id,
                    display_name=display_name,
                    text=text,
                    is_dm=True,
                    audio_url=audio_url,
                )
                self._handle_message(msg)
                self._write_state(self._last_dm_id_file, ev_id)
            except Exception:
                continue

    def _extract_audio_url_from_dm_event(self, ev: Any) -> str | None:
        # Best-effort extraction; DM payload shapes can differ by API version.
        try:
            msg = ev.message_create.get("message_data", {})
            att = msg.get("attachment") or {}
            media = att.get("media") or {}
            url = media.get("media_url_https") or media.get("media_url")
            if not url:
                return None
            # Heuristic: treat audio/video as transcribable
            mtype = str(media.get("type") or "").lower()
            if mtype in {"audio", "video"}:
                return str(url)
        except Exception:
            return None
        return None

    # -----------------
    # Message handling
    # -----------------
    def _handle_message(self, msg: IncomingMessage) -> None:
        text = (msg.text or "").strip()

        # If we are mid-debrief, handle that first.
        maybe = self._debrief.handle_message(self.debrief_store, msg.user_id, text)
        if maybe:
            self._send(msg, maybe)
            return

        # Debrief trigger
        if msg.is_dm and self._debrief.is_trigger(text):
            prompt = self._debrief.start(self.debrief_store, msg.user_id)
            self._send(msg, prompt.text)
            return

        # Membership card trigger
        if msg.is_dm and self._is_card_trigger(text):
            self._send_card(msg)
            return

        # Voice -> transcribe -> treat as query
        if msg.is_dm and msg.audio_url:
            transcript = self._download_and_transcribe(msg.audio_url)
            if transcript:
                answer = self.rag.answer(transcript)
                self._send(msg, answer)
                return
            self._send(msg, OUT_OF_SCOPE_MESSAGE)
            return

        # Regular RAG answer
        answer = self.rag.answer(text)
        self._send(msg, answer)

    def _is_card_trigger(self, text: str) -> bool:
        t = (text or "").lower()
        return ("my card" in t) or ("membership card" in t)

    def _send(self, msg: IncomingMessage, text: str) -> None:
        if msg.is_dm:
            self._send_dm(msg.user_id, text)
        else:
            self._reply_tweet(msg.reply_to_tweet_id, text)

    def _send_dm(self, user_id: str, text: str) -> None:
        # v1.1 send_direct_message
        try:
            self.api_v1.send_direct_message(recipient_id=user_id, text=text)
        except Exception as e:
            logger.debug("DM send failed: %s", e)

    def _reply_tweet(self, tweet_id: str | None, text: str) -> None:
        if not tweet_id:
            return
        try:
            self.client_v2.create_tweet(text=text, in_reply_to_tweet_id=tweet_id)
        except Exception as e:
            logger.debug("Tweet reply failed: %s", e)

    def _send_card(self, msg: IncomingMessage) -> None:
        card = self._card.generate(member_name=msg.display_name)
        try:
            media = self.api_v1.media_upload(
                filename="ai_golf_brain_card.png",
                file=card.png_bytes,  # Tweepy supports bytes via file parameter
            )
            self.api_v1.send_direct_message(
                recipient_id=msg.user_id,
                text="Here’s your membership card.\n\n🏌️ – Ai Golf Brain",
                attachment_type="media",
                attachment_media_id=media.media_id,
            )
        except Exception as e:
            logger.debug("Card send failed: %s", e)
            self._send_dm(
                msg.user_id,
                "I couldn’t generate your card right now. Try again in a moment.\n\n🏌️ – Ai Golf Brain",
            )

    def _download_and_transcribe(self, url: str) -> str:
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "voice")
            try:
                headers = {}
                if self.settings.x_bearer_token:
                    headers["Authorization"] = f"Bearer {self.settings.x_bearer_token}"
                r = requests.get(url, headers=headers, timeout=60)
                r.raise_for_status()
                # Try to infer extension
                ext = ".mp4"
                ctype = (r.headers.get("content-type") or "").lower()
                if "wav" in ctype:
                    ext = ".wav"
                elif "mpeg" in ctype or "mp3" in ctype:
                    ext = ".mp3"
                elif "ogg" in ctype:
                    ext = ".ogg"

                audio_path = p + ext
                with open(audio_path, "wb") as f:
                    f.write(r.content)
                return self.transcriber.transcribe_file(audio_path)
            except Exception as e:
                logger.debug("Audio download/transcribe failed: %s", e)
                return ""

    # -----------------
    # State helpers
    # -----------------
    def _read_state(self, filename: str) -> str | None:
        try:
            if not os.path.exists(filename):
                return None
            raw = open(filename, "r", encoding="utf-8").read().strip()
            return raw or None
        except Exception:
            return None

    def _write_state(self, filename: str, value: str) -> None:
        try:
            with open(filename, "w", encoding="utf-8") as f:
                f.write(str(value))
        except Exception:
            pass

