#!/usr/bin/env python3
"""
DuplexChat Server — AI that thinks while you type.

WebSocket middleware implementing a 4-state FSM (IDLE → BUFFERING → SPECULATING → COMMITTED)
that speculatively generates AI responses while the user is still typing.

Usage:
    python server.py --api http://localhost:8090/v1 --port 8765
"""

import asyncio
import json
import argparse
import time
import logging
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional

import aiohttp
from aiohttp import web, WSMsgType
import httpx

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("duplex")


class State(Enum):
    IDLE = "idle"
    BUFFERING = "buffering"
    SPECULATING = "speculating"
    COMMITTED = "committed"


SPECULATIVE_SYSTEM_SUFFIX = (
    "\n\nIMPORTANT: The user is currently typing their message in real-time. "
    "You are seeing their input as they type it. Answer the question or request "
    "directly and concisely. Do NOT mention that the message seems incomplete, "
    "cut off, or unfinished. Do NOT ask them to finish their message. "
    "Just answer based on what they've written so far."
)


@dataclass
class SessionConfig:
    debounce_ms: int = 400
    min_words: int = 3
    preview_enabled: bool = True
    model: str = ""
    system_prompt: str = "You are a helpful assistant."


@dataclass
class Session:
    state: State = State.IDLE
    config: SessionConfig = field(default_factory=SessionConfig)
    current_text: str = ""
    current_seq: int = 0
    speculated_text: str = ""
    speculated_tokens: list = field(default_factory=list)
    tokens_generated: int = 0
    tokens_wasted: int = 0
    total_tokens: int = 0
    total_wasted: int = 0
    speculation_start_time: float = 0
    conversation: list = field(default_factory=list)
    cancel_event: Optional[asyncio.Event] = None
    debounce_task: Optional[asyncio.Task] = None
    generation_task: Optional[asyncio.Task] = None


class DuplexChatServer:
    def __init__(self, api_base: str, port: int = 8765):
        self.api_base = api_base.rstrip("/")
        self.port = port
        self.sessions: dict[str, Session] = {}

    async def handle_websocket(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)

        session_id = str(id(ws))
        session = Session(cancel_event=asyncio.Event())
        self.sessions[session_id] = session

        log.info(f"Client connected: {session_id}")
        await self._send(ws, "connected", {"session_id": session_id})

        # Detect available models
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(f"{self.api_base}/models", timeout=5.0)
                if resp.status_code == 200:
                    models_data = resp.json()
                    models = [m["id"] for m in models_data.get("data", [])]
                    if models:
                        session.config.model = models[0]
                        await self._send(ws, "models", {"models": models, "selected": models[0]})
        except Exception as e:
            log.warning(f"Could not fetch models: {e}")

        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    data = json.loads(msg.data)
                    msg_type = data.get("type", "")

                    if msg_type == "typing":
                        await self._handle_typing(ws, session, data)
                    elif msg_type == "commit":
                        await self._handle_commit(ws, session, data)
                    elif msg_type == "clear":
                        await self._handle_clear(ws, session, data)
                    elif msg_type == "config":
                        await self._handle_config(session, data)
                    elif msg_type == "benchmark":
                        await self._handle_benchmark(ws, session, data)

                elif msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                    break
        finally:
            await self._cancel_all(session)
            del self.sessions[session_id]
            log.info(f"Client disconnected: {session_id}")

        return ws

    async def _handle_typing(self, ws, session: Session, data: dict):
        text = data.get("text", "").strip()
        seq = data.get("seq", 0)
        session.current_text = text
        session.current_seq = seq

        word_count = len(text.split()) if text else 0

        # Cancel existing debounce
        if session.debounce_task and not session.debounce_task.done():
            session.debounce_task.cancel()

        if word_count < session.config.min_words:
            # Not enough words — stay in BUFFERING
            if session.state == State.SPECULATING:
                await self._cancel_generation(ws, session, "insufficient_words")
            session.state = State.BUFFERING
            await self._send(ws, "state", {"state": "buffering", "words": word_count, "min": session.config.min_words})
            return

        # Enough words — start debounce timer
        session.state = State.BUFFERING
        session.debounce_task = asyncio.create_task(
            self._debounce_and_speculate(ws, session, text, seq)
        )

    async def _debounce_and_speculate(self, ws, session: Session, text: str, seq: int):
        """Wait for debounce period, then start speculation if input is stable."""
        try:
            await asyncio.sleep(session.config.debounce_ms / 1000.0)
        except asyncio.CancelledError:
            return

        # Check if input changed during debounce
        if session.current_seq != seq or session.current_text != text:
            return

        # Cancel existing speculation if any
        if session.state == State.SPECULATING and session.generation_task:
            await self._cancel_generation(ws, session, "input_changed")
            # Brief delay to let single-threaded servers (mlx_lm) finish cleanup
            await asyncio.sleep(0.1)

        # Start speculation — ensure cancel event is fresh
        session.cancel_event = asyncio.Event()
        session.state = State.SPECULATING
        session.speculated_text = text
        session.speculated_tokens = []
        session.tokens_generated = 0
        session.speculation_start_time = time.time()

        await self._send(ws, "state", {"state": "speculating", "seq": seq})

        session.generation_task = asyncio.create_task(
            self._generate(ws, session, text, seq, speculative=True)
        )

    async def _handle_commit(self, ws, session: Session, data: dict):
        text = data.get("text", "").strip()
        seq = data.get("seq", 0)

        # Cancel debounce
        if session.debounce_task and not session.debounce_task.done():
            session.debounce_task.cancel()

        if not text:
            await self._handle_clear(ws, session, data)
            return

        session.current_text = text
        session.current_seq = seq

        # Check if we can promote existing speculation
        if (session.state == State.SPECULATING
                and session.speculated_text
                and text.startswith(session.speculated_text)):
            # The committed text is a superset of what we speculated on
            # OR it's the exact same text — PROMOTE!
            log.info(f"PROMOTING speculation: '{session.speculated_text}' → '{text}'")
            session.state = State.COMMITTED

            # Promote all speculated tokens
            await self._send(ws, "promoted", {
                "seq": seq,
                "tokens_promoted": session.tokens_generated,
                "original_input": session.speculated_text,
                "committed_input": text,
            })

            # If the text is longer than what was speculated, we could restart
            # with the full text, but the existing generation is based on a
            # prefix of the committed text, so its response should still be valid.
            # Let it finish naturally.
            return

        elif (session.state == State.SPECULATING
              and session.speculated_text
              and session.speculated_text.startswith(text)):
            # Committed text is a PREFIX of speculated text (user deleted some)
            # Promote — the speculation was based on more context, still valid
            log.info(f"PROMOTING (subset): '{session.speculated_text}' → '{text}'")
            session.state = State.COMMITTED
            await self._send(ws, "promoted", {
                "seq": seq,
                "tokens_promoted": session.tokens_generated,
            })
            return

        else:
            # Text diverged — cancel and restart fresh
            if session.generation_task and not session.generation_task.done():
                await self._cancel_generation(ws, session, "commit_diverged")
                await asyncio.sleep(0.1)  # Let single-threaded server finish

            session.cancel_event = asyncio.Event()  # Fresh event
            session.state = State.COMMITTED
            session.speculated_text = text
            session.speculated_tokens = []
            session.tokens_generated = 0
            session.speculation_start_time = time.time()

            await self._send(ws, "state", {"state": "committed", "seq": seq})

            session.generation_task = asyncio.create_task(
                self._generate(ws, session, text, seq, speculative=False)
            )

    async def _handle_clear(self, ws, session: Session, data: dict):
        seq = data.get("seq", 0)
        await self._cancel_all(session)
        session.state = State.IDLE
        session.current_text = ""
        session.speculated_text = ""
        session.speculated_tokens = []
        await self._send(ws, "state", {"state": "idle", "seq": seq})
        await self._send(ws, "cleared", {"seq": seq})

    async def _handle_config(self, session: Session, data: dict):
        if "debounce_ms" in data:
            session.config.debounce_ms = max(100, min(2000, data["debounce_ms"]))
        if "min_words" in data:
            session.config.min_words = max(1, min(10, data["min_words"]))
        if "preview" in data:
            session.config.preview_enabled = bool(data["preview"])
        if "model" in data:
            session.config.model = data["model"]
        if "system_prompt" in data:
            session.config.system_prompt = data["system_prompt"]
        log.info(f"Config updated: debounce={session.config.debounce_ms}ms, min_words={session.config.min_words}")

    async def _generate(self, ws, session: Session, text: str, seq: int, speculative: bool):
        """Stream tokens from the inference API."""
        msg_type = "preview_token" if speculative else "token"

        # Build messages — use modified system prompt for speculation
        if speculative:
            sys_prompt = session.config.system_prompt + SPECULATIVE_SYSTEM_SUFFIX
        else:
            sys_prompt = session.config.system_prompt

        messages = [{"role": "system", "content": sys_prompt}]
        messages.extend(session.conversation)
        messages.append({"role": "user", "content": text})

        payload = {
            "messages": messages,
            "stream": True,
            "max_tokens": 512 if speculative else 2048,
            "temperature": 0.7,
        }
        if session.config.model:
            payload["model"] = session.config.model

        token_count = 0
        full_response = ""
        start_time = time.time()

        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:
                async with client.stream(
                    "POST",
                    f"{self.api_base}/chat/completions",
                    json=payload,
                    headers={"Content-Type": "application/json"},
                ) as response:
                    async for line in response.aiter_lines():
                        # Check for cancellation
                        if session.cancel_event and session.cancel_event.is_set():
                            log.info(f"Generation cancelled at token {token_count}")
                            break

                        if not line.startswith("data: "):
                            continue
                        data_str = line[6:]
                        if data_str.strip() == "[DONE]":
                            break

                        try:
                            chunk = json.loads(data_str)
                            delta = chunk.get("choices", [{}])[0].get("delta", {})
                            content = delta.get("content", "") or ""
                            reasoning = delta.get("reasoning", "") or delta.get("reasoning_content", "") or ""

                            # Only stream content tokens to frontend (skip reasoning)
                            if content:
                                token_count += 1
                                full_response += content
                                session.tokens_generated = token_count
                                session.speculated_tokens.append(content)

                                elapsed = time.time() - start_time
                                tok_s = token_count / elapsed if elapsed > 0 else 0

                                await self._send(ws, msg_type, {
                                    "token": content,
                                    "seq": seq,
                                    "n": token_count,
                                    "tok_s": round(tok_s, 1),
                                })
                            elif reasoning:
                                # Count reasoning tokens for speed stats but don't display
                                token_count += 1
                                session.tokens_generated = token_count
                        except (json.JSONDecodeError, IndexError, KeyError):
                            continue

        except httpx.ReadError:
            log.info("Stream closed (cancelled)")
        except asyncio.CancelledError:
            log.info("Generation task cancelled")
            return
        except Exception as e:
            log.error(f"Generation error: {e}")
            await self._send(ws, "error", {"error": str(e), "seq": seq})
            return

        elapsed = time.time() - start_time
        tok_s = token_count / elapsed if elapsed > 0 else 0

        # Check if this speculation was promoted during generation
        promoted = speculative and session.state == State.COMMITTED
        is_final = not speculative or promoted

        if is_final and full_response:
            # Add to conversation history — either direct commit or promoted speculation
            session.conversation.append({"role": "user", "content": text})
            session.conversation.append({"role": "assistant", "content": full_response})
            session.total_tokens += token_count
            if promoted:
                log.info(f"Promoted speculation completed: {token_count} tokens, {tok_s:.1f} tok/s")

        if speculative and not promoted:
            session.total_wasted += token_count  # Truly wasted — never committed

        await self._send(ws, "done", {
            "seq": seq,
            "speculative": not is_final,  # False if promoted or committed
            "promoted": promoted,
            "tokens": token_count,
            "tok_s": round(tok_s, 1),
            "elapsed": round(elapsed, 2),
            "total_tokens": session.total_tokens,
            "total_wasted": session.total_wasted,
        })

        if is_final:
            session.state = State.IDLE
            await self._send(ws, "state", {"state": "idle"})

    async def _cancel_generation(self, ws, session: Session, reason: str):
        """Cancel the current generation."""
        wasted = session.tokens_generated

        if session.cancel_event:
            session.cancel_event.set()

        if session.generation_task and not session.generation_task.done():
            session.generation_task.cancel()
            try:
                await asyncio.wait_for(session.generation_task, timeout=1.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass

        # Reset cancel event
        session.cancel_event = asyncio.Event()

        session.total_wasted += wasted
        await self._send(ws, "cancelled", {
            "seq": session.current_seq,
            "reason": reason,
            "tokens_wasted": wasted,
            "total_wasted": session.total_wasted,
        })

        log.info(f"Cancelled: {reason}, wasted {wasted} tokens")

    async def _cancel_all(self, session: Session):
        """Cancel everything."""
        if session.cancel_event:
            session.cancel_event.set()
        if session.debounce_task and not session.debounce_task.done():
            session.debounce_task.cancel()
        if session.generation_task and not session.generation_task.done():
            session.generation_task.cancel()
            try:
                await asyncio.wait_for(session.generation_task, timeout=1.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass

    async def _handle_benchmark(self, ws, session: Session, data: dict):
        """Run a traditional (non-duplex) benchmark for comparison."""
        text = data.get("text", "").strip()
        if not text:
            return

        messages = [{"role": "system", "content": session.config.system_prompt}]
        messages.append({"role": "user", "content": text})

        payload = {
            "messages": messages,
            "stream": True,
            "max_tokens": 1024,
            "temperature": 0.7,
        }
        if session.config.model:
            payload["model"] = session.config.model

        token_count = 0
        full_response = ""
        start_time = time.time()
        first_token_time = None

        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:
                async with client.stream(
                    "POST",
                    f"{self.api_base}/chat/completions",
                    json=payload,
                    headers={"Content-Type": "application/json"},
                ) as response:
                    async for line in response.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        data_str = line[6:]
                        if data_str.strip() == "[DONE]":
                            break

                        try:
                            chunk = json.loads(data_str)
                            delta = chunk.get("choices", [{}])[0].get("delta", {})
                            content = delta.get("content", "")
                            if content:
                                token_count += 1
                                full_response += content
                                if first_token_time is None:
                                    first_token_time = time.time()

                                await self._send(ws, "benchmark_token", {
                                    "token": content,
                                    "n": token_count,
                                })
                        except (json.JSONDecodeError, IndexError, KeyError):
                            continue
        except Exception as e:
            log.error(f"Benchmark error: {e}")
            await self._send(ws, "error", {"error": str(e)})
            return

        elapsed = time.time() - start_time
        ttft = (first_token_time - start_time) if first_token_time else elapsed
        tok_s = token_count / elapsed if elapsed > 0 else 0

        await self._send(ws, "benchmark_done", {
            "tokens": token_count,
            "elapsed": round(elapsed, 2),
            "ttft": round(ttft, 3),
            "tok_s": round(tok_s, 1),
            "response": full_response,
        })

    async def _send(self, ws, msg_type: str, data: dict):
        """Send a JSON message over WebSocket."""
        try:
            await ws.send_json({"type": msg_type, **data})
        except ConnectionResetError:
            pass

    def run(self):
        app = web.Application()
        app.router.add_get("/ws", self.handle_websocket)
        # Serve static files from same directory
        app.router.add_static("/", path=".", name="static")

        log.info(f"DuplexChat server starting on http://localhost:{self.port}")
        log.info(f"API endpoint: {self.api_base}")
        log.info(f"Open http://localhost:{self.port}/index.html to begin")
        web.run_app(app, host="0.0.0.0", port=self.port)


def main():
    parser = argparse.ArgumentParser(description="DuplexChat — AI that thinks while you type")
    parser.add_argument("--api", default="http://localhost:8090/v1",
                        help="OpenAI-compatible API base URL")
    parser.add_argument("--port", type=int, default=8765,
                        help="WebSocket server port")
    args = parser.parse_args()

    server = DuplexChatServer(api_base=args.api, port=args.port)
    server.run()


if __name__ == "__main__":
    main()
