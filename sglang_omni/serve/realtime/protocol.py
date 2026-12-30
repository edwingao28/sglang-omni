"""Strict direct-WebSocket projection of the shared realtime subset."""

from __future__ import annotations

import asyncio
import base64
import binascii
import hmac
import json
import logging
import secrets
import time
import uuid
from collections import deque
from typing import Protocol

from pydantic import ValidationError
from starlette.status import (
    WS_1000_NORMAL_CLOSURE,
    WS_1008_POLICY_VIOLATION,
    WS_1011_INTERNAL_ERROR,
    WS_1013_TRY_AGAIN_LATER,
)
from starlette.websockets import WebSocket, WebSocketDisconnect

from sglang_omni.admission import ContextExhaustedError, SessionCapacityExhaustedError
from sglang_omni.serve.realtime.constants import (
    CLOSE_REASON_CLIENT_CLOSED,
    CLOSE_REASON_CONTEXT_LIMIT,
    CLOSE_REASON_DISCONNECT,
    CLOSE_REASON_IDLE_TIMEOUT,
    CLOSE_REASON_INTERNAL,
    CLOSE_REASON_OUTPUT_BUDGET_EXHAUSTED,
    CLOSE_REASON_SESSION_IDLE_TIMEOUT,
    CLOSE_REASON_SESSION_UPDATE_TIMEOUT,
)
from sglang_omni.serve.realtime.control import Closed, ControlEvent, Failure
from sglang_omni.serve.realtime.projection import project_control, project_output
from sglang_omni.serve.realtime.runtime import SessionRuntime
from sglang_omni.serve.realtime.schema import (
    CLIENT_EVENT,
    MAX_EVENT_ID_LENGTH,
    AudioAppendEvent,
    ConversationItemCreateEvent,
    ConversationItemTruncateEvent,
    FunctionCallOutputItem,
    ImageAppendEvent,
    SayEvent,
    SessionUpdateEvent,
)
from sglang_omni.serve.realtime.task_cleanup import cancel_local_tasks
from sglang_omni.serve.realtime.types import (
    Envelope,
    OutputBudgetError,
    ProtocolError,
    RealtimeDeployment,
    failure_code,
)

logger = logging.getLogger(__name__)

MAX_CLOSE_REASON_BYTES = 123
POLICY_CLOSE_REASONS = frozenset(
    {
        CLOSE_REASON_SESSION_UPDATE_TIMEOUT,
        CLOSE_REASON_IDLE_TIMEOUT,
        CLOSE_REASON_SESSION_IDLE_TIMEOUT,
        CLOSE_REASON_CONTEXT_LIMIT,
        CLOSE_REASON_OUTPUT_BUDGET_EXHAUSTED,
        ContextExhaustedError.CODE,
    }
)
RETRY_LATER_CLOSE_REASONS = frozenset({SessionCapacityExhaustedError.CODE})


def observe_close_task(task: asyncio.Task[None]) -> None:
    if not task.cancelled():
        task.exception()
    else:
        pass


async def close_websocket_bounded(
    websocket: WebSocket,
    timeout_s: float,
    code: int | None = None,
    reason: str = "",
) -> None:
    """Do not let a stalled transport retain the session during cleanup."""
    close = websocket.close() if code is None else websocket.close(code, reason)
    close_task = asyncio.create_task(close)
    try:
        finished, _ = await asyncio.wait({close_task}, timeout=timeout_s)
        if finished:
            await close_task
        else:
            logger.warning("Realtime websocket close exceeded cleanup timeout")
    except Exception:
        logger.debug("Realtime websocket close failed", exc_info=True)
    finally:
        if not close_task.done():
            close_task.cancel()
            close_task.add_done_callback(observe_close_task)
        else:
            pass


def reject_nonfinite_number(constant: str) -> float:
    raise ValueError(f"nonfinite JSON number {constant}")


class ReleaseSlot(Protocol):
    def __call__(self) -> None: ...


class SharedRealtimeSession:
    def __init__(self, websocket: WebSocket, runtime: SessionRuntime) -> None:
        self.websocket = websocket
        self.runtime = runtime
        self.session_id = runtime.session_id
        # Called before the terminal session.closed event is sent so an immediate
        # reconnect can take the slot this session is about to vacate.
        self.release_slot: ReleaseSlot | None = None

    async def run(self) -> None:
        self.runtime.start()
        reader = asyncio.create_task(self.read())
        sender = asyncio.create_task(self.send())
        runtime_closed = asyncio.create_task(self.runtime.closed_event.wait())
        is_disconnected = False
        try:
            finished_tasks, _ = await asyncio.wait(
                (reader, sender, runtime_closed), return_when=asyncio.FIRST_COMPLETED
            )
            for task in finished_tasks - {runtime_closed}:
                try:
                    has_client_left = task.result() is True
                except WebSocketDisconnect:
                    has_client_left = True
                is_disconnected = is_disconnected or has_client_left
        finally:
            try:
                await self.runtime.close(CLOSE_REASON_DISCONNECT)
                if not is_disconnected and not sender.done():
                    try:
                        await asyncio.wait_for(
                            asyncio.shield(sender),
                            self.runtime.limits.cleanup_timeout_s,
                        )
                    except (asyncio.TimeoutError, WebSocketDisconnect):
                        pass
                else:
                    pass
            finally:
                await cancel_local_tasks(
                    (reader, sender, runtime_closed),
                    self.runtime.limits.cleanup_timeout_s,
                )

    async def teardown(self) -> None:
        await self.runtime.close(CLOSE_REASON_DISCONNECT)

    def server_event(self, envelope: Envelope) -> dict[str, object]:
        if isinstance(envelope.event, ControlEvent):
            server_event = project_control(envelope.event)
        else:
            server_event = project_output(
                envelope.event, output_modalities=envelope.output_modalities
            )
        server_event["event_id"] = "evt_" + uuid.uuid4().hex
        if envelope.unit is not None:
            unit = envelope.unit
            server_event.setdefault("sglang", {}).update(
                {
                    "unit_id": unit.unit_id,
                    "chunk_seq": envelope.chunk_index,
                    "media_time": dict(
                        t_start_ms=self.runtime.capabilities.input_duration_ms(
                            unit.start_sample
                        ),
                        duration_ms=self.runtime.capabilities.input_duration_ms(
                            unit.real_samples
                        ),
                    ),
                }
            )
        else:
            pass
        return server_event

    async def send(self) -> None:
        async for envelope in self.runtime.outputs():
            server_event = self.server_event(envelope)
            if isinstance(envelope.event, Closed) and self.release_slot is not None:
                release_slot = self.release_slot
                self.release_slot = None
                release_slot()
            else:
                pass
            self.runtime.output_buffer.before_send(envelope)
            await self.websocket.send_text(json.dumps(server_event, allow_nan=False))
            if not isinstance(envelope.event, ControlEvent):
                self.runtime.mark_activity()
            else:
                pass
            self.runtime.output_buffer.sent(envelope)
            del envelope, server_event
        close_code, close_reason = self.close_frame()
        await self.websocket.close(close_code, close_reason)

    def close_frame(self) -> tuple[int, str]:
        close_reason = self.runtime.close_reason
        assert close_reason is not None
        if close_reason in (CLOSE_REASON_CLIENT_CLOSED, CLOSE_REASON_DISCONNECT):
            close_code = WS_1000_NORMAL_CLOSURE
        elif close_reason in POLICY_CLOSE_REASONS:
            close_code = WS_1008_POLICY_VIOLATION
        elif close_reason in RETRY_LATER_CLOSE_REASONS:
            close_code = WS_1013_TRY_AGAIN_LATER
        else:
            close_code = WS_1011_INTERNAL_ERROR
        close_reason = close_reason.encode("utf-8")[:MAX_CLOSE_REASON_BYTES].decode(
            "utf-8", errors="ignore"
        )
        return close_code, close_reason

    async def read(self, websocket: WebSocket | None = None) -> bool:
        """Returns whether the client disconnected."""
        websocket = websocket or self.websocket
        while self.runtime.state != "CLOSED":
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                return True
            else:
                pass
            event_id: str | None = None
            try:
                if message.get("bytes") is not None:
                    raise ProtocolError(
                        "invalid_request", "binary frames are unsupported"
                    )
                else:
                    pass
                try:
                    raw_event = json.loads(
                        message.get("text", ""),
                        parse_constant=reject_nonfinite_number,
                    )
                except (ValueError, TypeError) as exc:
                    raise ProtocolError("invalid_request", "invalid JSON") from exc
                client_event_id = (
                    raw_event.get("event_id") if isinstance(raw_event, dict) else None
                )
                if (
                    isinstance(client_event_id, str)
                    and 0 < len(client_event_id) <= MAX_EVENT_ID_LENGTH
                ):
                    event_id = client_event_id
                else:
                    pass
                try:
                    await self.dispatch_from(websocket, raw_event)
                finally:
                    del raw_event, client_event_id
            except ProtocolError as exc:
                try:
                    self.runtime.notify(
                        Failure(exc.code, str(exc), False, event_id, exc.param)
                    )
                except OutputBudgetError as budget_error:
                    self.runtime.fail(
                        str(budget_error), CLOSE_REASON_OUTPUT_BUDGET_EXHAUSTED
                    )
                    return False
            except Exception as exc:
                code = failure_code(exc)
                logger.error(
                    f"Realtime session {self.session_id} dispatch failed: {exc}",
                    exc_info=code == CLOSE_REASON_INTERNAL,
                )
                self.runtime.fail(str(exc), code, event_id=event_id)
                return False
            del message
        return False

    async def dispatch_from(self, websocket: WebSocket, raw_event: object) -> None:
        await self.dispatch(raw_event)

    async def dispatch(self, raw_event: object) -> None:
        try:
            event = CLIENT_EVENT.validate_python(raw_event)
        except ValidationError as exc:
            error = exc.errors()[0]
            code = (
                "not_supported"
                if error["type"] == "union_tag_invalid"
                else "invalid_request"
            )
            raise ProtocolError(
                code, error["msg"], ".".join(str(part) for part in error["loc"])
            ) from exc
        if isinstance(event, SessionUpdateEvent):
            await self.runtime.update(event.session, event.event_id)
        elif isinstance(event, AudioAppendEvent):
            max_encoded_audio_chars = (self.runtime.limits.max_input_bytes + 2) // 3 * 4
            if len(event.audio) > max_encoded_audio_chars:
                raise ProtocolError(
                    "buffer_overflow", "encoded audio exceeds input budget"
                )
            else:
                pass
            try:
                pcm = base64.b64decode(event.audio, validate=True)
            except (ValueError, binascii.Error) as exc:
                raise ProtocolError(
                    "invalid_request", "invalid base64 audio", "audio"
                ) from exc
            await self.runtime.append(
                pcm, event.sglang.seq, event.sglang.t_start_ms, event.event_id
            )
        elif isinstance(event, ImageAppendEvent):
            max_encoded_image_chars = (
                (self.runtime.capabilities.max_image_bytes + 2) // 3 * 4
            )
            if len(event.image) > max_encoded_image_chars:
                raise ProtocolError(
                    "buffer_overflow", "encoded image exceeds input budget"
                )
            else:
                pass
            try:
                image = base64.b64decode(event.image, validate=True)
            except (ValueError, binascii.Error) as exc:
                raise ProtocolError(
                    "invalid_request", "invalid base64 image", "image"
                ) from exc
            await self.runtime.append_image(image, event.sglang.t_ms, event.event_id)
        elif event.type == "input_audio_buffer.clear":
            await self.runtime.clear(event.event_id)
        elif event.type == "response.cancel":
            await self.runtime.cancel()
        elif event.type == "input_audio_buffer.commit":
            await self.runtime.commit()
        elif isinstance(event, ConversationItemTruncateEvent):
            await self.runtime.truncate(event.item_id, event.audio_end_ms)
        elif isinstance(event, ConversationItemCreateEvent):
            if isinstance(event.item, FunctionCallOutputItem):
                await self.runtime.answer_call(event.item.call_id, event.item.output)
            else:
                text = "\n".join(part.text for part in event.item.content)
                await self.runtime.create_item(
                    event.item.role, text, wait=False, event_id=event.event_id
                )
        elif isinstance(event, SayEvent):
            await self.runtime.say(event.text)
        elif event.type == "sglang.input_audio.end":
            await self.runtime.end(event.event_id)
        elif event.type == "session.close":
            await self.runtime.close(CLOSE_REASON_CLIENT_CLOSED, event.event_id)
        else:
            self.runtime.require_open()
            raise ProtocolError(
                "not_applicable", "manual turn commands are not granted"
            )


class ResumableRealtimeSession(SharedRealtimeSession):
    """Keep one audio runtime and a bounded replay log across brief transport loss."""

    def __init__(
        self,
        websocket: WebSocket,
        runtime: SessionRuntime,
        owner_digest: bytes,
        deployment: RealtimeDeployment,
    ) -> None:
        super().__init__(websocket, runtime)
        self.deployment = deployment
        self.owner_digest = owner_digest
        self.attached_websocket: WebSocket | None = websocket
        self.websocket: WebSocket | None = websocket
        self.connection_lock = asyncio.Lock()
        self.delivery_lock = asyncio.Lock()
        self.connection_lost = asyncio.Event()
        self.sender_task: asyncio.Task[None] | None = None
        self.resume_token: str | None = None
        self.disconnected_at: float | None = None
        self.server_sequence = 0
        self.first_replay_sequence = 1
        self.replay_log: deque[tuple[int, float, str, int]] = deque()
        self.replay_bytes = 0

    async def run(self) -> bool:
        websocket = self.attached_websocket
        assert websocket is not None
        if self.sender_task is None:
            self.runtime.start()
            self.sender_task = asyncio.create_task(self.send())
        else:
            pass
        reader = asyncio.create_task(self.read(websocket))
        runtime_closed = asyncio.create_task(self.runtime.closed_event.wait())
        connection_lost = asyncio.create_task(self.connection_lost.wait())
        should_keep = False
        try:
            finished, _ = await asyncio.wait(
                (reader, runtime_closed, connection_lost, self.sender_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if runtime_closed in finished:
                return False
            else:
                pass
            if self.sender_task in finished:
                self.sender_task.result()
                await self.runtime.close(CLOSE_REASON_INTERNAL)
                return False
            else:
                pass
            if reader in finished:
                try:
                    disconnected = reader.result()
                except WebSocketDisconnect:
                    disconnected = True
                should_keep = disconnected
            else:
                should_keep = True
            should_keep = (
                should_keep
                and self.resume_token is not None
                and self.runtime.state == "OPEN"
            )
            if not should_keep:
                await self.runtime.close(CLOSE_REASON_DISCONNECT)
            else:
                async with self.connection_lock:
                    if self.attached_websocket is websocket:
                        self.disconnected_at = time.monotonic()
                    else:
                        pass
            return should_keep
        finally:
            if should_keep:
                for task in (reader, runtime_closed, connection_lost):
                    if not task.done():
                        task.cancel()
                    else:
                        pass
            else:
                await cancel_local_tasks(
                    (reader, runtime_closed, connection_lost),
                    self.runtime.limits.cleanup_timeout_s,
                )

    async def teardown(self) -> None:
        await self.runtime.close(CLOSE_REASON_DISCONNECT)
        if self.sender_task is not None:
            try:
                await asyncio.wait_for(
                    asyncio.shield(self.sender_task),
                    self.runtime.limits.cleanup_timeout_s,
                )
            except (asyncio.TimeoutError, WebSocketDisconnect):
                self.sender_task.cancel()
                if self.websocket is not None:
                    await close_websocket_bounded(
                        self.websocket, self.runtime.limits.cleanup_timeout_s
                    )
                else:
                    pass
        else:
            pass

    def trim_replay_log(self) -> None:
        cutoff = time.monotonic() - self.deployment.resume_grace_s
        while self.replay_log and (
            self.replay_log[0][1] < cutoff
            or len(self.replay_log) > self.deployment.max_resume_log_events
            or self.replay_bytes > self.deployment.max_resume_log_bytes
        ):
            sequence, _, _, size_bytes = self.replay_log.popleft()
            self.replay_bytes -= size_bytes
            self.first_replay_sequence = sequence + 1

    async def send(self) -> None:
        async for envelope in self.runtime.outputs():
            server_event = self.server_event(envelope)
            if server_event is None:
                continue
            else:
                pass
            if server_event["type"] == "session.updated":
                session = server_event["session"]
                granted = session["sglang"]["granted"]
                session["sglang"]["granted"] = {
                    **granted,
                    "supports_resume": True,
                    "input_modalities": ["audio"],
                }
            else:
                pass
            self.runtime.output_buffer.before_send(envelope)
            async with self.delivery_lock:
                self.server_sequence += 1
                sequence = self.server_sequence
                server_event.setdefault("sglang", {})["server_seq"] = sequence
                serialized = json.dumps(server_event, allow_nan=False)
                size_bytes = len(serialized.encode("utf-8"))
                self.replay_log.append(
                    (sequence, time.monotonic(), serialized, size_bytes)
                )
                self.replay_bytes += size_bytes
                self.trim_replay_log()
                websocket = self.websocket
                if websocket is not None:
                    try:
                        async with asyncio.timeout(5):
                            await websocket.send_text(serialized)
                            if (
                                server_event["type"] == "session.updated"
                                and self.resume_token is None
                            ):
                                resume_token = secrets.token_urlsafe(32)
                                await websocket.send_json(
                                    {
                                        "type": "session.resume_ready",
                                        "session_id": self.session_id,
                                        "resume_token": resume_token,
                                        "resume_grace_ms": int(
                                            self.deployment.resume_grace_s * 1000
                                        ),
                                    }
                                )
                                self.resume_token = resume_token
                            else:
                                pass
                    except (WebSocketDisconnect, OSError, RuntimeError, TimeoutError):
                        self.websocket = None
                        self.connection_lost.set()
                else:
                    pass
            if not isinstance(envelope.event, ControlEvent):
                self.runtime.mark_activity()
            else:
                pass
            self.runtime.output_buffer.sent(envelope)
        websocket = self.websocket
        if websocket is not None:
            close_code, close_reason = self.close_frame()
            await close_websocket_bounded(
                websocket,
                self.runtime.limits.cleanup_timeout_s,
                close_code,
                close_reason,
            )
        else:
            pass

    async def dispatch_from(self, websocket: WebSocket, raw_event: object) -> None:
        async with self.connection_lock:
            if websocket is not self.attached_websocket:
                return
            else:
                pass
            if isinstance(raw_event, dict) and raw_event.get("type") == "session.ack":
                sequence = raw_event.get("server_seq")
                if (
                    type(sequence) is not int
                    or sequence < 0
                    or sequence > self.server_sequence
                ):
                    raise ProtocolError(
                        "invalid_request", "invalid server event acknowledgement"
                    )
                else:
                    pass
                async with self.delivery_lock:
                    while self.replay_log and self.replay_log[0][0] <= sequence:
                        removed_sequence, _, _, size_bytes = self.replay_log.popleft()
                        self.replay_bytes -= size_bytes
                        self.first_replay_sequence = removed_sequence + 1
                return
            else:
                pass
            if (
                isinstance(raw_event, dict)
                and raw_event.get("type") == "session.update"
            ):
                requested = raw_event.get("session")
                if (
                    not isinstance(requested, dict)
                    or requested.get("tools")
                    or requested.get("output_modalities") != ["audio"]
                ):
                    raise ProtocolError(
                        "not_supported", "resume requires audio output without tools"
                    )
                else:
                    pass
                extension = requested.get("sglang") or {}
                if not isinstance(extension, dict) or extension.get("avatar"):
                    raise ProtocolError(
                        "not_supported", "resume does not support avatar output"
                    )
                else:
                    pass
            else:
                pass
            if isinstance(raw_event, dict) and raw_event.get("type") in (
                "sglang.input_image.append",
                "conversation.item.create",
            ):
                raise ProtocolError(
                    "not_supported", "resume supports audio only without tools"
                )
            else:
                pass
            await super().dispatch(raw_event)

    async def detach_if_current(self, websocket: WebSocket) -> bool:
        async with self.connection_lock:
            if websocket is not self.attached_websocket:
                return False
            else:
                pass
            async with self.delivery_lock:
                self.websocket = None
                self.attached_websocket = None
            return True

    async def attach(
        self, websocket: WebSocket, owner_digest: bytes | None, request: object
    ) -> None:
        if not isinstance(request, dict) or request.get("type") != "session.resume":
            raise ValueError("Invalid resume request; start a new conversation.")
        else:
            pass
        token = request.get("resume_token")
        acknowledged_sequence = request.get("last_event_seq")
        first_retained_input = request.get("next_input_seq")
        playback = request.get("playback")
        if (
            owner_digest is None
            or not hmac.compare_digest(self.owner_digest, owner_digest)
            or not isinstance(token, str)
            or self.resume_token is None
            or not hmac.compare_digest(self.resume_token, token)
        ):
            raise ValueError("Resume credential or owner was rejected.")
        else:
            pass
        if (
            type(acknowledged_sequence) is not int
            or type(first_retained_input) is not int
            or acknowledged_sequence < 0
            or first_retained_input < 0
            or not isinstance(playback, dict)
            or any(
                type(playback.get(field)) is not int or playback[field] < 0
                for field in ("generation", "played_samples", "queued_samples")
            )
        ):
            raise ValueError("Resume progress is missing; start a new conversation.")
        else:
            pass
        async with self.connection_lock:
            if self.resume_token is None or not hmac.compare_digest(
                self.resume_token, token
            ):
                raise ValueError("Resume credential or owner was rejected.")
            else:
                pass
            async with self.delivery_lock:
                if (
                    self.disconnected_at is not None
                    and time.monotonic() - self.disconnected_at
                    >= self.deployment.resume_grace_s
                ):
                    raise ValueError("Resume grace expired; start a new conversation.")
                else:
                    pass
                self.trim_replay_log()
                if (
                    self.runtime.state != "OPEN"
                    or acknowledged_sequence < self.first_replay_sequence - 1
                    or acknowledged_sequence > self.server_sequence
                    or first_retained_input > self.runtime.next_append_sequence
                ):
                    raise ValueError(
                        "Resume history is unavailable; start a new conversation."
                    )
                else:
                    pass
                old_websocket = self.attached_websocket
                resume_token = secrets.token_urlsafe(32)
                async with asyncio.timeout(5):
                    await websocket.send_json(
                        {
                            "type": "session.resumed",
                            "session_id": self.session_id,
                            "resume_token": resume_token,
                            "next_input_seq": self.runtime.next_append_sequence,
                            "replay_from_seq": acknowledged_sequence + 1,
                        }
                    )
                    for sequence, _, serialized, _ in self.replay_log:
                        if sequence > acknowledged_sequence:
                            await websocket.send_text(serialized)
                        else:
                            pass
                    await websocket.send_json(
                        {
                            "type": "session.replay_complete",
                            "server_seq": self.server_sequence,
                        }
                    )
                self.resume_token = resume_token
                self.websocket = websocket
                self.attached_websocket = websocket
                self.disconnected_at = None
                self.connection_lost.clear()
        if old_websocket is not None and old_websocket is not websocket:
            await close_websocket_bounded(old_websocket, 0.1)
        else:
            pass
