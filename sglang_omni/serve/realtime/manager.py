from __future__ import annotations

import asyncio
import logging
from dataclasses import replace

from fastapi import WebSocket

from sglang_omni.audio.semantic_vad import SemanticEOUModel
from sglang_omni.client import Client
from sglang_omni.config.schema import PipelineConfig, RealtimeTranscriptionConfig
from sglang_omni.serve.realtime.protocol import (
    ResumableRealtimeSession,
    SharedRealtimeSession,
)
from sglang_omni.serve.realtime.runtime import SessionRuntime
from sglang_omni.serve.realtime.session import RealtimeSession
from sglang_omni.serve.realtime.transcription_session import (
    RealtimeTranscriptionSession,
)
from sglang_omni.serve.realtime.types import RealtimeDeployment, RuntimeLimits

logger = logging.getLogger(__name__)

RealtimeConnection = (
    RealtimeSession | SharedRealtimeSession | RealtimeTranscriptionSession
)


def runtime_limits_for_pipeline(
    pipeline_config: PipelineConfig | None,
    runtime_limits: RuntimeLimits | None = None,
) -> RuntimeLimits:
    """Apply pipeline timeouts without changing other runtime limits."""
    resolved_limits = RuntimeLimits() if runtime_limits is None else runtime_limits
    if pipeline_config is None:
        return resolved_limits
    else:
        return replace(
            resolved_limits,
            session_update_timeout_s=pipeline_config.realtime_session_update_timeout_s,
            idle_timeout_s=pipeline_config.realtime_idle_timeout_s,
        )


class RealtimeSessionManager:
    def __init__(
        self,
        *,
        deployment: RealtimeDeployment | None = None,
        client: Client,
        model_name: str,
        supports_audio_output: bool = False,
        transcription_config: RealtimeTranscriptionConfig | None = None,
        smart_turn_model: SemanticEOUModel | None = None,
    ) -> None:
        self.transcription_config = transcription_config
        self.deployment = deployment
        self.client = client
        self.model_name = model_name
        self.supports_audio_output = supports_audio_output
        self.smart_turn_model = smart_turn_model
        self.sessions: dict[str, RealtimeConnection] = {}
        self.expiry_tasks: dict[str, asyncio.Task[None]] = {}

    def open(
        self,
        websocket: WebSocket,
        *,
        intent: str = "conversation",
        resume_requested: bool = False,
        owner_digest: bytes | None = None,
    ) -> RealtimeConnection:
        normalized_intent = intent.strip().casefold()
        if resume_requested and (
            normalized_intent != "conversation"
            or self.deployment is None
            or not self.deployment.resume_enabled
            or owner_digest is None
        ):
            raise ValueError("Resuming this realtime session is unavailable.")
        else:
            pass
        if normalized_intent == "transcription":
            if self.transcription_config is None:
                raise ValueError(
                    "This pipeline does not support realtime transcription."
                )
            else:
                pass
            session: RealtimeConnection = RealtimeTranscriptionSession(
                websocket,
                client=self.client,
                model_name=self.model_name,
                transcription_config=self.transcription_config,
                strategy=self.transcription_config.strategy_cls(),
            )
        elif normalized_intent != "conversation":
            raise ValueError(
                "Realtime intent must be 'conversation' or 'transcription'."
            )
        elif self.deployment is None:
            session = RealtimeSession(
                websocket,
                client=self.client,
                model_name=self.model_name,
                supports_audio_output=self.supports_audio_output,
                smart_turn_model=self.smart_turn_model,
            )
        else:
            runtime = SessionRuntime(
                self.model_name,
                self.deployment.capabilities,
                self.deployment.adapter_factory,
                self.deployment.limits,
            )
            if resume_requested:
                assert owner_digest is not None
                session = ResumableRealtimeSession(
                    websocket, runtime, owner_digest, self.deployment
                )
            else:
                session = SharedRealtimeSession(websocket, runtime)
                session.release_slot = (
                    lambda session_id=session.session_id: self.release(session_id)
                )
        self.sessions[session.session_id] = session
        logger.info(
            f"Realtime session opened: {session.session_id} intent={normalized_intent}"
        )
        return session

    def release(self, session_id: str) -> None:
        """Free a session's slot before its terminal event reaches the client."""
        self.sessions.pop(session_id, None)

    async def close(self, session_id: str) -> None:
        expiry_task = self.expiry_tasks.pop(session_id, None)
        if expiry_task is not None and expiry_task is not asyncio.current_task():
            expiry_task.cancel()
        else:
            pass
        session = self.sessions.pop(session_id, None)
        if session is not None:
            await session.teardown()
        else:
            pass
        logger.info(f"Realtime session closed: {session_id}")

    async def finish_connection(
        self, session: RealtimeConnection, websocket: WebSocket, keep: bool
    ) -> None:
        if isinstance(session, ResumableRealtimeSession):
            if not await session.detach_if_current(websocket):
                return
            else:
                pass
            if session.attached_websocket is not None:
                return
            else:
                pass
            if keep and session.runtime.state == "OPEN":
                self.expiry_tasks[session.session_id] = asyncio.create_task(
                    self.expire(session)
                )
                return
            else:
                pass
        else:
            pass
        await self.close(session.session_id)

    async def expire(self, session: ResumableRealtimeSession) -> None:
        disconnected_at = session.disconnected_at
        remaining_seconds = session.deployment.resume_grace_s - (
            asyncio.get_running_loop().time() - disconnected_at
            if disconnected_at is not None
            else 0
        )
        try:
            await asyncio.wait_for(
                session.runtime.closed_event.wait(), max(0, remaining_seconds)
            )
        except asyncio.TimeoutError:
            pass
        async with session.connection_lock:
            if (
                self.sessions.get(session.session_id) is session
                and session.attached_websocket is None
            ):
                await self.close(session.session_id)
            else:
                pass

    async def resume(
        self,
        session_id: str,
        websocket: WebSocket,
        owner_digest: bytes | None,
        request: object,
    ) -> ResumableRealtimeSession:
        session = self.sessions.get(session_id)
        if not isinstance(session, ResumableRealtimeSession):
            raise ValueError("Session cannot be resumed; start a new conversation.")
        else:
            pass
        await session.attach(websocket, owner_digest, request)
        expiry_task = self.expiry_tasks.pop(session_id, None)
        if expiry_task is not None:
            expiry_task.cancel()
        else:
            pass
        return session

    def active_sessions(self) -> list[str]:
        return list(self.sessions.keys())
