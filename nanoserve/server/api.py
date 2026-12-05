"""The OpenAI-compatible FastAPI app: ``/health``, ``/v1/models``, ``/v1/completions``,
``/v1/chat/completions``, each with optional SSE streaming.

``create_app`` builds the app. Its lifespan loads the ``LLMEngine`` (off the event loop, unless
one is passed), wraps it in an ``AsyncEngine`` that runs it on its own thread, and closes that
on shutdown. The handlers reach the engine only through ``app.state.async_engine``, and never
touch the engine, its tokenizer or torch themselves: ``/health`` reads only the snapshot the
engine thread published (``AsyncEngine.stats``), and prompts are encoded and chat templates
rendered on the engine thread (``AsyncEngine.submit``).

The rules the handlers follow (the numbers are the decisions of the S08 plan):

* D3: ``submit`` validates and answers before any response starts, so an oversize or invalid
  request is a plain HTTP 400 JSON body even with ``stream=true``. A streaming response is
  created only after ``submit`` returned.
* D4: every way a response ends aborts its group. ``GroupStreamingResponse`` does it in a
  ``finally`` and closes the body generator; a non-stream handler races the collection against
  the client's disconnect and answers 499 (nobody reads it) when the client left.
* D8: only ``InvalidRequestError`` and request validation failures are 400 (never FastAPI's
  422); an unknown model is 404 ``model_not_found``; a dead or stopped engine is 503
  ``engine_unavailable``; anything else is a 500. Error bodies are ``protocol.error_body``.
* D9 and D10: usage and stream shape; see ``_event_stream``.

A failure after a stream started cannot change the HTTP status, so it is sent as an ``error``
event (``data: {"error": {...}}``, the form OpenAI SDKs raise on) followed by ``data: [DONE]``.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import os
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import anyio
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from nanoserve.config import EngineConfig
from nanoserve.engine import (
    AsyncEngine,
    EngineDeadError,
    InvalidRequestError,
    LLMEngine,
    RequestGroup,
    RequestSpec,
)
from nanoserve.server.protocol import (
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    CompletionChoice,
    CompletionChunk,
    CompletionRequest,
    CompletionResponse,
    DeltaMessage,
    ModelCard,
    ModelList,
    UsageInfo,
    error_body,
    new_id,
    unsupported_fields_in,
)
from nanoserve.utils.logging import env_stamp

logger = logging.getLogger("nanoserve.server")

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
CLIENT_CLOSED_REQUEST = 499
"""The (nginx) status for a client that left before the answer; nobody reads it."""


class ApiError(Exception):
    """An error with an HTTP status and an OpenAI error body."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        type: str = "invalid_request_error",
        param: str | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = error_body(message, type=type, param=param, code=code)


def _engine_unavailable_body(error: EngineDeadError) -> dict[str, Any]:
    return error_body(str(error), type="server_error", code="engine_unavailable")


class RequestFailedError(ApiError):
    """A request ended with ``finish_reason == "error"`` (non-finite logits).

    The engine fails only that request, but the call is one group: the answer is a failure and
    the group's other requests (the other prompts of a list) are aborted with it.
    """

    def __init__(self) -> None:
        super().__init__(
            500,
            "this request failed inside the engine (non-finite logits)",
            type="server_error",
            code="request_failed",
        )


# --- error mapping (D8) -------------------------------------------------------------------


def _json_error(status_code: int, body: dict[str, Any]) -> JSONResponse:
    return JSONResponse(body, status_code=status_code)


async def _handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
    return _json_error(exc.status_code, exc.body)


async def _handle_invalid_request(request: Request, exc: InvalidRequestError) -> JSONResponse:
    return _json_error(400, error_body(str(exc)))


async def _handle_engine_dead(request: Request, exc: EngineDeadError) -> JSONResponse:
    return _json_error(503, _engine_unavailable_body(exc))


def _location(error: dict[str, Any]) -> str:
    """The dotted request field of a Pydantic error (``messages.0.role``), or ``""``."""
    parts = [str(part) for part in error["loc"] if part != "body"]
    return "" if error["type"] == "json_invalid" else ".".join(parts)


async def _handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """A 400 (never FastAPI's 422).

    ``param`` is the rejected field when the error names one (see ``unsupported_fields_in``), and
    otherwise the top-level field of the first located error. The message keeps the full path.
    """
    errors = exc.errors()
    chat = request.url.path.endswith("/chat/completions")
    rejected = unsupported_fields_in(exc.body, chat=chat) if isinstance(exc.body, dict) else []
    located = [location for e in errors if (location := _location(e))]
    param = rejected[0] if rejected else (located[0].split(".")[0] if located else None)
    message = "; ".join(
        f"{_location(e)}: {e['msg']}" if _location(e) else str(e["msg"]) for e in errors[:5]
    )
    return _json_error(400, error_body(message or "invalid request", param=param))


async def _handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    kind = "invalid_request_error" if exc.status_code < 500 else "server_error"
    return JSONResponse(
        error_body(str(exc.detail), type=kind),
        status_code=exc.status_code,
        headers=exc.headers,  # a 405 names the methods it allows
    )


async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
    """A bug in the server: a 500 that does not echo internals (the server also logs it)."""
    return _json_error(
        500, error_body("internal server error", type="server_error", code="internal_error")
    )


# --- the streaming response (D4) ----------------------------------------------------------


class GroupStreamingResponse(StreamingResponse):
    """A ``StreamingResponse`` that aborts its ``RequestGroup`` however it ends.

    Normal end, ``ClientDisconnect``, cancellation and any exception all leave through the
    ``finally``: the group is aborted (``abort`` is idempotent) and the body generator is closed
    (shielded from a cancel that is still being delivered), so its own ``finally`` has run by
    the time the response is over, whichever ``await`` the cancel landed in.
    """

    def __init__(self, group: RequestGroup, content: AsyncIterator[str], **kwargs: Any) -> None:
        kwargs.setdefault("media_type", "text/event-stream")
        kwargs.setdefault("headers", SSE_HEADERS)
        super().__init__(content, **kwargs)
        self.group = group

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.group.abort()
            aclose = getattr(self.body_iterator, "aclose", None)
            if aclose is not None:
                with anyio.CancelScope(shield=True):
                    await aclose()


# --- collecting and streaming a group -----------------------------------------------------


@dataclasses.dataclass
class _Outcome:
    """What a finished group produced, per index of its specs."""

    texts: list[str]
    finish_reasons: list[str | None]
    completion_tokens: int


async def _gather(group: RequestGroup) -> _Outcome:
    n = len(group.request_ids)
    texts: list[list[str]] = [[] for _ in range(n)]
    reasons: list[str | None] = [None] * n
    last_counts = [0] * n
    async with contextlib.aclosing(group.__aiter__()) as outputs:
        async for index, output in outputs:
            if output.finish_reason == "error":
                raise RequestFailedError()
            texts[index].append(output.delta_text)
            last_counts[index] = output.num_output_tokens
            if output.finished:
                reasons[index] = output.finish_reason
    if any(reason is None for reason in reasons):
        raise RuntimeError("the request group ended before every request finished")
    return _Outcome(["".join(parts) for parts in texts], reasons, sum(last_counts))


async def _wait_for_disconnect(request: Request) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass


def _retrieve(task: asyncio.Future[Any]) -> None:
    """Done callback: mark a cancelled helper task's outcome as seen."""
    if not task.cancelled():
        task.exception()


async def _gather_unless_disconnected(request: Request, group: RequestGroup) -> _Outcome | None:
    """``_gather(group)``, or ``None`` when the client disconnects first (the group is aborted).

    The body has been read when this runs, so ``request.receive()`` only returns on a
    disconnect. A ``receive`` that raises is not a disconnect: its exception propagates (a 500),
    it is never answered as a client that left. Whatever way this ends, the group is aborted and
    both helper tasks are cancelled (not awaited: this may itself be running inside a
    cancellation).
    """
    collector = asyncio.ensure_future(_gather(group))
    watcher = asyncio.ensure_future(_wait_for_disconnect(request))
    try:
        await asyncio.wait({collector, watcher}, return_when=asyncio.FIRST_COMPLETED)
        if collector.done():
            return collector.result()
        watcher.result()  # a failed watcher raises here; a disconnect returns None
        return None
    finally:
        group.abort()
        for task in (collector, watcher):
            task.add_done_callback(_retrieve)
            task.cancel()


def _sse(payload: str) -> str:
    return f"data: {payload}\n\n"


async def _event_stream(
    group: RequestGroup,
    make_chunk: Callable[[int, str, str | None], str],
    make_usage: Callable[[UsageInfo], str] | None,
) -> AsyncIterator[str]:
    """The SSE events of a group (D9, D10).

    An output becomes a chunk only when its text is non-empty or it is the last of its request,
    and an index's last chunk carries ``finish_reason``. When ``make_usage`` is given, one usage
    chunk follows the final chunk of every index. A failure (error finish, engine death) ends
    the stream with an ``error`` event, since the 200 status is already sent, and so does a group
    that ends with an index unfinished (as ``_gather`` raises); ``[DONE]`` is always last. The
    caller's ``finally`` aborts the group.
    """
    counts: dict[int, int] = {}
    finished: set[int] = set()
    try:
        async with contextlib.aclosing(group.__aiter__()) as outputs:
            async for index, output in outputs:
                if output.finish_reason == "error":
                    raise RequestFailedError()
                counts[index] = output.num_output_tokens
                if output.finished:
                    finished.add(index)
                if output.delta_text or output.finished:
                    reason = output.finish_reason if output.finished else None
                    yield _sse(make_chunk(index, output.delta_text, reason))
        if len(finished) < len(group.request_ids):  # as _gather: never a truncated success
            raise RuntimeError("the request group ended before every request finished")
        if make_usage is not None:
            prompt_tokens = sum(group.prompt_tokens)
            completion_tokens = sum(counts.values())
            usage = UsageInfo(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            )
            yield _sse(make_usage(usage))
    except ApiError as error:
        yield _sse(json.dumps(error.body))
    except EngineDeadError as error:
        yield _sse(json.dumps(_engine_unavailable_body(error)))
    except Exception:
        logger.exception("a streaming response failed")
        yield _sse(
            json.dumps(
                error_body("internal server error", type="server_error", code="internal_error")
            )
        )
    yield _sse("[DONE]")


def _usage_of(group: RequestGroup, outcome: _Outcome) -> UsageInfo:
    prompt_tokens = sum(group.prompt_tokens)
    return UsageInfo(
        prompt_tokens=prompt_tokens,
        completion_tokens=outcome.completion_tokens,
        total_tokens=prompt_tokens + outcome.completion_tokens,
    )


# --- requests to specs --------------------------------------------------------------------


def _completion_specs(body: CompletionRequest) -> list[RequestSpec]:
    """One spec per prompt; the choice ``index`` of the answer is the prompt's index (D3)."""
    prompts = [body.prompt] if isinstance(body.prompt, str) else body.prompt
    if not all(prompts):  # "" tokenizes to no ids, and the engine would name ``prompt_token_ids``
        raise InvalidRequestError("'prompt' must not be empty (nor hold an empty string)")
    return [RequestSpec(body.sampling_params(), prompt=prompt) for prompt in prompts]


def _chat_specs(body: ChatCompletionRequest) -> list[RequestSpec]:
    return [
        RequestSpec(
            body.sampling_params(),
            messages=[message.model_dump() for message in body.messages],
            chat_template_kwargs=body.chat_template_kwargs,
        )
    ]


# --- encoders of the stream chunks ---------------------------------------------------------

ChunkEncoder = Callable[[int, str, str | None], str]
UsageEncoder = Callable[[UsageInfo], str]


def _completion_encoders(name: str, include_usage: bool) -> tuple[ChunkEncoder, UsageEncoder]:
    """Encoders of ``/v1/completions`` chunks; one ``id`` and ``created`` for the whole stream."""
    response_id, created = new_id("cmpl"), _now()

    def chunk(index: int, text: str, reason: str | None) -> str:
        return CompletionChunk(
            id=response_id,
            created=created,
            model=name,
            choices=[CompletionChoice(index=index, text=text, finish_reason=reason)],
        ).to_json(include_usage=include_usage)

    def usage_chunk(usage: UsageInfo) -> str:
        return CompletionChunk(
            id=response_id, created=created, model=name, choices=[], usage=usage
        ).to_json(include_usage=True)

    return chunk, usage_chunk


def _chat_encoders(name: str, include_usage: bool) -> tuple[ChunkEncoder, UsageEncoder]:
    """Encoders of chat chunks; the role rides on the first chunk sent for an index (D10)."""
    response_id, created = new_id("chatcmpl"), _now()
    started: set[int] = set()

    def chunk(index: int, text: str, reason: str | None) -> str:
        role = None if index in started else "assistant"
        started.add(index)
        choice = ChatCompletionChunkChoice(
            index=index, delta=DeltaMessage(role=role, content=text or None), finish_reason=reason
        )
        return ChatCompletionChunk(
            id=response_id, created=created, model=name, choices=[choice]
        ).to_json(include_usage=include_usage)

    def usage_chunk(usage: UsageInfo) -> str:
        return ChatCompletionChunk(
            id=response_id, created=created, model=name, choices=[], usage=usage
        ).to_json(include_usage=True)

    return chunk, usage_chunk


# --- the app ------------------------------------------------------------------------------


def _now() -> int:
    return int(time.time())


def _running_engine(request: Request) -> AsyncEngine:
    """The app's ``AsyncEngine``; 503 when the lifespan has not run."""
    engine = getattr(request.app.state, "async_engine", None)
    if engine is None:
        raise EngineDeadError("the engine is not running")
    return engine


def _check_model(requested: str | None, served: str) -> None:
    if requested is not None and requested != served:
        raise ApiError(
            404,
            f"The model {requested!r} does not exist; this server serves {served!r}",
            param="model",
            code="model_not_found",
        )


async def _answer(
    request: Request,
    stream: bool,
    group: RequestGroup,
    *,
    encoders: Callable[[], tuple[ChunkEncoder, UsageEncoder]],
    include_usage: bool,
    reply: Callable[[_Outcome], BaseModel],
) -> Response:
    """The response for a submitted group: a stream, the finished JSON, or 499 if the client left.

    Nothing may leave the group running: any failure before a response owns it aborts it here.
    """
    try:
        if stream:
            chunk, usage_chunk = encoders()
            events = _event_stream(group, chunk, usage_chunk if include_usage else None)
            return GroupStreamingResponse(group, events)
        outcome = await _gather_unless_disconnected(request, group)
    except BaseException:
        group.abort()
        raise
    if outcome is None:
        return Response(status_code=CLIENT_CLOSED_REQUEST)
    return JSONResponse(reply(outcome).model_dump())


def _wants_usage(body: CompletionRequest | ChatCompletionRequest) -> bool:
    return body.stream_options is not None and body.stream_options.include_usage


def create_app(
    config: EngineConfig | None = None,
    *,
    engine: LLMEngine | None = None,
    env_provider: Callable[[], dict[str, Any]] = env_stamp,
) -> FastAPI:
    """Build the app. Nothing is loaded until its lifespan runs.

    The lifespan builds the ``LLMEngine`` from ``config`` (default ``EngineConfig.from_env()``)
    in a worker thread, unless ``engine`` is given; takes the environment stamp once with
    ``env_provider`` in a worker thread (after the engine exists and before its thread starts,
    so no two threads use torch at once); starts the ``AsyncEngine``; and stores it on
    ``app.state.async_engine`` (the served model name on ``app.state.model_name``, the stamp on
    ``app.state.env``).
    """

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        llm_engine = (
            engine
            if engine is not None
            else await asyncio.to_thread(LLMEngine, config or EngineConfig.from_env())
        )
        app.state.env = await asyncio.to_thread(env_provider)
        async_engine = AsyncEngine(llm_engine)
        async_engine.start()
        app.state.async_engine = async_engine
        app.state.model_name = async_engine.model_name
        try:
            yield
        finally:
            await async_engine.aclose()

    app = FastAPI(title="nanoserve", version="0.1.0", lifespan=lifespan)
    app.add_exception_handler(ApiError, _handle_api_error)
    app.add_exception_handler(InvalidRequestError, _handle_invalid_request)
    app.add_exception_handler(EngineDeadError, _handle_engine_dead)
    app.add_exception_handler(RequestValidationError, _handle_validation_error)
    app.add_exception_handler(StarletteHTTPException, _handle_http_exception)
    app.add_exception_handler(Exception, _handle_unexpected)

    @app.get("/health")
    async def health(request: Request) -> JSONResponse:
        async_engine = getattr(request.app.state, "async_engine", None)
        if async_engine is None or not async_engine.is_alive:
            return JSONResponse({"status": "unavailable"}, status_code=503)
        return JSONResponse(
            {
                "status": "ok",
                "model": async_engine.model_name,
                "kv": async_engine.stats.to_dict(),
                "engine": async_engine.engine_info,
                "env": request.app.state.env,
            }
        )

    @app.get("/v1/models")
    async def list_models(request: Request) -> JSONResponse:
        async_engine = _running_engine(request)
        if not async_engine.is_alive:  # as /health: dead or stopped is 503, not a stale 200
            raise EngineDeadError("the engine is not running")
        return JSONResponse(ModelList(data=[ModelCard(id=async_engine.model_name)]).model_dump())

    @app.post("/v1/completions")
    async def completions(body: CompletionRequest, request: Request) -> Response:
        async_engine = _running_engine(request)
        name = async_engine.model_name
        _check_model(body.model, name)
        group = await async_engine.submit(_completion_specs(body))

        def reply(outcome: _Outcome) -> CompletionResponse:
            choices = [
                CompletionChoice(index=i, text=text, finish_reason=reason)
                for i, (text, reason) in enumerate(zip(outcome.texts, outcome.finish_reasons))
            ]
            return CompletionResponse(model=name, choices=choices, usage=_usage_of(group, outcome))

        return await _answer(
            request,
            body.stream,
            group,
            encoders=lambda: _completion_encoders(name, _wants_usage(body)),
            include_usage=_wants_usage(body),
            reply=reply,
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionRequest, request: Request) -> Response:
        async_engine = _running_engine(request)
        name = async_engine.model_name
        _check_model(body.model, name)
        group = await async_engine.submit(_chat_specs(body))

        def reply(outcome: _Outcome) -> ChatCompletionResponse:
            choices = [
                ChatCompletionChoice(
                    index=i,
                    message=ChatMessage(role="assistant", content=text),
                    finish_reason=reason,
                )
                for i, (text, reason) in enumerate(zip(outcome.texts, outcome.finish_reasons))
            ]
            return ChatCompletionResponse(
                model=name, choices=choices, usage=_usage_of(group, outcome)
            )

        return await _answer(
            request,
            body.stream,
            group,
            encoders=lambda: _chat_encoders(name, _wants_usage(body)),
            include_usage=_wants_usage(body),
            reply=reply,
        )

    return app


app = create_app()


def main() -> None:
    """Serve ``app`` with uvicorn on ``HOST`` (default 127.0.0.1) and ``PORT`` (default 8000)."""
    import uvicorn

    host = os.environ.get("HOST") or "127.0.0.1"
    port = int(os.environ.get("PORT") or "8000")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
