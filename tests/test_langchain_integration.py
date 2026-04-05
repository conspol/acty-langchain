import asyncio

import pytest
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from tenacity import AsyncRetrying, stop_after_attempt, wait_fixed

from acty import ActyEngine, EngineConfig, MappingExecResolver, ResolverExecutor
from acty_langchain import LangChainRunnableExecutor, make_langchain_executor, runnable_retry_factory
from acty_core.core.types import Job, JobResult


class RecordingExecutor:
    def __init__(self, inner) -> None:
        self._inner = inner
        self.payloads: list[object] = []
        self._supports_executor_retry = False

    @property
    def supports_executor_retry(self) -> bool:
        try:
            return bool(getattr(self._inner, "supports_executor_retry"))
        except Exception:
            return self._supports_executor_retry

    @supports_executor_retry.setter
    def supports_executor_retry(self, value: bool) -> None:
        self._supports_executor_retry = bool(value)
        try:
            setattr(self._inner, "supports_executor_retry", value)
        except Exception:
            return

    def bind(self, controller) -> None:
        if hasattr(self._inner, "bind"):
            self._inner.bind(controller)

    async def execute(self, job: Job, *, pool: str) -> JobResult:
        payload = job.payload
        if isinstance(payload, dict):
            self.payloads.append(dict(payload))
        else:
            self.payloads.append(payload)
        return await self._inner.execute(job, pool=pool)


class SyncEchoRunnable:
    def __init__(self) -> None:
        self.inputs: list[object] = []

    def invoke(self, input, config=None):
        self.inputs.append(input)
        return {"echo": input}


class FlakyRunnable:
    def __init__(self) -> None:
        self.inputs: list[dict[str, int]] = []

    async def ainvoke(self, input, config=None):
        self.inputs.append(input)
        if input["attempt"] == 0:
            raise RuntimeError("boom")
        return {"ok": True, "input": input}


def _prompt_to_messages(value) -> dict[str, list[str]]:
    if hasattr(value, "to_messages"):
        messages = value.to_messages()
    else:
        messages = value.messages
    return {"messages": [message.content for message in messages]}


@pytest.mark.asyncio
async def test_make_langchain_executor_registry_exec_id_prompt_chain() -> None:
    prompt = ChatPromptTemplate.from_messages(
        [("system", "You are a helpful assistant."), ("user", "{question}")]
    )
    chain = prompt | RunnableLambda(_prompt_to_messages)
    registry = {"qa": chain}
    payload = {"exec_id": "qa", "input": {"question": "hello"}}

    engine = ActyEngine(
        executor=make_langchain_executor(registry=registry),
        config=EngineConfig(primer_workers=1, follower_workers=1),
    )
    try:
        submission = await engine.submit_group("g-prompt", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g-prompt"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is True
    assert result.output == {"messages": ["You are a helpful assistant.", "hello"]}


@pytest.mark.asyncio
async def test_wrapped_payload_preserves_outer_keys() -> None:
    runnable = SyncEchoRunnable()
    resolver = MappingExecResolver({"echo": runnable})
    recording_inner = RecordingExecutor(LangChainRunnableExecutor())
    executor = ResolverExecutor(recording_inner, resolver)

    payload = {
        "exec_id": "echo",
        "payload": {"input": "hi"},
        "meta": {"trace_id": "t-1"},
        "extra": 123,
    }

    engine = ActyEngine(
        executor=executor,
        config=EngineConfig(primer_workers=1, follower_workers=1),
    )
    try:
        submission = await engine.submit_group("g-wrapped", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g-wrapped"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is True
    assert runnable.inputs == ["hi"]
    recorded = recording_inner.payloads[0]
    assert isinstance(recorded, dict)
    assert recorded["meta"] == {"trace_id": "t-1"}
    assert recorded["extra"] == 123
    assert recorded["payload"]["input"] == "hi"
    assert recorded["payload"]["runnable"] is runnable


@pytest.mark.asyncio
async def test_exec_id_retries_preserve_exec_id() -> None:
    runnable = FlakyRunnable()
    resolver = MappingExecResolver({"flaky": runnable})
    recording_inner = RecordingExecutor(LangChainRunnableExecutor())
    executor = ResolverExecutor(recording_inner, resolver)

    retrying = AsyncRetrying(stop=stop_after_attempt(2), wait=wait_fixed(0.0))

    def retry_payload_fn(attempt: int, error: Exception, payload: dict):
        assert payload["runnable"] is runnable
        return {"input": {"attempt": attempt}}

    payload = {
        "exec_id": "flaky",
        "input": {"attempt": 0},
        "retry": retrying,
        "retry_payload_fn": retry_payload_fn,
    }

    engine = ActyEngine(
        executor=executor,
        config=EngineConfig(
            primer_workers=1,
            follower_workers=1,
            attempt_retry_policy=runnable_retry_factory(resolver=resolver),
            attempt_retry_hook=executor.retry_payload_on_retry,
        ),
    )
    try:
        submission = await engine.submit_group("g-retry", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g-retry"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is True
    assert runnable.inputs == [{"attempt": 0}, {"attempt": 1}]
    assert all(
        isinstance(recorded, dict) and recorded.get("exec_id") == "flaky"
        for recorded in recording_inner.payloads
    )


@pytest.mark.asyncio
async def test_callable_registry_exec_id_only() -> None:
    runnable = SyncEchoRunnable()

    def registry(exec_id: str):
        assert exec_id == "echo"
        return runnable

    payload = {"exec_id": "echo", "input": "hi"}
    engine = ActyEngine(
        executor=make_langchain_executor(registry=registry),
        config=EngineConfig(primer_workers=1, follower_workers=1),
    )
    try:
        submission = await engine.submit_group("g-callable", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g-callable"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is True
    assert result.output == {"echo": "hi"}
    assert runnable.inputs == ["hi"]


@pytest.mark.asyncio
async def test_callable_registry_with_job_argument() -> None:
    runnable = SyncEchoRunnable()
    captured: list[str] = []

    def registry(exec_id: str, job: Job):
        captured.append(str(job.id))
        assert exec_id == "echo"
        return runnable

    payload = {"exec_id": "echo", "input": "hi"}
    engine = ActyEngine(
        executor=make_langchain_executor(registry=registry),
        config=EngineConfig(primer_workers=1, follower_workers=1),
    )
    try:
        submission = await engine.submit_group("g-callable-job", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g-callable-job"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is True
    assert runnable.inputs == ["hi"]
    assert captured


@pytest.mark.asyncio
async def test_callable_registry_retry_preserves_exec_id() -> None:
    runnable = FlakyRunnable()

    def registry(exec_id: str):
        assert exec_id == "flaky"
        return runnable

    from acty_langchain.executor import _build_registry_resolver

    resolver = _build_registry_resolver(registry)
    recording_inner = RecordingExecutor(LangChainRunnableExecutor())
    executor = ResolverExecutor(recording_inner, resolver)
    retrying = AsyncRetrying(stop=stop_after_attempt(2), wait=wait_fixed(0.0))

    def retry_payload_fn(attempt: int, error: Exception, payload: dict):
        assert payload["runnable"] is runnable
        return {"input": {"attempt": attempt}}

    payload = {
        "exec_id": "flaky",
        "input": {"attempt": 0},
        "retry": retrying,
        "retry_payload_fn": retry_payload_fn,
    }

    engine = ActyEngine(
        executor=executor,
        config=EngineConfig(
            primer_workers=1,
            follower_workers=1,
            attempt_retry_policy=runnable_retry_factory(resolver=resolver),
            attempt_retry_hook=executor.retry_payload_on_retry,
        ),
    )
    try:
        submission = await engine.submit_group("g-callable-retry", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g-callable-retry"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is True
    assert runnable.inputs == [{"attempt": 0}, {"attempt": 1}]
    assert all(
        isinstance(recorded, dict) and recorded.get("exec_id") == "flaky"
        for recorded in recording_inner.payloads
    )
