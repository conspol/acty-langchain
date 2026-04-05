import asyncio

import pytest
from tenacity import AsyncRetrying, stop_after_attempt, wait_fixed

from acty import ActyEngine, EngineConfig
from acty_core.lifecycle import PrimerFailurePolicy
from acty_langchain import (
    LangChainRunnableExecutor,
    make_langchain_executor,
    runnable_retry_factory,
    runnable_retry_payload_on_retry,
)


class FlakyRunnable:
    def __init__(self) -> None:
        self.inputs: list[dict[str, int]] = []

    async def ainvoke(self, input, config=None):
        self.inputs.append(input)
        if input["attempt"] == 0:
            raise RuntimeError("boom")
        return {"ok": True, "input": input}


class SyncRunnable:
    def __init__(self) -> None:
        self.inputs: list[str] = []

    def invoke(self, input, config=None):
        self.inputs.append(input)
        return {"echo": input}


class AlwaysFailRunnable:
    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, input, config=None):
        self.calls += 1
        raise RuntimeError("boom")


def make_payload(
    runnable,
    input,
    *,
    config=None,
    retry=None,
    retry_payload_fn=None,
):
    payload = {"runnable": runnable, "input": input}
    if config is not None:
        payload["config"] = config
    if retry is not None:
        payload["retry"] = retry
    if retry_payload_fn is not None:
        payload["retry_payload_fn"] = retry_payload_fn
    return payload


class RecordingLangChainExecutor:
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

    async def execute(self, job, *, pool: str):
        payload = job.payload
        if isinstance(payload, dict):
            self.payloads.append(dict(payload))
        else:
            self.payloads.append(payload)
        return await self._inner.execute(job, pool=pool)


class WrappedExecutor:
    def __init__(self, wrapped) -> None:
        self.wrapped = wrapped
        self._supports_executor_retry = False

    @property
    def supports_executor_retry(self) -> bool:
        try:
            return bool(getattr(self.wrapped, "supports_executor_retry"))
        except Exception:
            return self._supports_executor_retry

    @supports_executor_retry.setter
    def supports_executor_retry(self, value: bool) -> None:
        self._supports_executor_retry = bool(value)
        try:
            setattr(self.wrapped, "supports_executor_retry", value)
        except Exception:
            return

    def bind(self, controller) -> None:
        if hasattr(self.wrapped, "bind"):
            self.wrapped.bind(controller)

    async def execute(self, job, *, pool: str):
        return await self.wrapped.execute(job, pool=pool)


class InnerAttrWrapper:
    def __init__(self, inner) -> None:
        self._inner = inner

    def bind(self, controller) -> None:
        if hasattr(self._inner, "bind"):
            self._inner.bind(controller)

    async def execute(self, job, *, pool: str):
        return await self._inner.execute(job, pool=pool)


class ExecutorAttrWrapper:
    def __init__(self, executor) -> None:
        self._executor = executor

    def bind(self, controller) -> None:
        if hasattr(self._executor, "bind"):
            self._executor.bind(controller)

    async def execute(self, job, *, pool: str):
        return await self._executor.execute(job, pool=pool)


class PublicInnerWrapper:
    def __init__(self, inner) -> None:
        self.inner = inner

    def bind(self, controller) -> None:
        if hasattr(self.inner, "bind"):
            self.inner.bind(controller)

    async def execute(self, job, *, pool: str):
        return await self.inner.execute(job, pool=pool)


class ExecutorPropertyWrapper:
    def __init__(self, inner) -> None:
        self.executor = inner

    def bind(self, controller) -> None:
        if hasattr(self.executor, "bind"):
            self.executor.bind(controller)

    async def execute(self, job, *, pool: str):
        return await self.executor.execute(job, pool=pool)


class SideEffectSentinel:
    def __init__(self) -> None:
        self.supports_executor_retry_set = False

    def __setattr__(self, name: str, value: object) -> None:
        if name == "supports_executor_retry":
            object.__setattr__(self, "supports_executor_retry_set", True)
        object.__setattr__(self, name, value)


class SideEffectPropertyWrapper:
    def __init__(self, inner, sentinel: SideEffectSentinel) -> None:
        self._inner = inner
        self._sentinel = sentinel
        self.accesses = 0

    @property
    def executor(self) -> SideEffectSentinel:
        self.accesses += 1
        return self._sentinel

    def bind(self, controller) -> None:
        if hasattr(self._inner, "bind"):
            self._inner.bind(controller)

    async def execute(self, job, *, pool: str):
        return await self._inner.execute(job, pool=pool)


class OpaqueWrapper:
    def __init__(self, wrapped) -> None:
        self.wrapped = wrapped
        try:
            setattr(self.wrapped, "_wrapper_forwarding_required", True)
        except Exception:
            pass

    def bind(self, controller) -> None:
        if hasattr(self.wrapped, "bind"):
            self.wrapped.bind(controller)

    async def execute(self, job, *, pool: str):
        return await self.wrapped.execute(job, pool=pool)


@pytest.mark.asyncio
async def test_executor_retries_and_updates_payload() -> None:
    runnable = FlakyRunnable()
    retrying = AsyncRetrying(stop=stop_after_attempt(2), wait=wait_fixed(0.0))

    def retry_payload_fn(attempt: int, error: Exception, previous: dict):
        return make_payload(
            previous["runnable"],
            {"attempt": attempt},
            config=previous.get("config"),
        )

    payload = make_payload(
        runnable,
        {"attempt": 0},
        retry=retrying,
        retry_payload_fn=retry_payload_fn,
    )

    engine = ActyEngine(
        executor=LangChainRunnableExecutor(),
        config=EngineConfig(
            primer_workers=1,
            follower_workers=1,
            attempt_retry_policy=runnable_retry_factory(),
            attempt_retry_hook=runnable_retry_payload_on_retry,
        ),
    )
    try:
        submission = await engine.submit_group("g1", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g1"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is True
    assert runnable.inputs == [{"attempt": 0}, {"attempt": 1}]


@pytest.mark.asyncio
async def test_retry_payload_preserves_wrapped_metadata() -> None:
    runnable = FlakyRunnable()
    retrying = AsyncRetrying(stop=stop_after_attempt(2), wait=wait_fixed(0.0))

    def retry_payload_fn(attempt: int, error: Exception, previous: dict):
        return make_payload(
            previous["runnable"],
            {"attempt": attempt},
            config=previous.get("config"),
        )

    payload = {
        "exec_id": "exec-1",
        "payload": make_payload(
            runnable,
            {"attempt": 0},
            retry=retrying,
            retry_payload_fn=retry_payload_fn,
        ),
    }

    recording_executor = RecordingLangChainExecutor(LangChainRunnableExecutor())
    engine = ActyEngine(
        executor=recording_executor,
        config=EngineConfig(
            primer_workers=1,
            follower_workers=1,
            attempt_retry_policy=runnable_retry_factory(),
            attempt_retry_hook=runnable_retry_payload_on_retry,
        ),
    )
    try:
        submission = await engine.submit_group("g-wrap", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g-wrap"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is True
    assert runnable.inputs == [{"attempt": 0}, {"attempt": 1}]
    assert all(
        isinstance(recorded, dict) and recorded.get("exec_id") == "exec-1"
        for recorded in recording_executor.payloads
    )


@pytest.mark.asyncio
async def test_executor_resolves_exec_id_from_registry() -> None:
    runnable = SyncRunnable()
    payload = {"exec_id": "chat", "input": "hi"}

    engine = ActyEngine(
        executor=make_langchain_executor(registry={"chat": runnable}),
        config=EngineConfig(primer_workers=1, follower_workers=1),
    )
    try:
        submission = await engine.submit_group("g-registry", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g-registry"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is True
    assert result.output == {"echo": "hi"}
    assert runnable.inputs == ["hi"]


@pytest.mark.asyncio
async def test_executor_resolves_exec_id_from_registry_wrapped_payload() -> None:
    runnable = SyncRunnable()
    payload = {"exec_id": "chat", "payload": {"input": "hi"}}

    engine = ActyEngine(
        executor=make_langchain_executor(registry={"chat": runnable}),
        config=EngineConfig(primer_workers=1, follower_workers=1),
    )
    try:
        submission = await engine.submit_group("g-registry-wrapped", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g-registry-wrapped"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is True
    assert result.output == {"echo": "hi"}
    assert runnable.inputs == ["hi"]


@pytest.mark.asyncio
async def test_executor_exec_id_missing_in_registry_returns_error() -> None:
    payload = {"exec_id": "missing", "input": "hi"}

    engine = ActyEngine(
        executor=make_langchain_executor(registry={"chat": SyncRunnable()}),
        config=EngineConfig(primer_workers=1, follower_workers=1),
    )
    try:
        submission = await engine.submit_group("g-missing", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g-missing"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is False
    assert result.error is not None
    assert "exec_id" in result.error


@pytest.mark.asyncio
async def test_retry_payload_preserves_exec_id_for_registry_payload() -> None:
    runnable = FlakyRunnable()
    retrying = AsyncRetrying(stop=stop_after_attempt(2), wait=wait_fixed(0.0))
    registry = {"exec-1": runnable}

    from acty import MappingExecResolver
    resolver = MappingExecResolver(registry)

    def retry_payload_fn(attempt: int, error: Exception, previous: dict):
        return make_payload(
            previous["runnable"],
            {"attempt": attempt},
            config=previous.get("config"),
        )

    payload = {
        "exec_id": "exec-1",
        "input": {"attempt": 0},
        "retry": retrying,
        "retry_payload_fn": retry_payload_fn,
    }

    inner_executor = make_langchain_executor(resolver=resolver)
    recording_executor = RecordingLangChainExecutor(inner_executor)
    engine = ActyEngine(
        executor=recording_executor,
        config=EngineConfig(
            primer_workers=1,
            follower_workers=1,
            attempt_retry_policy=runnable_retry_factory(resolver=resolver),
            attempt_retry_hook=inner_executor.retry_payload_on_retry,
        ),
    )
    try:
        submission = await engine.submit_group("g-registry-retry", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g-registry-retry"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is True
    assert runnable.inputs == [{"attempt": 0}, {"attempt": 1}]
    assert all(
        isinstance(recorded, dict) and recorded.get("exec_id") == "exec-1"
        for recorded in recording_executor.payloads
    )

@pytest.mark.asyncio
async def test_executor_supports_sync_invoke() -> None:
    runnable = SyncRunnable()
    payload = make_payload(runnable, "hi")

    engine = ActyEngine(
        executor=LangChainRunnableExecutor(),
        config=EngineConfig(
            primer_workers=1,
            follower_workers=1,
            attempt_retry_policy=runnable_retry_factory(),
            attempt_retry_hook=runnable_retry_payload_on_retry,
        ),
    )
    try:
        submission = await engine.submit_group("g2", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g2"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is True
    assert result.output == {"echo": "hi"}
    assert runnable.inputs == ["hi"]


@pytest.mark.asyncio
async def test_executor_does_not_duplicate_lifecycle_calls() -> None:
    runnable = FlakyRunnable()
    retrying = AsyncRetrying(stop=stop_after_attempt(2), wait=wait_fixed(0.0))

    def retry_payload_fn(attempt: int, error: Exception, previous: dict):
        return make_payload(
            previous["runnable"],
            {"attempt": attempt},
            config=previous.get("config"),
        )

    payload = make_payload(
        runnable,
        {"attempt": 0},
        retry=retrying,
        retry_payload_fn=retry_payload_fn,
    )

    engine = ActyEngine(
        executor=LangChainRunnableExecutor(),
        config=EngineConfig(
            primer_workers=1,
            follower_workers=1,
            attempt_retry_policy=runnable_retry_factory(),
            attempt_retry_hook=runnable_retry_payload_on_retry,
        ),
    )
    counts = {"started": 0, "done": 0, "failed": 0}
    controller = engine._controller
    original_started = controller.mark_primer_started
    original_done = controller.mark_primer_done
    original_failed = controller.mark_primer_failed

    async def wrapped_started(*args, **kwargs):
        counts["started"] += 1
        return await original_started(*args, **kwargs)

    async def wrapped_done(*args, **kwargs):
        counts["done"] += 1
        return await original_done(*args, **kwargs)

    async def wrapped_failed(*args, **kwargs):
        counts["failed"] += 1
        return await original_failed(*args, **kwargs)

    controller.mark_primer_started = wrapped_started  # type: ignore[assignment]
    controller.mark_primer_done = wrapped_done  # type: ignore[assignment]
    controller.mark_primer_failed = wrapped_failed  # type: ignore[assignment]

    try:
        submission = await engine.submit_group("g3", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g3"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is True
    assert counts == {"started": 1, "done": 1, "failed": 0}


@pytest.mark.asyncio
async def test_core_retry_callback_receives_tenacity_meta() -> None:
    runnable = AlwaysFailRunnable()
    retrying = AsyncRetrying(stop=stop_after_attempt(2), wait=wait_fixed(0.0))
    payload = make_payload(runnable, {"attempt": 0}, retry=retrying)

    seen_meta: list[dict] = []

    async def on_retry(group_id, attempt, error, payload, meta):
        seen_meta.append(dict(meta or {}))
        return None

    engine = ActyEngine(
        executor=LangChainRunnableExecutor(),
        config=EngineConfig(
            primer_workers=1,
            follower_workers=1,
            attempt_retry_policy=runnable_retry_factory(),
            attempt_retry_hook=runnable_retry_payload_on_retry,
            primer_failure_policy=PrimerFailurePolicy.RETRY,
            primer_retry_callback=on_retry,
        ),
    )
    try:
        submission = await engine.submit_group("g4", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g4"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is False
    assert runnable.calls == 2
    assert seen_meta
    assert seen_meta[0].get("tenacity_attempts") == 2
    assert "tenacity_last_error" in seen_meta[0]


@pytest.mark.asyncio
async def test_retry_without_attempt_retry_policy_fails_result() -> None:
    runnable = SyncRunnable()
    retrying = AsyncRetrying(stop=stop_after_attempt(2), wait=wait_fixed(0.0))
    payload = make_payload(runnable=runnable, input="hi", retry=retrying)

    engine = ActyEngine(
        executor=LangChainRunnableExecutor(),
        config=EngineConfig(primer_workers=1, follower_workers=1),
    )
    try:
        submission = await engine.submit_group("g-no-retry", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g-no-retry"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is False
    assert result.error is not None
    assert "attempt_retry_policy" in result.error
    assert "supports_executor_retry" not in result.error


@pytest.mark.asyncio
async def test_retry_without_attempt_retry_policy_allows_unwrapped_bypass() -> None:
    runnable = SyncRunnable()
    retrying = AsyncRetrying(stop=stop_after_attempt(2), wait=wait_fixed(0.0))
    payload = make_payload(runnable=runnable, input="hi", retry=retrying)

    engine = ActyEngine(
        executor=LangChainRunnableExecutor(allow_unwrapped_retry=True),
        config=EngineConfig(primer_workers=1, follower_workers=1),
    )
    try:
        submission = await engine.submit_group("g-bypass", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g-bypass"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is True
    assert result.output == {"echo": "hi"}
    assert runnable.inputs == ["hi"]


@pytest.mark.asyncio
async def test_retry_guard_allows_wrapped_executor_with_attempt_retry_policy() -> None:
    runnable = SyncRunnable()
    retrying = AsyncRetrying(stop=stop_after_attempt(2), wait=wait_fixed(0.0))
    payload = make_payload(runnable=runnable, input="hi", retry=retrying)

    engine = ActyEngine(
        executor=WrappedExecutor(LangChainRunnableExecutor()),
        config=EngineConfig(
            primer_workers=1,
            follower_workers=1,
            attempt_retry_policy=runnable_retry_factory(),
            attempt_retry_hook=runnable_retry_payload_on_retry,
        ),
    )
    try:
        submission = await engine.submit_group("g-wrapper", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g-wrapper"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is True


@pytest.mark.asyncio
async def test_retry_guard_allows_inner_attr_wrapper_without_forwarding() -> None:
    runnable = SyncRunnable()
    retrying = AsyncRetrying(stop=stop_after_attempt(2), wait=wait_fixed(0.0))
    payload = make_payload(runnable=runnable, input="hi", retry=retrying)

    engine = ActyEngine(
        executor=InnerAttrWrapper(LangChainRunnableExecutor()),
        config=EngineConfig(
            primer_workers=1,
            follower_workers=1,
            attempt_retry_policy=runnable_retry_factory(),
            attempt_retry_hook=runnable_retry_payload_on_retry,
        ),
    )
    try:
        submission = await engine.submit_group("g-inner-wrapper", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g-inner-wrapper"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is True


@pytest.mark.asyncio
async def test_retry_guard_allows_executor_attr_wrapper_without_forwarding() -> None:
    runnable = SyncRunnable()
    retrying = AsyncRetrying(stop=stop_after_attempt(2), wait=wait_fixed(0.0))
    payload = make_payload(runnable=runnable, input="hi", retry=retrying)

    engine = ActyEngine(
        executor=ExecutorAttrWrapper(LangChainRunnableExecutor()),
        config=EngineConfig(
            primer_workers=1,
            follower_workers=1,
            attempt_retry_policy=runnable_retry_factory(),
            attempt_retry_hook=runnable_retry_payload_on_retry,
        ),
    )
    try:
        submission = await engine.submit_group("g-executor-wrapper", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g-executor-wrapper"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is True


@pytest.mark.asyncio
async def test_retry_guard_allows_inner_property_wrapper_without_forwarding() -> None:
    runnable = SyncRunnable()
    retrying = AsyncRetrying(stop=stop_after_attempt(2), wait=wait_fixed(0.0))
    payload = make_payload(runnable=runnable, input="hi", retry=retrying)

    engine = ActyEngine(
        executor=PublicInnerWrapper(LangChainRunnableExecutor()),
        config=EngineConfig(
            primer_workers=1,
            follower_workers=1,
            attempt_retry_policy=runnable_retry_factory(),
            attempt_retry_hook=runnable_retry_payload_on_retry,
        ),
    )
    try:
        submission = await engine.submit_group("g-inner-prop-wrapper", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g-inner-prop-wrapper"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is True


@pytest.mark.asyncio
async def test_retry_guard_allows_executor_property_wrapper_without_forwarding() -> None:
    runnable = SyncRunnable()
    retrying = AsyncRetrying(stop=stop_after_attempt(2), wait=wait_fixed(0.0))
    payload = make_payload(runnable=runnable, input="hi", retry=retrying)

    engine = ActyEngine(
        executor=ExecutorPropertyWrapper(LangChainRunnableExecutor()),
        config=EngineConfig(
            primer_workers=1,
            follower_workers=1,
            attempt_retry_policy=runnable_retry_factory(),
            attempt_retry_hook=runnable_retry_payload_on_retry,
        ),
    )
    try:
        submission = await engine.submit_group("g-executor-prop-wrapper", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g-executor-prop-wrapper"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is True


@pytest.mark.asyncio
async def test_retry_guard_does_not_mutate_side_effect_property() -> None:
    runnable = SyncRunnable()
    retrying = AsyncRetrying(stop=stop_after_attempt(2), wait=wait_fixed(0.0))
    payload = make_payload(runnable=runnable, input="hi", retry=retrying)
    sentinel = SideEffectSentinel()
    wrapper = SideEffectPropertyWrapper(LangChainRunnableExecutor(), sentinel)

    engine = ActyEngine(
        executor=wrapper,
        config=EngineConfig(
            primer_workers=1,
            follower_workers=1,
            attempt_retry_policy=runnable_retry_factory(),
            attempt_retry_hook=runnable_retry_payload_on_retry,
        ),
    )
    try:
        submission = await engine.submit_group("g-side-effect-wrapper", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g-side-effect-wrapper"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is True
    assert wrapper.accesses >= 1
    assert sentinel.supports_executor_retry_set is False
    assert "supports_executor_retry" not in sentinel.__dict__


@pytest.mark.asyncio
async def test_retry_guard_errors_when_wrapper_does_not_forward_supports_executor_retry() -> None:
    runnable = SyncRunnable()
    retrying = AsyncRetrying(stop=stop_after_attempt(2), wait=wait_fixed(0.0))
    payload = make_payload(runnable=runnable, input="hi", retry=retrying)

    engine = ActyEngine(
        executor=OpaqueWrapper(LangChainRunnableExecutor()),
        config=EngineConfig(
            primer_workers=1,
            follower_workers=1,
            attempt_retry_policy=runnable_retry_factory(),
            attempt_retry_hook=runnable_retry_payload_on_retry,
        ),
    )
    try:
        submission = await engine.submit_group("g-opaque-wrapper", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=5.0)
        await asyncio.wait_for(engine._controller.wait_group_done("g-opaque-wrapper"), timeout=5.0)
    finally:
        await engine.close()

    assert result.ok is False
    assert result.error is not None
    assert "attempt_retry_policy" in result.error
    assert "supports_executor_retry" in result.error
