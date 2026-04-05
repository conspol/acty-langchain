"""LangChain runnable executor for acty payloads."""

from __future__ import annotations

import asyncio
import inspect
from typing import Any, Awaitable, Callable, Mapping, TYPE_CHECKING

from tenacity import AsyncRetrying, RetryCallState, stop_after_attempt

from acty_core.core.types import Job, JobResult
from acty_core.lifecycle import GroupLifecycleController

from .runnable import validate_runnable_payload

if TYPE_CHECKING:
    from acty import ExecResolver
    from acty_core.scheduler import TaggedExecutor

RetryPayloadUpdate = Mapping[str, Any] | None
RetryFactory = Callable[[Job], AsyncRetrying | Awaitable[AsyncRetrying]]
# Callable registries may accept (exec_id) or (exec_id, job).
RunnableRegistry = Mapping[str, Any] | Callable[[str], Any] | Callable[[str, Job], Any]


def _build_registry_resolver(registry: RunnableRegistry):
    """Build an ExecResolver for mapping or callable registries.

    Callable registries may accept (exec_id) or (exec_id, job).
    """
    try:
        from acty import CallableExecResolver, MappingExecResolver
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("make_langchain_executor requires acty to be installed") from exc
    if callable(registry):
        def _resolve(exec_id: str, job: Job) -> Any:
            try:
                sig = inspect.signature(registry)
            except (TypeError, ValueError):
                return registry(exec_id)
            params = list(sig.parameters.values())
            job_param = next((param for param in params if param.name == "job"), None)
            if job_param is not None:
                if job_param.kind == inspect.Parameter.POSITIONAL_ONLY:
                    return registry(exec_id, job)
                return registry(exec_id, job=job)
            has_var_positional = any(param.kind == inspect.Parameter.VAR_POSITIONAL for param in params)
            positional = [
                param
                for param in params
                if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            if has_var_positional or len(positional) >= 2:
                return registry(exec_id, job)
            return registry(exec_id)

        return CallableExecResolver(_resolve)
    return MappingExecResolver(registry)


def make_langchain_executor(
    *,
    registry: RunnableRegistry | None = None,
    resolver: "ExecResolver" | None = None,
    allow_unwrapped_retry: bool = False,
    **executor_kwargs: Any,
) -> "TaggedExecutor":
    """Return a ready-to-use LangChain executor, optionally wrapped with a resolver."""

    if resolver is not None and registry is not None:
        raise ValueError("Pass only one of resolver or registry")
    if "runnable_registry" in executor_kwargs:
        raise ValueError("Use registry/resolver with make_langchain_executor, not runnable_registry")

    base = LangChainRunnableExecutor(
        allow_unwrapped_retry=allow_unwrapped_retry,
        **executor_kwargs,
    )

    if resolver is None and registry is not None:
        resolver = _build_registry_resolver(registry)
    if resolver is None:
        return base
    try:
        from acty import ResolverExecutor
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("make_langchain_executor requires acty to be installed") from exc
    return ResolverExecutor(base, resolver)


class LangChainRunnableExecutor:
    """Execute LangChain runnables from acty job payloads."""

    handles_lifecycle = False
    supports_executor_retry = False

    def __init__(
        self,
        controller: GroupLifecycleController | None = None,
        *,
        allow_unwrapped_retry: bool = False,
    ) -> None:
        self._controller = controller
        self._allow_unwrapped_retry = allow_unwrapped_retry

    @classmethod
    def with_registry(
        cls,
        registry: RunnableRegistry,
        *,
        resolver: "ExecResolver" | None = None,
        allow_unwrapped_retry: bool = False,
        **executor_kwargs: Any,
    ) -> "TaggedExecutor":
        """Build an executor wired to a registry via make_langchain_executor."""
        return make_langchain_executor(
            registry=registry,
            resolver=resolver,
            allow_unwrapped_retry=allow_unwrapped_retry,
            **executor_kwargs,
        )

    def bind(self, controller: GroupLifecycleController) -> None:
        self._controller = controller

    async def execute(self, job: Job, *, pool: str) -> JobResult:
        call_payload = validate_runnable_payload(job.payload)
        if "runnable" not in call_payload:
            raise RuntimeError(
                "exec_id payloads require ResolverExecutor (use make_langchain_executor)"
            )
        retry = call_payload.get("retry")
        if retry is not None and not self._allow_unwrapped_retry:
            if not self.supports_executor_retry:
                message = (
                    "Payload retry requires EngineConfig.attempt_retry_policy "
                    "(use runnable_retry_factory())"
                )
                if getattr(self, "_wrapper_forwarding_required", False):
                    message = f"{message}; executor wrappers must forward supports_executor_retry"
                raise RuntimeError(message)
        output = await _invoke_runnable(call_payload)
        return JobResult(
            job_id=job.id,
            kind=job.kind,
            ok=True,
            output=_wrap_output(output),
            group_id=job.group_id,
            follower_id=job.follower_id,
        )

    async def retry_payload_on_retry(self, retry_state: RetryCallState, job: Job) -> RetryPayloadUpdate:
        """Apply retry_payload_fn to update payloads between retries."""
        return await _runnable_retry_payload_on_retry(retry_state, job.payload, job.payload)


def runnable_retry_factory(
    *,
    default_retry: AsyncRetrying | None = None,
    resolver: "ExecResolver" | None = None,
) -> RetryFactory:
    """Return a tenacity retry factory that prefers per-job payload retry.

    Returns a fresh AsyncRetrying instance per job by copying the selected retry
    object. This isolates retry state across concurrent jobs, even if the caller
    passes a shared instance.
    """

    if default_retry is None:
        default_retry = AsyncRetrying(stop=stop_after_attempt(1))
    if not isinstance(default_retry, AsyncRetrying):
        raise ValueError("default_retry must be a tenacity.AsyncRetrying instance")

    async def _factory_async(job: Job) -> AsyncRetrying:
        try:
            from acty import resolve_payload_with_exec_id
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("runnable_retry_factory resolver support requires acty to be installed") from exc

        payload = resolve_payload_with_exec_id(job.payload, resolver, job=job)
        if inspect.isawaitable(payload):
            payload = await payload
        call_payload = validate_runnable_payload(payload)
        if "runnable" not in call_payload:
            raise RuntimeError("exec_id payloads require ResolverExecutor to inject a runnable")
        retry = call_payload.get("retry") or default_retry
        if not isinstance(retry, AsyncRetrying):
            raise ValueError("retry must be a tenacity.AsyncRetrying instance")
        return retry.copy()

    def _factory(job: Job) -> AsyncRetrying:
        call_payload = validate_runnable_payload(job.payload)
        if "runnable" not in call_payload:
            raise RuntimeError("exec_id payloads require resolver in runnable_retry_factory")
        retry = call_payload.get("retry") or default_retry
        if not isinstance(retry, AsyncRetrying):
            raise ValueError("retry must be a tenacity.AsyncRetrying instance")
        return retry.copy()

    return _factory_async if resolver is not None else _factory


async def runnable_retry_payload_on_retry(retry_state: RetryCallState, job: Job) -> RetryPayloadUpdate:
    """Apply payload retry_payload_fn to update payloads between retries."""
    return await _runnable_retry_payload_on_retry(retry_state, job.payload, job.payload)


async def _runnable_retry_payload_on_retry(
    retry_state: RetryCallState,
    job_payload: Mapping[str, Any] | Any,
    call_payload: Mapping[str, Any] | Any,
) -> RetryPayloadUpdate:
    """Internal helper that allows resolving payloads separately from stored metadata."""

    outcome = retry_state.outcome
    if outcome is None or not outcome.failed:
        return None
    exc = outcome.exception()
    if exc is None or not isinstance(exc, Exception):
        return None

    call_payload_map = validate_runnable_payload(call_payload)
    retry_payload_fn = call_payload_map.get("retry_payload_fn")
    if retry_payload_fn is None:
        return None

    maybe_new = retry_payload_fn(retry_state.attempt_number, exc, call_payload_map)
    if inspect.isawaitable(maybe_new):
        maybe_new = await maybe_new
    if maybe_new is None:
        return None
    if not isinstance(maybe_new, Mapping):
        raise ValueError("retry_payload_fn must return a mapping")

    new_payload = dict(maybe_new)
    if "retry" not in new_payload and call_payload_map.get("retry") is not None:
        new_payload["retry"] = call_payload_map.get("retry")
    if "retry_payload_fn" not in new_payload and call_payload_map.get("retry_payload_fn") is not None:
        new_payload["retry_payload_fn"] = call_payload_map.get("retry_payload_fn")

    if isinstance(job_payload, Mapping) and "runnable" not in job_payload and "payload" in job_payload:
        merged = dict(job_payload)
        merged["payload"] = new_payload
        validate_runnable_payload(merged)
        return merged
    if isinstance(job_payload, Mapping) and "exec_id" in job_payload and "exec_id" not in new_payload:
        merged = dict(new_payload)
        merged["exec_id"] = job_payload["exec_id"]
        validate_runnable_payload(merged)
        return merged
    validate_runnable_payload(new_payload)
    return new_payload


async def _invoke_runnable(call_payload: Mapping[str, Any]) -> Any:
    if "runnable" not in call_payload:
        raise ValueError("Runnable payload must include 'runnable'")
    runnable = call_payload["runnable"]
    input_payload = call_payload["input"]
    config = call_payload.get("config")
    if hasattr(runnable, "ainvoke"):
        return await runnable.ainvoke(input_payload, config=config)
    if hasattr(runnable, "invoke"):
        return await asyncio.to_thread(runnable.invoke, input_payload, config=config)
    raise ValueError("Runnable does not support invoke/ainvoke")


def _wrap_output(output: Any) -> Mapping[str, Any]:
    if isinstance(output, Mapping):
        return output
    return {"output": output}
