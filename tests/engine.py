"""Running a campaign in a test: an AsyncFlow engine for the length of one run."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from typing import Any

from radical.asyncflow import WorkflowEngine
from rhapsody.backends.execution.concurrent import ConcurrentExecutionBackend

from aucam import CampaignManager, CampaignOutcome, CampaignSpec


@contextlib.asynccontextmanager
async def engine(*backend_names: str) -> AsyncIterator[WorkflowEngine]:
    """An engine with one local backend per name (default: one, "concurrent")."""
    backends = [
        await ConcurrentExecutionBackend(name=name) for name in backend_names or ("concurrent",)
    ]
    flow = await WorkflowEngine.create(backend=backends)
    try:
        yield flow
    finally:
        await flow.shutdown()


async def run_campaign(spec: CampaignSpec, **manager_kw: Any) -> CampaignOutcome:
    async with engine() as flow:
        return await CampaignManager(flow, **manager_kw).run(spec)
