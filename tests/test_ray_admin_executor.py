"""The Ray admin thread outlives RayOrchestrator.shutdown().

ray.init() runs on the orchestrator's admin executor. With ray_address=None it
starts a local head whose processes Ray binds to that thread with
prctl(PR_SET_PDEATHSIG, SIGKILL) on Linux. Ending the thread on shutdown()
SIGKILLed gcs_server and raylet, and the driver aborted with "Failed to connect
to GCS within 60 seconds" in the next test.
"""

import asyncio
import subprocess
import sys
import threading
import time
from unittest.mock import AsyncMock, patch

import pytest

pytest.importorskip("ray")

from docling_jobkit.orchestrators.ray.config import RayOrchestratorConfig
from docling_jobkit.orchestrators.ray.orchestrator import RayOrchestrator


def _bare_orchestrator() -> RayOrchestrator:
    with patch.object(RayOrchestrator, "__init__", lambda self, **kw: None):
        orch = object.__new__(RayOrchestrator)
    orch.config = RayOrchestratorConfig(redis_url="redis://localhost:6379/")
    orch._pubsub_task = None
    orch._dispatcher_supervisor_task = None
    orch._ray_admin_executor = None
    orch.redis_manager = AsyncMock()
    return orch


async def test_orchestrators_share_one_admin_thread():
    first = _bare_orchestrator()
    second = _bare_orchestrator()

    first_ident: int = await first._run_ray_admin(threading.get_ident)
    second_ident: int = await second._run_ray_admin(threading.get_ident)

    assert first_ident == second_ident
    assert first._get_ray_admin_executor() is second._get_ray_admin_executor()


async def test_admin_thread_survives_shutdown():
    orch = _bare_orchestrator()
    ident_before: int = await orch._run_ray_admin(threading.get_ident)

    await orch.shutdown()
    assert orch._ray_admin_executor is None

    later = _bare_orchestrator()
    ident_after: int = await later._run_ray_admin(threading.get_ident)
    assert ident_after == ident_before
    assert any(t.ident == ident_before and t.is_alive() for t in threading.enumerate())


@pytest.mark.skipif(sys.platform != "linux", reason="PR_SET_PDEATHSIG is Linux only")
async def test_child_bound_to_admin_thread_survives_shutdown():
    """A child spawned like Ray's local head is still alive after shutdown()."""
    from ray._private.utils import set_kill_on_parent_death_linux

    orch = _bare_orchestrator()

    def spawn() -> subprocess.Popen[bytes]:
        return subprocess.Popen(
            ["sleep", "30"], preexec_fn=set_kill_on_parent_death_linux
        )

    child: subprocess.Popen[bytes] = await orch._run_ray_admin(spawn)
    try:
        await orch.shutdown()
        # Give an exiting admin thread time to end and the kernel time to deliver SIGKILL.
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and child.poll() is None:
            await asyncio.sleep(0.1)
        assert child.poll() is None, f"child died with returncode {child.returncode}"
    finally:
        child.kill()
        child.wait()
