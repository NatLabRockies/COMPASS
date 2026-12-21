"""Test Service Provider"""

import asyncio
from pathlib import Path

import pytest

from compass.services.base import Service
from compass.services.provider import RunningAsyncServices, _RunningProvider
from compass.exceptions import COMPASSNotInitializedError, COMPASSValueError


@pytest.mark.asyncio
async def test_services_provider(service_base_class):
    """Test that services provider works as expected"""

    job_order, TestService = service_base_class

    class AlwaysThreeService(TestService):
        NUMBER = 3
        LEN_SLEEP = 0.1

    class AlwaysTenService(TestService):
        NUMBER = 5

    with pytest.raises(COMPASSNotInitializedError):
        AlwaysTenService._queue()

    with pytest.raises(COMPASSValueError):
        async with RunningAsyncServices([]):
            pass

    services = [AlwaysThreeService(), AlwaysTenService()]
    async with RunningAsyncServices(services):
        a3_producers = [
            asyncio.create_task(AlwaysThreeService.call(i)) for i in range(4)
        ]
        a10_producers = [
            asyncio.create_task(AlwaysTenService.call(i)) for i in range(7)
        ]
        out = await asyncio.gather(*(a3_producers + a10_producers))

    expected_job_out = [3, 3, 3, 3, 5, 5, 5, 5, 5, 5, 5]
    expected_job_order = [
        (3, 0),
        (5, 0),
        (3, 1),
        (5, 1),
        (3, 2),
        (5, 2),
        (5, 3),
        (5, 4),
        (5, 5),
        (5, 6),
        (3, 3),
    ]
    assert out == expected_job_out, f"{out=}"
    assert job_order == expected_job_order, f"{job_order=}"


@pytest.mark.asyncio
async def test_services_provider_staggered_jobs(service_base_class):
    """Test that services provider works as expected with staggered jobs"""

    job_order, TestService = service_base_class

    class AlwaysThreeService(TestService):
        NUMBER = 3
        LEN_SLEEP = 0.1
        STAGGER = 0.1

    class AlwaysTenService(TestService):
        NUMBER = 5
        LEN_SLEEP = 0.2
        STAGGER = 0.1

    services = [AlwaysThreeService(), AlwaysTenService()]
    async with RunningAsyncServices(services):
        a3_producers = [
            asyncio.create_task(AlwaysThreeService.call(i)) for i in range(5)
        ]
        a10_producers = [
            asyncio.create_task(AlwaysTenService.call(i)) for i in range(8)
        ]
        out = await asyncio.gather(*(a3_producers + a10_producers))

    expected_job_out = [3, 3, 3, 3, 3, 5, 5, 5, 5, 5, 5, 5, 5]
    expected_job_order = [
        (3, 0),
        (5, 0),
        (3, 1),
        (5, 1),
        (3, 2),
        (5, 2),
        (5, 3),
        (5, 4),
        (3, 3),
        (3, 4),
        (5, 5),
        (5, 6),
        (5, 7),
    ]
    assert out == expected_job_out, f"{out=}"
    assert job_order == expected_job_order, f"{job_order=}"


@pytest.mark.asyncio
async def test_services_provider_no_submissions_allowed_at_start(
    service_base_class,
):
    """Test that services provider works even when service is not ready"""

    job_order, TestService = service_base_class

    class AlwaysThreeService(TestService):
        NUMBER = 3

        def __init__(self):
            super().__init__()
            self.n_requests = -1

        @property
        def can_process(self):
            self.n_requests += 1
            if self.n_requests < 10:
                return False
            return super().can_process

    services = [AlwaysThreeService()]
    async with RunningAsyncServices(services):
        a3_producers = [
            asyncio.create_task(AlwaysThreeService.call(i)) for i in range(4)
        ]
        out = await asyncio.gather(*a3_producers)

    expected_job_out = [3, 3, 3, 3]
    expected_job_order = [(3, 0), (3, 1), (3, 2), (3, 3)]
    assert out == expected_job_out, f"{out=}"
    assert job_order == expected_job_order, f"{job_order=}"


@pytest.mark.asyncio
async def test_services_provider_yields_while_rate_limited(
    service_base_class,
):
    """Test that a rate-limited service does not block the event loop"""

    __, TestService = service_base_class
    loop = asyncio.get_running_loop()
    limit_lifts_at = loop.time() + 0.5

    class RateLimitedService(TestService):
        NUMBER = 3

        @property
        def can_process(self):
            return loop.time() >= limit_lifts_at

    heartbeat_times = []

    async def heartbeat():
        while True:
            heartbeat_times.append(loop.time())
            await asyncio.sleep(0.05)

    async with RunningAsyncServices([RateLimitedService()]):
        heartbeat_task = asyncio.create_task(heartbeat())
        out = await RateLimitedService.call(0)
        heartbeat_task.cancel()

    assert out == 3
    beats_while_limited = [t for t in heartbeat_times if t < limit_lifts_at]
    assert len(beats_while_limited) >= 5, (
        f"Event loop starved while rate limited: {heartbeat_times=}"
    )


@pytest.mark.asyncio
async def test_services_provider_raises_error():
    """Test that services provider raises error if service does"""

    class BadService(Service):
        @property
        def can_process(self):
            return True

        async def process(self, *args, **kwargs):
            raise ValueError("A test error")

    services = [BadService()]
    with pytest.raises(ValueError) as exc_info:
        async with RunningAsyncServices(services):
            await BadService.call()

    assert "A test error" in str(exc_info)


@pytest.mark.asyncio
async def test_services_provider_submits_as_long_as_needed(monkeypatch):
    """Test that services provider continues to submit jobs while it can"""

    call_cache = []

    async def collect_responses(self):
        call_cache.append(len(self.jobs))
        if not self.jobs:
            return
        complete, __ = await asyncio.wait(
            self.jobs, return_when=asyncio.FIRST_COMPLETED
        )
        for job in complete:
            self.jobs.remove(job)

    monkeypatch.setattr(
        _RunningProvider,
        "collect_responses",
        collect_responses,
        raising=True,
    )

    class FastService(Service):
        @property
        def can_process(self):
            return True

        async def process(self, *args, **kwargs):
            return True

    services = [FastService()]
    async with RunningAsyncServices(services):
        producers = [
            asyncio.create_task(FastService.call()) for _ in range(10)
        ]
        out = await asyncio.gather(*producers)

    assert out == [True] * 10
    assert not call_cache


@pytest.mark.asyncio
async def test_services_provider_not_exceed_max_jobs(monkeypatch):
    """Test that services provider doesn't exceed max concurrent job count"""

    call_cache = []

    async def collect_responses(self):
        call_cache.append(len(self.jobs))
        if not self.jobs:
            return
        complete, __ = await asyncio.wait(
            self.jobs, return_when=asyncio.FIRST_COMPLETED
        )
        for job in complete:
            self.jobs.remove(job)

    monkeypatch.setattr(
        _RunningProvider,
        "collect_responses",
        collect_responses,
        raising=True,
    )

    class LimitedFastService(Service):
        MAX_CONCURRENT_JOBS = 5

        @property
        def can_process(self):
            return True

        async def process(self, *args, **kwargs):
            return True

    services = [LimitedFastService()]
    async with RunningAsyncServices(services):
        producers = [
            asyncio.create_task(LimitedFastService.call()) for _ in range(10)
        ]
        out = await asyncio.gather(*producers)

    assert out == [True] * 10
    assert call_cache == [5, 5]


@pytest.mark.asyncio
async def test_services_provider_acquire_and_release_service_resources():
    """Test that services provider doesn't exceed max concurrent job count"""

    call_cache = []

    class FastResourceService(Service):
        @property
        def can_process(self):
            return True

        async def process(self, *args, **kwargs):
            return True

        def acquire_resources(self):
            call_cache.append("acquired")

        def release_resources(self):
            call_cache.append("released")

    services = [FastResourceService()]
    assert not call_cache
    async with RunningAsyncServices(services):
        assert call_cache == ["acquired"]
        producers = [
            asyncio.create_task(FastResourceService.call()) for _ in range(10)
        ]
        out = await asyncio.gather(*producers)

    assert out == [True] * 10
    assert call_cache == ["acquired", "released"]


if __name__ == "__main__":
    pytest.main(["-q", "--show-capture=all", Path(__file__), "-rapP"])
