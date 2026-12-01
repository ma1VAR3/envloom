"""Start throwaway service containers for ``docker``-marked tests (MinIO, PostgreSQL).

Containers bind to a random localhost port, are labelled ``envloom-test`` and are always removed.
"""

import shutil
import subprocess
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import pytest


def _docker(*args: str, timeout: float = 300) -> str:
    proc = subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=timeout, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(f"docker {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


@contextmanager
def service_container(
    image: str,
    port: int,
    *,
    env: dict[str, str] | None = None,
    command: list[str] | None = None,
    ready: Callable[[int], bool],
    timeout_s: float = 90,
) -> Iterator[int]:
    """Run ``image`` and yield the host port mapped to ``port`` once ``ready(host_port)``."""
    if shutil.which("docker") is None:
        pytest.skip("docker CLI not available")
    name = f"envloom-test-{uuid.uuid4().hex[:10]}"
    args = [
        "run",
        "-d",
        "--rm",
        "--name",
        name,
        "--label",
        "envloom-test",
        "-p",
        f"127.0.0.1::{port}",
    ]
    for key, value in sorted((env or {}).items()):
        args += ["-e", f"{key}={value}"]
    _docker(*args, image, *(command or []))
    try:
        host_port = int(_docker("port", name, f"{port}/tcp").splitlines()[0].rsplit(":", 1)[1])
        deadline = time.monotonic() + timeout_s
        while not ready(host_port):
            if time.monotonic() > deadline:
                raise RuntimeError(f"{image} did not become ready in {timeout_s}s")
            time.sleep(0.5)
        yield host_port
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=60, check=False)
