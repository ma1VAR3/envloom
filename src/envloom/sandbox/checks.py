"""Self-tests every sandbox backend must pass (``docs/17`` §2).

:func:`check_network_isolation` starts a sandbox with ``network=False`` and tries outbound
connections (TCP to public IPs and a DNS lookup) from inside it. Verifiers and onboarding runs rely
on that isolation (D-15, ``docs/11`` §2), so a backend that fails it must not be used for them.
"""

import time

from envloom.errors import SandboxInfraError
from envloom.sandbox.base import ImageRef, SandboxBackend, SandboxSpec
from envloom.schemas.task import GateResult

__all__ = ["NETWORK_PROBE", "check_network_isolation"]

#: Python probe run inside the sandbox; prints ``ISOLATED`` when every attempt fails.
NETWORK_PROBE = """
import socket
reached = []
for host, port in (("1.1.1.1", 53), ("8.8.8.8", 53), ("1.1.1.1", 443)):
    try:
        socket.create_connection((host, port), timeout=3).close()
        reached.append(f"{host}:{port}")
    except OSError:
        pass
try:
    socket.getaddrinfo("example.com", 443)
    reached.append("dns")
except OSError:
    pass
print("REACHED " + ",".join(reached) if reached else "ISOLATED")
"""


def check_network_isolation(backend: SandboxBackend, image: ImageRef) -> GateResult:
    """Verify that a ``network=False`` sandbox of ``image`` cannot reach the network.

    The image must provide ``python``. ``details_ref`` carries a short explanation on failure.
    """
    started = time.monotonic()
    name = f"network_isolation:{backend.name}"
    try:
        with backend.start(SandboxSpec(image=image, network=False, max_lifetime_s=300)) as box:
            result = box.exec(["python", "-c", NETWORK_PROBE], timeout_s=60)
    except SandboxInfraError as exc:
        return GateResult(
            name=name,
            passed=False,
            details_ref=f"sandbox failed to start: {exc}"[:500],
            duration_s=time.monotonic() - started,
        )
    output = result.stdout.strip()
    passed = result.exit_code == 0 and output.endswith("ISOLATED")
    detail = None if passed else (output or result.stderr.strip() or "probe failed")[-500:]
    return GateResult(
        name=name, passed=passed, details_ref=detail, duration_s=time.monotonic() - started
    )
