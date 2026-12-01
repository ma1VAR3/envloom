"""Common validation gates (``docs/11`` §1) and the sandbox harness that runs task verifiers.

Core package: never imports a concrete family.
"""

from envloom.gates.common import (
    BuildGate,
    LeakScanGate,
    LicenseGate,
    NopGate,
    OracleGate,
    common_gates,
)
from envloom.gates.harness import VerifierRun, read_task_metadata, run_task_verifier, strip_timings

__all__ = [
    "BuildGate",
    "LeakScanGate",
    "LicenseGate",
    "NopGate",
    "OracleGate",
    "VerifierRun",
    "common_gates",
    "read_task_metadata",
    "run_task_verifier",
    "strip_timings",
]
