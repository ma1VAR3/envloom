"""Private helpers shared by the ``testwrite`` and ``reconstruct`` families.

Nothing here is public API. Parts of it (Harbor task writing, the sandboxed pytest runner, local
verifier runs) overlap with the shared materialize pipeline and verifier kit; they are expected to
be merged into those packages once they exist.
"""
