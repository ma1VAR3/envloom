"""Scripts copied into sandboxes to run a repository's test suite (never imported by envloom).

They depend only on the standard library, pytest and coverage.py, which the repository image
provides. Their results are files the host-side code in :mod:`envloom.onboarding.testrun` parses.
"""
