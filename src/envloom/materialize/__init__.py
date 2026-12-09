"""Family-agnostic materialization: task-file helpers, test runs, the verifier kit and the pipeline.

``envloom.materialize.pipeline.materialize_variant`` runs a family's ``materialize`` and then the
common and family gates (``docs/11`` §1). ``verifier_kit`` is a standalone, stdlib-only module that
families copy into task directories.

Conventions of envloom-materialized Harbor tasks [DEFAULT] (relied on by the common gates):

- ``environment/app/`` is the agent's ``/app`` tree (the Dockerfile copies it);
- ``tests/verify.py`` is the verifier entry point and ``solution/solve.py`` the oracle entry point;
  both honor ``ENVLOOM_APP_DIR``, ``ENVLOOM_TESTS_DIR`` and ``ENVLOOM_LOG_DIR`` so envloom can run
  them through a :class:`~envloom.sandbox.SandboxBackend` outside Harbor;
- ``task.toml`` ``[metadata]`` carries ``repo_id``, ``family``, ``variant_id`` and ``unit_ids``.
"""
