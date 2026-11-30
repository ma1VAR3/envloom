# Security policy

envloom builds containers from third-party repositories and runs untrusted agent-written code inside them.
Security issues matter to us.

## Reporting a vulnerability

Please **do not open a public issue**. Report privately through GitHub's
[private vulnerability reporting](https://github.com/ma1VAR3/envloom/security/advisories/new).
Include steps to reproduce, affected versions, and impact. We aim to acknowledge reports within 7 days.

## Scope

In scope: sandbox or verifier escapes, ways for agent code to influence rewards outside the intended interface
(reward hacking through the verifier), leakage of hidden tests or solutions into agent environments, secret
leakage (API keys) into task containers or exported packets, and vulnerabilities in the HTTP service.

## Supported versions

envloom is pre-alpha; only the latest release receives fixes.
