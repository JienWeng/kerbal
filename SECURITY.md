# Security Policy

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities.

Instead, report security issues privately using GitHub Security Advisories on `JienWeng/kerbal` (under **Security → Report a vulnerability**). Include a concise description, reproduction steps, and potential impact.

## Checkpoint & Data Integrity Notes

- Always keep `.bitbin` SHA-256 verification enabled (`verify=True`, the default) when loading untrusted checkpoints.
- `torch.load` with `weights_only=False` is used for local training resume checkpoints containing optimizer/scheduler/RNG state; only load `.pt` checkpoints from sources you trust.
