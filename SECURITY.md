# Security Policy

## Reporting a vulnerability

Please report security issues through [GitHub private vulnerability reporting](https://github.com/geeknik/HyperTune/security/advisories/new). Include the affected version or commit, the conditions needed to trigger the issue, its impact, and a minimal reproduction. Do not include API keys, private prompts, or other sensitive data in the report.

Please do not disclose an unpatched vulnerability in a public issue. For ordinary bugs and feature requests, use [GitHub Issues](https://github.com/geeknik/HyperTune/issues).

We will review reports and coordinate a fix and disclosure when appropriate. We do not promise a response or remediation deadline.

## Supported versions

Security fixes are considered for the current `main` branch. Older releases may not receive backports.

## Bug bounty

HyperTune has no bug bounty program and does not offer payment for reports.

## Protecting your data

HyperTune sends prompts to the selected model provider and prints prompts and responses in the terminal. JSON exports include the prompt and full generated responses. The optional `Database` helper stores prompts and responses in a local SQLite file. Treat those outputs as sensitive, avoid committing them, and review each provider's data handling policy before sending confidential content.
