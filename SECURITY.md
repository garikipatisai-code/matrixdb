# Security Policy

## Supported versions
- `main` and the latest tagged release.

## Network exposure and authentication
- **Default:** server binds to loopback (`127.0.0.1`) and is open for local use.
- **LAN/WAN:** start with `--api-key <key>` and require `Authorization: Bearer <key>` on every request.
- API key comparison is constant-time to reduce timing side channels.
- `/health` is exempt from auth so liveness checks work without credentials.

## Reporting a vulnerability
- Report via GitHub Issues: https://github.com/garikipatisai-code/matrixdb/issues
- Include: affected version/commit, impact, minimal reproduction, and suggested fix (if any).
- **Do not include secrets, credentials, or private data** in issues or logs.
- If a report contains sensitive details, open a minimal issue and ask for a private contact channel.

## Hardening notes
- Do not expose an unauthenticated server beyond loopback.
- Rotate keys if exposure is suspected; restart with a new `--api-key`.
- Keep build and runtime dependencies updated; verify releases from trusted sources.
