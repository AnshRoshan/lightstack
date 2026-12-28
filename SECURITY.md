# Security Policy

## Supported versions

| Version | Supported |
|---------|-----------|
| 0.1.x development baseline | Development |
| Other versions | Not released |

## Reporting a vulnerability

**Do not open a public issue for security vulnerabilities.**

Email **ianshroshan@gmail.com** with:

- Description and impact
- Reproduction steps or PoC
- Affected version/commit

You will receive an acknowledgment within 72 hours. Please allow up to 90 days
for a fix before public disclosure; coordinated disclosure is appreciated.

## Scope notes

LightStack is designed local-first. Areas of particular interest:

- The HTTP API direct-loopback trust boundary; configured bearer authentication applies everywhere
- Indirect prompt injection through ingested documents (see `agent/prompts.py` defenses)
- SQL tool escaping (`stores/sql_catalog.py`)
- Semantic cache key collisions across permission boundaries

## Hardening defaults

- Server binds to 127.0.0.1 unless explicitly overridden; configured bearer required for all operational requests
- Tokenless mode is for direct loopback clients only, not a reverse proxy; explicit exact CORS origins only
- Registered SQLite/PostgreSQL databases use backend-enforced read-only transactions and bounded rows; configure least-privilege dedicated database credentials
- Retrieved content is untrusted evidence; tools are restricted to the advertised scope, and unverified drafts are withheld
- Explicit crawl and cloud/hybrid model modes may use the network. Crawling is a trusted-operator operation, not a security-isolated fetch proxy. Pre-provision local model resources for offline use.
