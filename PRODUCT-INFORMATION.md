# LightStack — product information

This repository document describes the reviewed source and intended responsible use; it is not a signed agreement, an approved deployment-specific privacy notice, or a compliance certification. Product features and processing depend on the exact build and operator configuration.

## About

LightStack is a Python local-first document and database evidence workbench (SDK, local HTTP API/CLI, Studio and an optional separately opened overview site). Retrieval can combine lexical, embedding, graph and read-only SQL evidence. Citations, confidence scores and claim checks are aids to human review, not certified facts.

## Privacy and data handling

Indexing reads selected files, extracts text and source positions, and persists local lexical/vector and optional graph derivatives. Indexed excerpts, metadata, query history, cached answers and configured trace files can reveal the same information as source documents. The CLI supports named conversation sessions and forgetting their memory; this is not deletion of the original files, indexes, traces or backups. `--no-cache` bypasses answer-cache reuse for a query; it is not an erasure request. See the [README](README.md) and [configuration](config.example.yaml). Hybrid/cloud configurations can send query, text and evidence to configured model endpoints. Explicit website crawling, configured remote databases/Neo4j and model resource provisioning may use the network. `mode: local` plus `runtime.offline: true` requires compatible local endpoints and artifacts, but does not erase existing data or certify device/network isolation. Treat keys, connection strings, indexes and reports as sensitive; distribute selectively.

## Cookies and browser storage

The overview site remembers display preference using browser local storage (see [security page](website/security.html)). Use Studio only on trusted loopback or behind explicitly configured authentication; don't expose it as a shared service by assuming browsers provide isolation. Inspect storage, cookie and network behavior for the exact installed configuration before providing an operator notice. Browser clearing is separate from deleting server/index files.

## Terms and responsible use (draft guidance)

Only index and connect material you are authorized to process; use dedicated read-only database credentials. Verify citations, access scope and freshness independently, and do not use the output as automatic medical, legal or financial advice. The operator must supervise optional external calls, set storage/retention policies and authorize sharing. This is use guidance, not new restrictions on the MIT grant.

## Software licensing and notices

The existing [MIT license](LICENSE) remains the software license. Specific source documents, fonts, model weights, drivers, database contents and provider services have separate rights and terms; inspect the selected release and dependency notices before redistribution.

## Security

Follow [SECURITY.md](SECURITY.md): direct loopback or configured bearer access, bounded read-only database tool, trusted crawl sources and deliberate model endpoint choices. Redaction, read-only queries and model refusal do not guarantee perfect data isolation; verify permissions, model behavior and backups with synthetic data before processing private records.

## Accessibility

Studio and the overview use browser interactions; don't infer WCAG conformance from markup or individual checks. Qualify keyboard navigation, focus, contrast, screen-reader source references and narrow layouts on the actual deployed build.

## Help, support and contact

For ordinary issues, use the repository issue tracker with a synthetic reproduction and version/configuration mode (no tokens, private text, index files, database URLs or trace contents). Follow [security reporting](SECURITY.md) for vulnerabilities. A deployed service needs its own approved support/privacy contact, response process and notice.

## Before real-user collection or distribution

For the exact installation, record the responsible operator and publisher, approved contact and request/escalation process, audience and jurisdiction, itemized data and purpose, access and transfers, applicable lawful basis and notices, retention and backup/deletion processes, approved third-party notices and project distribution terms as applicable. Verify actual behavior and obtain suitable legal review before publishing binding terms or collecting personal data. If no live service exists, do not invent one.

References: [GitHub repository licensing guidance](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository), [Open Source Definition](https://opensource.org/osd), and [India's DPDP Rules 2025 official Gazette (staged commencement; check applicability)](https://www.meity.gov.in/static/uploads/2025/11/53450e6e5dc0bfa85ebd78686cadad39.pdf).
