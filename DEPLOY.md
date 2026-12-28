# Local operation and deployment templates

LightStack v0.1.0 is a development baseline. GitHub workflow templates are inactive under `ci/github/`; no hosted CI or Pages deployment is enabled by this initial source.

Run the same-origin Studio locally with in-process embeddings and reranking:

```sh
uv sync --locked --extra local
# Copy config.example.yaml to lightstack.yaml and set mode: local.
uv run --no-sync lightstack serve
```

Open http://127.0.0.1:8000. Provision model resources before using the app offline. The [core-only local setup](README.md#install) uses a separate local model server instead of installing in-process model libraries. A configured bearer protects all operational endpoints. Remote or proxy use requires explicit authentication and TLS; do not expose a tokenless server through a proxy.

The static documentation site under `website/` can be opened locally. It does not connect to your document index. Review and approve deployment and hosted workflows before moving any templates into the active GitHub workflow directory.
