"""LightStack - hybrid Agentic RAG.

Vectorless lexical index + vector RAG + GraphRAG + text-to-SQL,
unified under one tool-calling agent.

Quick start:
    from lightstack import LightStack

    svc = LightStack("lightstack.yaml")
    svc.ingest(["./docs"])
    answer = svc.query("What does the spec say about rate limits?")
"""

__version__ = "0.1.0"

__all__ = [
    "AppConfig",
    "LightStack",
    "__version__",
    "load_config",
]


def __getattr__(name: str):
    # Lazy re-exports keep `import lightstack` fast and dependency-light.
    if name == "LightStack":
        from .service import LightStack

        return LightStack
    if name in ("AppConfig", "load_config"):
        from . import config

        return getattr(config, name)
    raise AttributeError(f"module 'lightstack' has no attribute {name!r}")
