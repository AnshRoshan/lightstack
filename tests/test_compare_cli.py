"""Local file comparison through the real CLI; no model or index setup."""

import json

from typer.testing import CliRunner

from lightstack import cli
from lightstack import config as config_module
from lightstack import service as service_module


def test_cli_compare_is_json_and_never_initializes_service(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("compare must not initialize RAG services or config")

    monkeypatch.setattr(cli, "_service", forbidden)
    monkeypatch.setattr(service_module, "LightStack", forbidden)
    monkeypatch.setattr(config_module, "load_config", forbidden)
    old = tmp_path / "left.md"
    new = tmp_path / "right.md"
    old.write_bytes(b"# Policy\n[bold]Literal content[/bold]\n")
    new.write_bytes(b"# Policy\n[red]Updated[/red]\n")
    result = CliRunner().invoke(cli.app, [
        "--config", str(tmp_path / "missing.yaml"), "compare", str(old), str(new), "--json"
    ])
    assert result.exit_code == 0, result.output
    output = json.loads(result.stdout)
    assert output["identical"] is False
    assert output["textual_changes"] is True
    assert output["truncated"] is False
    assert output["counts"] == {"added": 1, "removed": 1, "hunks": 1}
    hunk = output["hunks"][0]
    assert hunk["old_lines"] == ["[bold]Literal content[/bold]"]
    assert hunk["new_lines"] == ["[red]Updated[/red]"]
    assert (hunk["old_start"], hunk["new_start"]) == (2, 2)


def test_cli_compare_has_clear_truncation_semantics(tmp_path):
    old = tmp_path / "old.txt"
    new = tmp_path / "new.txt"
    old.write_bytes(b"a" * 35000)
    new.write_bytes(b"b" * 35000)
    result = CliRunner().invoke(cli.app, ["compare", str(old), str(new)])
    assert result.exit_code == 0, result.output
    output = json.loads(result.stdout)
    assert output["truncated"] is True
    assert output["counts"] == {"added": 1, "removed": 1, "hunks": 1}
    assert output["hunks"][0]["content_omitted"] is True
    assert output["hunks"][0]["old_lines"] == output["hunks"][0]["new_lines"] == []


def test_cli_compare_failure_is_nonzero_and_not_json_success(tmp_path):
    old = tmp_path / "old.txt"
    new = tmp_path / "new.pdf"
    old.write_text("valid", encoding="utf-8")
    new.write_bytes(b"not a text comparison container")
    result = CliRunner().invoke(cli.app, ["compare", str(old), str(new)])
    assert result.exit_code == 2
    assert not result.stdout
    assert "plain UTF-8 text" in result.stderr
