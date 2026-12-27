import json

import pytest

from citewise import cli


def test_version(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert "citewise" in capsys.readouterr().out


def test_init_writes_a_workspace_without_downloading(tmp_path, capsys):
    target = tmp_path / "kb"
    assert cli.main(["init", str(target), "--demo", "--no-pull", "--name", "Lab"]) == 0
    assert (target / "citewise.toml").exists()
    assert (target / "data" / "documents" / "citewise-guide.md").exists()
    assert (target / ".gitignore").read_text().strip() == ".citewise/"
    assert cli.main(["init", str(target)]) == 1  # refuses to overwrite


def test_status_json(workspace, capsys):
    assert cli.main(["-w", str(workspace.root), "status", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert {c["name"] for c in data["collections"]} == {"documents", "videos"}
