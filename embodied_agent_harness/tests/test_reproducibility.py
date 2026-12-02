import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from embodied_agent_harness.evaluation.provenance import freeze_source, save_source_snapshot
from embodied_agent_harness.scripts import run_campaign


def test_frozen_run_imports_its_own_code_and_resolves_model_paths(tmp_path):
    run = freeze_source(tmp_path)
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import embodied_agent_harness.evaluation.evaluate as e; "
        "from embodied_agent_harness.config import load_config; "
        "print(e.__file__); print(load_config()['checkpoint'])"
    )
    output = subprocess.check_output([sys.executable, "-c", code, run["source_root"]], text=True)
    assert str(tmp_path / "frozen_package") in output
    assert run["settings"]["checkpoint"] in output
    assert Path(run["settings"]["checkpoint"]).is_absolute()
    assert freeze_source(tmp_path) == run


def test_modified_frozen_code_is_rejected_on_resume(tmp_path):
    run = freeze_source(tmp_path)
    target = Path(run["source_root"]) / "embodied_agent_harness/skills/vla_skill.py"
    target.write_text(target.read_text() + "\n# modified\n")
    with pytest.raises(ValueError, match="Frozen source"):
        freeze_source(tmp_path)


def test_changed_snapshot_cannot_be_silently_overwritten(tmp_path):
    files = save_source_snapshot(tmp_path)
    target = tmp_path / "source_snapshot" / next(iter(files))
    target.write_text("modified")
    with pytest.raises(ValueError, match="Source differs"):
        save_source_snapshot(tmp_path)


def test_campaign_uses_frozen_source_and_checks_the_requested_range(tmp_path, monkeypatch):
    workers, checks = [], []

    def launch(command, **kwargs):
        workers.append((command, kwargs["env"]))
        return SimpleNamespace(pid=1, poll=lambda: 0)

    monkeypatch.setattr(run_campaign.subprocess, "Popen", launch)
    monkeypatch.setattr(run_campaign.subprocess, "run", lambda command, **kwargs: checks.append(command))
    monkeypatch.setattr(sys, "argv", ["run_campaign", "--tasks", "PrepareCoffee", "--methods", "direct",
                                      "--episodes", "2", "--seed-start", "42", "--output", str(tmp_path)])
    run_campaign.main()
    command, env = workers[0]
    assert env["RUA_SOURCE_ROOT"] == str(tmp_path / "frozen_package")
    assert command[command.index("--config") + 1] == str(tmp_path / "config_frozen.yaml")
    assert "embodied_agent_harness.scripts.verify_results" in checks[0]
    assert checks[0][-2:] == ["--methods", "direct"]
    assert checks[0][checks[0].index("--seed-start") + 1] == "42"
    assert json.loads((tmp_path / "campaign.json").read_text())["tasks"] == ["PrepareCoffee"]


def test_campaign_worker_failure_skips_result_verification(tmp_path, monkeypatch):
    monkeypatch.setattr(run_campaign.subprocess, "Popen",
                        lambda *args, **kwargs: SimpleNamespace(pid=1, poll=lambda: 1))
    monkeypatch.setattr(run_campaign.subprocess, "run", lambda *args, **kwargs: pytest.fail("Unexpected verification"))
    monkeypatch.setattr(sys, "argv", ["run_campaign", "--tasks", "PrepareCoffee", "--output", str(tmp_path)])
    with pytest.raises(SystemExit, match="failures"):
        run_campaign.main()
