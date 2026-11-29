"""Tests for the Antigravity agent hooks under .agents/hooks/."""

import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENTS_DIR = REPO_ROOT / ".agents"
HOOKS_DIR = AGENTS_DIR / "hooks"


def run_hook(
    script: str, payload: Mapping[str, object], env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    path = HOOKS_DIR / script
    return subprocess.run(
        [sys.executable, str(path)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, **(env or {})},
        timeout=30,
    )


class TestHooksConfig:
    def test_hooks_json_references_existing_scripts(self):
        config = json.loads((AGENTS_DIR / "hooks.json").read_text(encoding="utf-8"))

        assert set(config) == {"guard-command", "locality-guard"}
        pre = config["guard-command"]["PreToolUse"][0]
        assert pre["matcher"] == "run_command"
        assert (AGENTS_DIR / "hooks" / "pretooluse-guard-command.py").is_file()

        post = config["locality-guard"]["PostToolUse"][0]
        assert post["matcher"] == "edit_file|write_file"
        assert len(config["locality-guard"]["PreInvocation"]) == 1
        assert (AGENTS_DIR / "hooks" / "posttooluse-locality-guard.py").is_file()


class TestPreToolUseGuardCommand:
    @staticmethod
    def run_command(command: str) -> dict[str, object]:
        result = run_hook(
            "pretooluse-guard-command.py",
            {
                "hookEventName": "PreToolUse",
                "toolCall": {
                    "id": "call-1",
                    "name": "run_command",
                    "args": {"CommandLine": command},
                },
            },
        )
        assert result.returncode == 0
        return json.loads(result.stdout)

    @pytest.mark.parametrize(
        "command",
        [
            "pip install numpy",
            "pip3 install -U numpy",
            "python -m pip install numpy",
            "uv pip install numpy",
            "cd src && pip install -e .",
            "FOO=1 pip install numpy",
            "python3.14t -m pip install numpy",
            "uv run pip install numpy",
            "uv run --frozen python -m pip install numpy",
            ".venv/bin/pip install numpy",
        ],
    )
    def test_blocks_pip_install(self, command: str):
        response = self.run_command(command)

        assert response["decision"] == "deny"
        assert "uv add" in str(response["reason"])

    @pytest.mark.parametrize(
        "command",
        [
            "git commit --no-verify -m 'x'",
            "git commit -n -m 'x'",
            "git commit -anm 'x'",
            "git -c core.editor=true commit -n -m 'x'",
            "git -C repo --no-pager commit --no-verify -m 'x'",
        ],
    )
    def test_blocks_commit_without_verification(self, command: str):
        response = self.run_command(command)

        assert response["decision"] == "deny"
        assert "pre-commit" in str(response["reason"])

    @pytest.mark.parametrize(
        "command",
        [
            "uv add numpy",
            "uv pip list",
            "pip list",
            "git commit -m 'feat(core): add -n flag docs'",
            "git commit -am 'fix: x'",
            "echo 'pip install numpy'",
            "uv run pytest -q",
            "git -c core.editor=true commit -m 'x'",
            "git -C repo log -n 3",
        ],
    )
    def test_allows_other_commands(self, command: str):
        response = self.run_command(command)

        assert response == {"decision": "allow"}

    def test_fails_open_on_malformed_input(self):
        result = run_hook("pretooluse-guard-command.py", {"toolCall": {}})

        assert result.returncode == 0
        assert json.loads(result.stdout) == {"decision": "allow"}

    def test_outputs_ascii_safe_json_under_cp1252(self):
        result = run_hook(
            "pretooluse-guard-command.py",
            {
                "hookEventName": "PreToolUse",
                "toolCall": {
                    "id": "call-1",
                    "name": "run_command",
                    "args": {"CommandLine": "pip install numpy"},
                },
            },
            env={"PYTHONIOENCODING": "cp1252"},
        )

        assert result.returncode == 0
        response = json.loads(result.stdout)
        assert response["decision"] == "deny"
        assert "uv add" in str(response["reason"])


class TestLocalityGuard:
    @staticmethod
    def temp_env(tmp_path: Path) -> dict[str, str]:
        temp_dir = str(tmp_path / "tmp")
        Path(temp_dir).mkdir(exist_ok=True)
        return {"TMPDIR": temp_dir, "TEMP": temp_dir, "TMP": temp_dir}

    @staticmethod
    def write_source(project_dir: Path, relative: str, text: str) -> Path:
        path = project_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def trigger_and_consume(
        self, path: Path, project_dir: Path, tmp_path: Path, cid: str = "conv-1"
    ) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
        env = self.temp_env(tmp_path)
        post = run_hook(
            "posttooluse-locality-guard.py",
            {
                "hookEventName": "PostToolUse",
                "conversationId": cid,
                "workspacePaths": [str(project_dir)],
                "cwd": str(project_dir),
                "toolCall": {
                    "id": "call-1",
                    "name": "write_file",
                    "args": {"Path": str(path)},
                },
            },
            env=env,
        )
        assert post.returncode == 0

        first = run_hook(
            "posttooluse-locality-guard.py",
            {"hookEventName": "PreInvocation", "conversationId": cid},
            env=env,
        )
        second = run_hook(
            "posttooluse-locality-guard.py",
            {"hookEventName": "PreInvocation", "conversationId": cid},
            env=env,
        )
        assert first.returncode == 0
        assert second.returncode == 0
        return (
            json.loads(post.stdout),
            json.loads(first.stdout),
            json.loads(second.stdout),
        )

    def test_warns_once_on_global_backward_in_library(self, tmp_path: Path):
        project = tmp_path / "repo"
        path = self.write_source(project, "src/mujou/train.py", "loss.backward()\n")

        post, first, second = self.trigger_and_consume(path, project, tmp_path)

        assert post == {}
        steps = first["injectSteps"]
        assert isinstance(steps, list)
        message = steps[0]["systemMessage"]["systemMessage"]
        assert "LOCALITY GUARD" in message
        assert "L1" in message
        assert second == {}

    @pytest.mark.parametrize(
        "relative",
        [
            "src/mujou/execution.py",
            ".agents/worktrees/wt/src/mujou/train.py",
            ".agents/worktrees/wt/src/mujou/execution.py",
            ".claude/worktrees/wt/src/mujou/train.py",
        ],
    )
    def test_warns_in_subpackages_and_worktrees(self, tmp_path: Path, relative: str):
        project = tmp_path / "repo"
        path = self.write_source(project, relative, "loss.backward()\n")

        _, first, _ = self.trigger_and_consume(path, project, tmp_path)

        assert "LOCALITY GUARD" in json.dumps(first, ensure_ascii=False)

    def test_ignores_lines_marked_as_local_autograd(self, tmp_path: Path):
        project = tmp_path / "repo"
        path = self.write_source(
            project,
            "src/mujou/layer.py",
            "energy.backward()  # mujou: local-autograd\n",
        )

        post, first, _ = self.trigger_and_consume(path, project, tmp_path)

        assert post == {}
        assert first == {}

    @pytest.mark.parametrize(
        "relative",
        [
            "tests/test_bp.py",
            ".agents/worktrees/wt/tests/test_bp.py",
            ".claude/worktrees/wt/tests/test_bp.py",
        ],
    )
    def test_ignores_files_outside_library(self, tmp_path: Path, relative: str):
        project = tmp_path / "repo"
        path = self.write_source(project, relative, "loss.backward()\n")

        post, first, _ = self.trigger_and_consume(path, project, tmp_path)

        assert post == {}
        assert first == {}

    def test_fails_open_on_malformed_input(self):
        result = run_hook(
            "posttooluse-locality-guard.py", {"hookEventName": "PostToolUse"}
        )

        assert result.returncode == 0
        assert json.loads(result.stdout) == {}

    def test_outputs_ascii_safe_json_under_cp1252(self, tmp_path: Path):
        project = tmp_path / "repo"
        path = self.write_source(project, "src/mujou/train.py", "loss.backward()\n")
        env = {**self.temp_env(tmp_path), "PYTHONIOENCODING": "cp1252"}

        post = run_hook(
            "posttooluse-locality-guard.py",
            {
                "hookEventName": "PostToolUse",
                "conversationId": "conv-cp1252",
                "workspacePaths": [str(project)],
                "cwd": str(project),
                "toolCall": {
                    "id": "call-1",
                    "name": "write_file",
                    "args": {"Path": str(path)},
                },
            },
            env=env,
        )
        pre = run_hook(
            "posttooluse-locality-guard.py",
            {"hookEventName": "PreInvocation", "conversationId": "conv-cp1252"},
            env=env,
        )

        assert post.returncode == 0
        assert pre.returncode == 0
        assert "LOCALITY GUARD" in json.dumps(json.loads(pre.stdout))
