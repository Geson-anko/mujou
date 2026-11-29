#!/usr/bin/env python3
"""PostToolUse + PreInvocation hook: warn on global backprop in ``src/mujou/``.

Targets ``.py`` files under ``src/mujou/`` (including worktrees under
``.agents/worktrees/<name>/src/mujou/`` and ``.claude/worktrees/<name>/src/mujou/``).

mujou computes per node (synchronous inside a node, asynchronous messages between
nodes) and forbids cross-node backpropagation in ``src/mujou/``. Node-local
autograd is allowed, so edits are never blocked; instead, PostToolUse records a
warning keyed by ``conversationId`` and the next PreInvocation injects it once as
a ``systemMessage``.

Lines annotated with ``# mujou: local-autograd`` are exempt. Always fails open
(exit 0, valid JSON on stdout). Uses the stdlib only.
"""

import json
import re
import sys
import tempfile
from pathlib import Path

_PATTERNS = [
    (re.compile(r"\.backward\s*\("), "`.backward()`"),
    (re.compile(r"\bautograd\.grad\s*\("), "`torch.autograd.grad()`"),
    (re.compile(r"\bautograd\.backward\s*\("), "`torch.autograd.backward()`"),
    (re.compile(r"\bretain_graph\s*=\s*True"), "`retain_graph=True`"),
    (re.compile(r"\bjax\.(grad|value_and_grad|vjp)\s*\("), "JAX global gradient"),
]
_ALLOW_MARKER = "# mujou: local-autograd"
_WORKTREE_ROOTS = {(".agents", "worktrees"), (".claude", "worktrees")}


def _is_library_source(path: Path, project_dir: Path) -> bool:
    try:
        parts = path.resolve().relative_to(project_dir.resolve()).parts
    except ValueError:
        return False
    if parts[:2] in _WORKTREE_ROOTS:
        parts = parts[3:]
    return parts[:2] == ("src", "mujou") and path.suffix == ".py"


def _find_hits(text: str) -> list[str]:
    hits: list[str] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if _ALLOW_MARKER in line:
            continue
        for pattern, label in _PATTERNS:
            if pattern.search(line):
                hits.append(f"  L{number}: {label}: {line.strip()}")
    return hits


def _pending_file(conversation_id: str) -> Path:
    safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", conversation_id)
    return Path(tempfile.gettempdir()) / "mujou-locality-guard" / f"{safe_id}.txt"


def _project_roots(data: dict[str, object]) -> list[Path]:
    roots: list[Path] = []
    workspace_paths = data.get("workspacePaths")
    if isinstance(workspace_paths, list):
        for entry in workspace_paths:
            if isinstance(entry, str) and entry:
                roots.append(Path(entry))
    cwd = data.get("cwd")
    if isinstance(cwd, str) and cwd:
        roots.append(Path(cwd))
    return roots or [Path(".")]


def _handle_post_tool_use(data: dict[str, object]) -> dict[str, object]:
    tool_call = data.get("toolCall")
    if not isinstance(tool_call, dict):
        return {}
    args = tool_call.get("args")
    if not isinstance(args, dict):
        return {}
    raw_path = args.get("Path")
    conversation_id = data.get("conversationId")
    if not isinstance(raw_path, str) or not isinstance(conversation_id, str):
        return {}
    if not raw_path or not conversation_id:
        return {}

    path = Path(raw_path)
    if not any(_is_library_source(path, root) for root in _project_roots(data)):
        return {}

    hits = _find_hits(path.read_text(encoding="utf-8"))
    if not hits:
        return {}

    warning = "\n".join(
        [
            f"[LOCALITY GUARD] {path} にグローバル勾配計算に見える箇所がある。",
            *hits,
            "- mujou はノード間を非同期のメッセージでつなぎ、ノードをまたぐ勾配計算を持ち込まない（skill `locality-and-async`）",
            "- ノードをまたいで計算グラフが繋がっていないか確認せよ（入力側の活動は detach されているか）",
            f"- ノード内に閉じた勾配（ローカルエネルギーやノード内 BP）として意図的に使うなら、その行に `{_ALLOW_MARKER}` を付けて理由をコメントせよ",
        ]
    )
    pending = _pending_file(conversation_id)
    pending.parent.mkdir(parents=True, exist_ok=True)
    with pending.open("a", encoding="utf-8") as handle:
        if pending.stat().st_size > 0:
            handle.write("\n\n")
        handle.write(warning)
    return {}


def _handle_pre_invocation(data: dict[str, object]) -> dict[str, object]:
    conversation_id = data.get("conversationId")
    if not isinstance(conversation_id, str) or not conversation_id:
        return {}
    pending = _pending_file(conversation_id)
    if not pending.is_file():
        return {}
    text = pending.read_text(encoding="utf-8")
    pending.unlink(missing_ok=True)
    if not text.strip():
        return {}
    return {"injectSteps": [{"systemMessage": {"systemMessage": text}}]}


def main() -> int:
    output: dict[str, object] = {}
    try:
        data = json.loads(sys.stdin.buffer.read().decode("utf-8"))
        if isinstance(data, dict):
            event = data.get("hookEventName")
            if event == "PostToolUse":
                output = _handle_post_tool_use(data)
            elif event == "PreInvocation":
                output = _handle_pre_invocation(data)
    except Exception:
        output = {}

    print(json.dumps(output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
