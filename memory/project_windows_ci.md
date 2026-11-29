---
name: project-windows-ci
description: Test のワークフローは Ubuntu・macOS・Windows で回す（2026-10-23）。`.agents/hooks/` は純 Python で全 OS のテスト対象（2026-11-29 更新）
metadata:
  type: project
---

2026-10-23、ユーザーの依頼「Windows 対応を CI で試行」で、`.github/workflows/test.yml` の rust と pytest のマトリクスに `windows-latest` を足した（PR #105）。

- Windows で落ちたのはテストとサンプルの側だけで、`src/mujou/` と Rust のコアは直さずに通った
- ファイルの読み書きは `encoding` を明示する（Windows の既定は cp1252。`viz.html` の `⇄` などは書けない）
- テストで SIGINT を起こすときは `signal.raise_signal`。Windows の `os.kill(pid, SIGINT)` はプロセスを終了させる
- 旧 `.claude/` のシェルフックは `python3` / `bash` 依存で Windows 対象外だったが、2026-11-29 に `.agents/hooks/` を純 Python 化し、`tests/test_agent_hooks.py` は Windows を含む全 OS で実行する
- Windows（x86_64）の wheel も publish.yml で公開する（2026-10-24）。リリース戦略は [[project-release-strategy]]

**Why:** 利用者が Windows で使えることを CI で担保するため。

**How to apply:** テストやサンプルで OS に依存する書き方（encoding の省略、`os.kill`、`python3` 前提）を避ける。
