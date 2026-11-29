# AGENTS.md

Google Antigravity（Gemini）がこのリポジトリを扱う際の常駐ルール。詳細な手順は `.agents/skills/`、設計判断と経緯の正本は [memory/MEMORY.md](memory/MEMORY.md) に置き、ここには常に守るべき判断基準と不変条件だけを書く。

## 応答と言語

- **ユーザー応答・仕様書（`specs/`）・計画書・skill・`memory/`**：日本語で書く
- **コード・コマンド・パス・識別子・ログ引用**：原語のまま残す
- **コミットメッセージ・PR タイトル**：英語の規約形式 `<種別>(<スコープ>): <内容>`
- **ユーザー向けドキュメント（`docs/`）**：英語（`docs/en/`）と日本語（`docs/ja/`）の両方。日本語文体は [docs/ja/index.md](docs/ja/index.md) 基準（[memory/feedback_japanese_style.md](memory/feedback_japanese_style.md)）
- **docstring・コードコメント**：英語。API リファレンスは docstring から生成し、日本語サイトでも英語のまま出す

## プロジェクト概要

`mujou` は **Asynchronous Distributed Deep Learning Library for Continuous Learning**（諸行無常の「無常」）。推論と学習を同時に進め、ストリームから学び続ける PyTorch ベースの深層学習フレームワーク（リアルタイム処理・ロボティクス向け）。

- **計算単位はノード**：ノード内は同期計算、ノード間は非同期メッセージ（lock 付き共有スロット）。ノードは `on_start` / `on_update(dt)` 等のライフサイクル hook を override して書く。粒度はクラスで決まり（既定はレイヤー、スタックも可、ニューロン単位は future work）、設定では自動分割しない
- **更新手法は差し替え可能**：既定は暫定で **PC-ALM**（<https://pub.sakana.ai/pc-alm/>）。BP も 1 ノード内に閉じた更新手法として扱える

## 開発原則

慎重さを速度に優先する。確認事項は推奨案で進め、質問は作業の区切りにまとめて提示する（[memory/feedback_questions_at_end.md](memory/feedback_questions_at_end.md)）。ただし破壊的操作・`main` への変更・外部公開は事前に確認する。

1. **実装前に根拠を確かめる**：推測でコードや仕様を補完しない。対象コード・`specs/`・`memory/MEMORY.md` を読んでから着手し、解釈が分かれる点とトレードオフを明示する
2. **最小限・シンプルに保つ**：要求されていない機能・柔軟性・将来のための抽象化を足さない。起こり得ない内部状態の防御コードを書かない（0.x の間は互換シムを残さず消す）
3. **diff を要求範囲に絞る**：周辺コードをついでに整形・リファクタしない。片付けるのは自分の変更で生じた未使用コードだけ。diff の全行をユーザー要求にトレースできる状態を保つ
4. **ゴール駆動で検証する**：検証可能な成功条件を先に置き、`just run` が通るまで修正と検証を繰り返す

## 不変の原則

### ノード間の局所性・非同期性

mujou の存在理由。破る必要がある場合は必ずユーザーに確認し、理由を `memory/` に残す。

- **許可**：ノード内部の同期計算と任意の更新手法（ノード内に閉じた autograd / BP を含む）。`src/mujou/` でノード内 autograd を使う行には `# mujou: local-autograd` と理由をコメントする
- **禁止**：ノードをまたぐ計算グラフ・`.backward()`、ノード間のグローバルなバリア、学習/推論モードの固定、エポック前提の API、ノード・メッセージ・スケジューラへの特定学習則の焼き付け
- **例外**：状態の取得・復元や観測のための停止、および `ManualRun`（`mujou.run_manually`）のステップ境界のみ（いずれもその実行のタイマーが止まっている間に限る）。更新手法の正しさをこれらのバリアに頼らない
- **時間軸**：実行ごとに 1 本（既定はグローバルタイマー、復元した実行は保存時刻から始まる専用タイマー。`specs/execution-model.md`）
- **詳細**：数理・平衡点・落とし穴は skill `pc-alm`、実行モデルの不変条件は skill `locality-and-async`。違反疑いはフック（`posttooluse-locality-guard.py`）が警告する

### テスト・ドキュメント・カプセル化

- **テスト**：損失低下ではなく理論オラクル（有限差分・平衡点での BP 一致・$\\alpha = 0$ の PC 退化）で検証。乱数とスケジュールを固定し決定的に保つ。`class TestXxx` 集約、`tests/mujou/` は `src/mujou/` をミラー（skill `testing-strategy`）
- **ドキュメント**：`specs/` は開発者向け設計仕様、`docs/` は実装済み公開 API の利用者ガイド、`examples/` は snippets（`--8<--`）取り込み用の手引きでテストでは実行しない（[memory/project_docs_site.md](memory/project_docs_site.md)）
- **カプセル化**：内部実装と `__init__` 属性は原則 `_` prefix。外部から必要な名前だけ公開（skill `refactor-conventions`）

## アーキテクチャとツーリング

- **パッケージ管理**：`uv`（`uv.lock` をコミット）。**`pip install` は禁止**（hook がブロック）。依存追加は `uv add` / `uv add --dev`
- **Python**：3.14 以上。開発は free-threaded 版の `3.14t`（`.python-version`）。GIL ありの通常ビルドも CI で両検証
- **品質ツール**：`just`（1.58+）、`pyright`（`src/` は strict）、`ruff`（line-length 88）、`pre-commit`（ruff / pyupgrade / mdformat / codespell / uv-lock / cargo fmt / cargo clippy / stub チェック）
- **Rust コアと Python IF**：純 Rust の `crates/mujou-core` + PyO3/maturin の `crates/mujou-python`（`mujou._native`）。利用者の値は `torch.Tensor` とスカラーのみで、DLPack 経由で読み書きとも必ずコピーする（[memory/project_native_core_rust.md](memory/project_native_core_rust.md)）
- **モジュールと PyTorch / GPU**：private モジュールは `mujou._native` のみ（[memory/project_public_modules.md](memory/project_public_modules.md)）。PyTorch は必須依存で、利用者が継承するのは純 Python の `mujou.Node`（[memory/project_torch_module.md](memory/project_torch_module.md)）。CUDA デバイス間の転送ポリシーは [memory/project_gpu_policy.md](memory/project_gpu_policy.md)

## コマンド

| レシピ                 | 内容                                                                                               |
| ---------------------- | -------------------------------------------------------------------------------------------------- |
| `just setup`           | 開発環境セットアップ（`uv venv` + `uv sync` + pre-commit install）                                 |
| `just format`          | pre-commit フックを全ファイルに実行                                                                |
| `just test`            | `just test-rs` と `just test-py` を実行                                                            |
| `just test-rs`         | Rust workspace の `cargo test`                                                                     |
| `just doc-rs`          | Rust doc comment を `cargo doc` で厳密検査（警告で失敗）                                           |
| `just test-py`         | pytest（slow を含む全テスト、coverage 付き）                                                       |
| `just test-fast`       | `cargo test` と slow を除いた pytest（反復用）                                                     |
| `just type`            | `pyright`（`src/` は strict、他は standard）                                                       |
| `just run`             | format → test → doc-rs → type → docs-build。**コミット前の必須ゲート**                             |
| `just docs`            | ドキュメントサイトを http://127.0.0.1:8000 で起動                                                  |
| `just docs-build`      | ドキュメントを厳密ビルド（警告で失敗）                                                             |
| `just stub`            | `_native.pyi` を Rust から再生成（bindings 変更時に実行してコミット）                              |
| `just container <cmd>` | dev container 内で現 checkout（main / worktree）の `<cmd>` を実行（例: `just container just run`） |

単一テスト: `uv run pytest tests/mujou/test_x.py -v` / 絞り込み: `uv run pytest -k "<expr>"`

## Git 運用

- **ブランチ**：`main` から `<種別>/<日付>/<内容>` で分岐（種別: `feature`, `fix`, `refactor`, `docs`, `chore`）。`main` へ直接 commit せず、merge はユーザー判断
- **コミット**：`<種別>(<スコープ>): <内容>`、1 commit 1 関心事。`just run` 通過前に commit しない
- **禁止**：force push、`git reset --hard`、`--no-verify`、未確認の破壊的操作
- **リリース・変更履歴**：利用者に見える変更は `CHANGELOG.md` の `## [Unreleased]` に追記。リリース手順は `CONTRIBUTING.md`（[memory/project_release_strategy.md](memory/project_release_strategy.md)）

## エージェント運用（Antigravity / Gemini）

- **既定はシングルエージェント**：明示指定がない限り skill `solo-dev-cycle` で 計画 → テスト → 実装 → リファクタ → ドキュメント を自分で回す
- **複数エージェントの使い分け**：
  - ユーザーが「エージェントチームで」「並列で」と明示したときだけ skill `agent-team-startup` に従い `orchestrator` 役を担う
  - 独立ファイル群への同時編集には `invoke_subagent(..., Workspace="share")` を使い、複数モジュールのファンアウト監査や docs 一括改稿には `run_workflow` を活用する
- **カスタムサブエージェント（`.agents/agents/`）**：`implementation-planner` →（任意 `spec-test-author`）→ `plan-implementer` → `code-reviewer`（＋学習則・局所性に触れるなら `algorithm-reviewer`）⇄ `code-simplifier`、文書改善用に `doc-teacher` / `doc-student`
- **モデル階層の指定（`invoke_subagent` の `Model`）**：
  - 計画・レビュー・事実検査：既定の `inherit`（重い設計判断は `pro`）
  - 仕様確定後の実装・docs 日本語本文ドラフト：`flash` または `inherit`
  - 理解度テストの生徒役（`doc-student`）：`flash_lite`（または `flash`）
- **進捗・計画・コンテキスト**：複数ステップの作業は `update_steps` で進捗を可視化し、設計計画・レポートは Artifact または `memory/agents/<agent-name>/<task-slug>.md` に残す。長い会話の整理は標準の `/compact` を使う
- **ユーザーへの質問**：メインエージェントだけが `ask_question` 等で直接質問する。サブエージェントの確認事項は報告に含めてメインが中継する

## Hooks（`.agents/hooks.json`）

| hook                            | 発火タイミング                                               | 役割                                                                   |
| ------------------------------- | ------------------------------------------------------------ | ---------------------------------------------------------------------- |
| `pretooluse-guard-command.py`   | `PreToolUse`（`run_command`）                                | `pip install` 系と `git commit --no-verify` をブロック                 |
| `posttooluse-locality-guard.py` | `PostToolUse`（`edit_file` / `write_file`）→ `PreInvocation` | `src/mujou/` へのグローバル勾配計算混入を検出し 1 回警告（非ブロック） |

純 Python（標準ライブラリのみ）・fail-open。テストは `tests/test_agent_hooks.py`。

## メモリ参照

プロジェクト固有の規約・知見・好み・未決定事項は [memory/](memory/)（git 管理）に保存する。セッション開始時、または規約に関係する作業の前に [memory/MEMORY.md](memory/MEMORY.md) を確認し、新しい決定やフィードバックは 1 メモリ 1 ファイルで追加して `MEMORY.md` から 1 行リンクを張る。

## 索引（skill）

- 理論: `pc-alm` / 実行モデル: `locality-and-async`
- 開発フロー: `solo-dev-cycle`（既定）/ `agent-team-startup`（明示時）/ `maximize-parallels`
- 規約: `testing-strategy` / `refactor-conventions`
- Git: `github-pr` / `merge-main` / `do-on-worktree`
- 文書改善: `doc-teacher-student` / 日本語の推敲: `yomiyasu` / 言語切替: `japanese`
