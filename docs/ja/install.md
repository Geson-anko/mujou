# 📦 インストール

```mermaid
flowchart LR
    Q{"サンプルを実行する？<br>mujou を開発する？"}
    Q -->|"いいえ"| P["PyPI からインストール<br>uv add / pip install"]
    Q -->|"はい"| S["ソースからビルド<br>git clone → uv sync"]
    P --> C["動作確認"]
    S --> C
```

## 動作要件 {#requirements}

| 要件    | 詳細                                                                                                                                               | PyPI から                        | ソースから |
| ------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------- | ---------- |
| Python  | 3.14 以上。free-threaded 版の 3.14t を推奨、GIL ありも可（[理由](topics/threads-and-devices.md#workers)）                                          | 必要                             | 必要       |
| PyTorch | mujou の依存パッケージとして自動インストール。CPU 版や別の CUDA 版は [PyTorch インストールガイド](https://pytorch.org/get-started/locally/) に従う | 自動                             | 自動       |
| Rust    | 1.85 以上を [rustup](https://rustup.rs/) でインストール。ソースビルド用                                                                            | wheel がないプラットフォームのみ | 必要       |
| uv      | [uv](https://docs.astral.sh/uv/)。ソースビルド用                                                                                                   | `uv add` 使用時                  | 必要       |

## PyPI からインストールする {#pypi}

=== "uv"

    uv プロジェクト内で:

    ```sh
    uv add mujou
    ```

=== "pip"

    Python 3.14 以上の仮想環境で:

    ```sh
    pip install mujou
    ```

wheel を公開しているプラットフォーム（ビルド不要）:

| OS      | アーキテクチャ  | Python        |
| ------- | --------------- | ------------- |
| Linux   | x86_64、aarch64 | 3.14 と 3.14t |
| macOS   | arm64           | 3.14 と 3.14t |
| Windows | x86_64          | 3.14 と 3.14t |

依存関係ではマイナーバージョンを固定し、バージョンを上げる前に [変更履歴](changelog.md) を確認する。

```toml
dependencies = ["mujou~=0.1.0"]
```

## ソースからビルドする {#source}

```sh
git clone https://github.com/Geson-anko/mujou.git
cd mujou
uv sync  # .venv/ を作成し、依存パッケージ（サンプル用の numpy 等）をインストールして Rust コアをビルドする
```

使用する Python は `uv sync` の引数で指定する。

=== "3.14t（free-threaded、既定）"

    ```sh
    uv sync
    ```

=== "3.14（GIL あり）"

    ```sh
    uv sync --python 3.14
    ```

## 動作を確認する {#check}

=== "uv"

    ```sh
    uv run python -c "import mujou; print(mujou.__version__)"  # バージョン（例: 0.1.0）を表示
    ```

=== "pip"

    ```sh
    python -c "import mujou; print(mujou.__version__)"  # バージョン（例: 0.1.0）を表示
    ```

最初のプログラムは [1. ネットワークを実行する](tutorial/1-run.md#program) で実行する。
