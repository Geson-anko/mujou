# 💾 6. 保存と再開

実行の状態を取得してファイルに保存し、同じネットワークの新しいインスタンスでその状態から再開する。

## 手順 {#steps}

実行中または正常終了後の `Run` から `run.state_dict()` で状態ツリー（CPU 上の通常の `dict`）を取得し、`torch.save`・`torch.load` で保存・読み込みして、新しいインスタンスの `mujou.run(..., state=tree)` に渡す。

```python
--8<-- "examples/save_and_restore.py"
```

ツリーの構造は [`Run.state_dict`][mujou.Run.state_dict] に記載されている。ネットワークは 1 回しか実行できないため、状態を取得したインスタンスでは再開できない。同じネットワークの新しいインスタンスを作成する（[ノードが守る規則](../concepts.md#rules)）。

## 状態取得時の一時停止 {#pause}

```mermaid
sequenceDiagram
    participant H as ホスト
    participant R as Run
    participant N as 各ノード
    H->>R: run.state_dict()
    R->>N: 一時停止を要求（タイマーも停止）
    N->>N: 実行中の on_update を完了
    N->>N: on_pause()
    R->>R: 全ノードの状態を同時刻でコピー
    N->>N: on_resume()
    R-->>H: 状態ツリー
    Note over N: 停止中の時間は以降の dt に含まれない
```

停止中の I/O は [`on_pause`][mujou.Node.on_pause] と `on_resume` で中断できる。例外で終了した実行からは状態を取得できないため、長時間の実行では定期的に取得する（[例外の後の状態](../topics/errors.md#state)）。

## 再開時の注意点 {#restore}

| 項目               | 再開した実行での扱い                                        | 詳細                                                       |
| ------------------ | ----------------------------------------------------------- | ---------------------------------------------------------- |
| タイマー           | ツリーの時刻から始まる専用タイマーで動作                    | [再開した実行のタイマー](../topics/time.md#restored-timer) |
| ネットワークと状態 | 保存元と同じパス・Port・接続、同じ状態のキーと shape が必要 | [`mujou.run`][mujou.run] の `state`                        |
| 入力               | `inputs` は状態の後に書き込まれ、ツリーの値を上書き         | `mujou.run` の `inputs`                                    |

!!! warning "属性名の変更でパスが変わる"

    ノードのパスは属性名から決まるため、属性名を変更すると変更前に保存したツリーでは再開できない。

## 独自の値を状態に含める {#custom-state}

| 属性の種類                                                           | 扱い                                                  |
| -------------------------------------------------------------------- | ----------------------------------------------------- |
| テンソルまたは `mujou.Stateful`（`nn.Module` を含む）                | 自動で状態に含まれる（`self.generator` の状態も対象） |
| 実行中に変化しない設定値                                             | 状態に含まれない                                      |
| 実行中に変化し、既定の `torch.load` で読み込める型                   | `register_state` で登録                               |
| 実行中に変化し、既定の `torch.load` で読み込めない型（`deque` など） | `state_dict` と `load_state_dict` をオーバーライド    |

自作クラスは `state_dict` と `load_state_dict` を定義しただけでは状態に含まれないため、[`Stateful`][mujou.Stateful] を継承する（通常の値の登録規則は [`register_state`][mujou.Node.register_state] を参照）。

=== "避ける"

    ```python
    class Counter:  # 同名メソッドを定義するだけでは状態に含まれない
        def state_dict(self) -> dict[str, int]: ...
        def load_state_dict(self, state: Mapping[str, int]) -> None: ...
    ```

=== "こう書く"

    ```python
    class Counter(mujou.Stateful):  # 継承すれば属性にしたとき自動で状態に含まれる
        def state_dict(self) -> dict[str, int]: ...
        def load_state_dict(self, state: Mapping[str, int]) -> None: ...
    ```

### state_dict と load_state_dict をオーバーライドする {#override}

`state_dict` は `super().state_dict()` に独自のキーを追加して返す。`load_state_dict` はそれらのキーを除いた状態を `super().load_state_dict` へ渡し、ツリーのテンソルは `clone` で複製して保持する。

```python
from collections import deque
from collections.abc import Mapping
from typing import Any, override

import torch

from mujou import Node


class Recent(Node):
    """Keeps the last 8 inputs in a deque."""

    def __init__(self) -> None:
        super().__init__()
        self.recent: deque[torch.Tensor] = deque(maxlen=8)

    @override
    def state_dict(self) -> dict[str, Any]:
        return {**super().state_dict(), "recent": list(self.recent)}

    @override
    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.recent = deque((x.clone() for x in state["recent"]), maxlen=8)  # ツリーの値は複製して保持
        super().load_state_dict({k: v for k, v in state.items() if k != "recent"})
```

## ファイル {#files}

| 読み込み方法                                       | 読み込める対象                                               | 注意点                                                                                              |
| -------------------------------------------------- | ------------------------------------------------------------ | --------------------------------------------------------------------------------------------------- |
| `torch.load(f)`（既定の `weights_only=True`）      | テンソル・数値・文字列・dict・list・tuple で構成されたツリー | 自作クラスのオブジェクト（`register_state` やオーバーライドで追加した値）を含むツリーは読み込み不可 |
| `torch.load(f, weights_only=False)`・`pickle.load` | 自作クラスのオブジェクトも読み込み可能                       | ファイル内のコードが実行される可能性があるため、信頼できないファイルは読み込まない                  |

## 次へ

- 1 つのタイマーで動作する複数実行の状態を同時刻で取得: [時間](../topics/time.md#multi-run-state)
- 各項目の詳細はトピックへ。まずは [Port と Channel](../topics/ports.md)
