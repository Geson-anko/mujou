# 🚀 1. ネットワークを実行する

2 つのノードで $y = 2x + 1$ を計算する最小のプログラム `examples/quickstart.py` を実行し、ノード・ネットワーク・実行の書き方を解説する。

```mermaid
flowchart LR
    H1["ホスト"] -->|"net.prev に x を書き込む"| S["scale<br/>2 倍"]
    S --> F["shift<br/>+1"]
    F -->|"net.next から y を読み取る"| H2["ホスト"]
```

## プログラムの実行 {#program}

```python title="examples/quickstart.py"
--8<-- "examples/quickstart.py"
```

=== "ソースをチェックアウトした場合"

    リポジトリのルートで以下を実行する。

    ```sh
    uv run python examples/quickstart.py
    ```

=== "PyPI からインストールした場合"

    [`examples/quickstart.py`](https://github.com/Geson-anko/mujou/blob/main/examples/quickstart.py) をローカルにコピーして以下を実行する。

    ```sh
    python quickstart.py
    ```

```text
y = tensor([3., 5., 7.]) at t = 0.017 s
```

`t` は `shift` が `y` を送信した[実行のタイマー](../topics/time.md#timers)上の時刻（秒）で、実行ごとに変わる。

## ノード {#node}

`Affine` は [`Node`][mujou.Node] を継承し、`__init__` で Port を属性として作成する。前のノードから受信する Port を `prev`、次のノードへ送信する Port を `next` と命名するのが慣習であり、`a` と `b` は引数で指定する設定（状態ではない）。

1 ステップ分の処理は mujou が繰り返し呼び出す [`on_update(dt)`][mujou.Node.on_update] に実装する。内部では [`recv`][mujou.Port.recv] で受信し [`send`][mujou.Port.send] で送信する。

## ネットワーク {#network}

| `Pipeline`（[`Network`][mujou.Network]）の役割 | コード                                                    |
| ---------------------------------------------- | --------------------------------------------------------- |
| ノードを属性として保持                         | `self.scale = Affine(2.0, 0.0)`                           |
| Port を接続（[`connect`][mujou.Port.connect]） | `self.scale.next.connect(self.shift.prev)`                |
| 外部から使う Port を公開                       | `self.prev, self.next = self.scale.prev, self.shift.next` |

## 実行 {#run}

```mermaid
sequenceDiagram
    participant H as ホスト
    participant S as scale
    participant F as shift
    H->>H: mujou.run(net) で全ノードを起動
    H->>S: run.write で x を書き込む
    F-->>H: 前の入力（初期値はゼロ）から計算した値
    S->>F: 2x
    F-->>H: 2x + 1
    Note over H: wait_for が条件を満たす値と時刻を返す
    H->>H: with ブロックを抜けて実行を終了
```

[`with mujou.run(net) as run:`][mujou.run] ブロック内では、書き込んだ直後の出力は前の入力から計算された値のため、[`read`][mujou.Run.read] ではなく [`wait_for`][mujou.Run.wait_for] で条件を満たす出力を待つ。

## 次へ

- 時間とともに変化する状態を持つノードの作成: [2. ノードを書く](2-node.md)
- 分岐（fan-out）と `MultiPort` での合流: [Port と Channel](../topics/ports.md#fan-out)
- ホストのその他の書き込み・読み取り方法: [ホストの入出力](../topics/host-io.md)
