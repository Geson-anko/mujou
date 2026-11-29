# 🧠 5. PC-ALM で学習する

[`mujou.pc`][mujou.pc] は PyTorch のモデルをノードに分割し、PC-ALM（Augmented Lagrangian Predictive Coding、<https://pub.sakana.ai/pc-alm/>）で学習する。各ノードはモデルの一部を保持し、隣接ノードとのメッセージのみで学習する。ここでは `pc.Chain` を使って回帰を学習する。前提は [4. ノード内で学習する](4-learn-in-a-node.md)。

## プログラム {#program}

32 サンプルのバッチストリームから $y = \sin(2 x_1)\cos(x_2)$ を学習すると、学習前の損失は約 0.4 から 0.01 未満まで下がる。

```sh
uv run python examples/pc_regression.py
```

```text
batch   1: loss 0.4157 (the mean of the last 1)
batch  50: loss 0.1686 (the mean of the last 50)
...
batch 300: loss 0.0043 (the mean of the last 50)
```

## チェーン {#chain}

```python
--8<-- "examples/pc_regression.py:chain"
```

```mermaid
flowchart LR
    H1["ホスト"] -->|"pc.msg.Sample"| I["input<br/>pc.Input"]
    I -->|"活動（順方向）"| L0["layer0<br/>pc.Layer<br/>Linear(2, 64) + Tanh"]
    L0 -->|"活動（順方向）"| L1["layer1<br/>pc.Layer<br/>Linear(64, 64) + Tanh"]
    L1 -->|"活動（順方向）"| O["output<br/>pc.Output<br/>Linear(64, 1) + 損失"]
    O -->|"pc.msg.Prediction"| H2["ホスト"]
    O -.->|"g_in（勾配・逆方向）"| L1
    L1 -.->|"g_in（勾配・逆方向）"| L0
    L0 -.->|"g_in（勾配・逆方向）"| I
```

[`pc.Chain`][mujou.pc.Chain] の `batch=B` は `x`・`y` の spec 先頭の shape を表す。`loss` にも同じ `B` を渡すと、shape `(B,)` のサンプルごとの損失が返る（[バッチ](../topics/pc.md#batch)）。

## パラメータの設定 {#values}

| パラメータ            | 役割                                          | この例                                                         | 決め方                                                  |
| --------------------- | --------------------------------------------- | -------------------------------------------------------------- | ------------------------------------------------------- |
| `tau`                 | 活動 `h`・双対変数 `lam`・ずれ `r` の更新速度 | `pc.TimeConstants(h=4e-3, lam=2e-3, r=4e-3)`                   | [時定数を決める](../topics/pc.md#choose-time-constants) |
| `optimizer`           | 重みの更新速度                                | `pc.optim.SGD(tau=SHOWN / 0.3)`（1 バッチの学習率 Δt/τ = 0.3） | [optimizer を選ぶ](../topics/pc.md#optimizer)           |
| `learn_interval`      | バッチ提示中の学習タイミング                  | `0.75 * SHOWN`（書き込みから 24 ms 後）                        | [時定数を決める](../topics/pc.md#choose-time-constants) |
| 提示時間（`seconds`） | 1 バッチあたりの提示時間                      | `SHOWN = 0.032`                                                | [時定数を決める](../topics/pc.md#choose-time-constants) |

この例では 1 バッチを 32 ms（`SHOWN`）提示するあいだに、各ノードが `tau.period` = 2 ms 周期で更新する。書き込みから `learn_interval` = 24 ms 経過後の最初の更新で各ノードが 1 回だけ学習し、32 ms で `pc.show` が返る（タイムラインは [時定数を決める](../topics/pc.md#choose-time-constants) を参照）。

重みはモジュール作成時（この例では実行前にホスト側で `torch.manual_seed(0)` を設定）に決まり、`mujou.pc` のノードが再初期化することはない。

## 提示と学習 {#show}

```python
--8<-- "examples/pc_regression.py:run"
```

[`pc.show`][mujou.pc.show] はどのノードもそのバッチを学習する前の予測を返すため、この例の損失は未知データに対する損失になる。

=== "学習"

    ```python
    every = torch.ones(B, dtype=torch.bool)
    sample = pc.msg.Sample(x=x, y=y, mask=every, reset=every)
    ```

=== "評価"

    ```python
    every = torch.ones(B, dtype=torch.bool)
    none = torch.zeros(B, dtype=torch.bool)
    sample = pc.msg.Sample(x=x, y=y, mask=none, reset=every)  # 重みは更新されない
    ```

`mask` をすべて False にすると、実行中の同じチェーンが学習せずに評価を行う。推論モードへの切り替えはない。この例ではバッチを毎回新しく生成するため、前のサンプルから続くデータがない。`reset=every`（すべて True）を指定すると、各ノードが前バッチで保持していた `r` と `lam` を 0 にリセットする（[新しく始めるサンプル](../topics/pc.md#reset)）。

ノードの状態は、例の末尾の `run.state_dict()["nodes"]["layer0"]["state"]` のようにパスで取得でき、含まれるキーは [`pc.Layer`][mujou.pc.Layer] で確認できる。

## 次へ

- 各部品の接続と 1 回の更新におけるノードの処理: [mujou.pc の仕組み](../topics/pc-concepts.md)
- 値の決め方・落とし穴・自作ノード: [PC-ALM](../topics/pc.md)
- MNIST・CIFAR-10 における BP との比較: [PC-ALM の実験](../topics/pc-benchmarks.md)
