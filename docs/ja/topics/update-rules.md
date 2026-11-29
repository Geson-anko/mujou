# 🧮 更新則

更新則の選び方は [Mujou の仕組み](../concepts.md#learning) を参照。ここでは feedback alignment を例に、ノードをまたいで学習する自作の更新則を示す。

## feedback alignment {#feedback-alignment}

`examples/feedback_alignment.py` は `hidden` と `output` の 2 ノードで $\hat y = W_2 \tanh(W_1 x)$ を学習する。`hidden` は `W2` を知らなくても固定の乱数行列 $B$ で学習できる（[Lillicrap et al., 2016](https://doi.org/10.1038/ncomms13276)）。

```mermaid
flowchart LR
    Host["ホスト"] -->|"サンプル x, y"| H["hidden<br/>h = tanh(W1 x)"]
    H -->|"活動 h, 目標 y, time"| O["output<br/>ŷ = W2 h"]
    O -->|"誤差 e = ŷ − y, time"| H
    O -->|"損失"| Loss["ホストが読み取り"]
```

|                             | BP           | feedback alignment                            |
| --------------------------- | ------------ | --------------------------------------------- |
| `hidden` が使う credit      | $W_2^\top e$ | $B e$（$B$ は `hidden` が持つ固定の乱数行列） |
| `hidden` が `W2` を知る必要 | あり         | なし                                          |
| 学習できる理由              | 勾配そのもの | $W_2$ が $B^\top$ に整列していく              |

```sh
uv run python examples/feedback_alignment.py
```

```python
--8<-- "examples/feedback_alignment.py:hidden"
```

```python
--8<-- "examples/feedback_alignment.py:output"
```

| 条件            | 表示される `output` の損失（各バッチの学習前） |
| --------------- | ---------------------------------------------- |
| 両ノードが学習  | 6 秒で約 1.5 から約 0.02 に低下                |
| `hidden` を固定 | 0.15 を下回らない                              |

## 双方向 Port {#bidirectional}

この例では活動と誤差を 1 本の接続（`hidden.next` と `output.prev`）で送受信する。[循環する接続も可能](ports.md#connect)なため、誤差を別の Port で返す構成にもできる。

| Port          | `send`     | `recv`     |
| ------------- | ---------- | ---------- |
| `hidden.next` | `ACTIVITY` | `ERROR`    |
| `output.prev` | `ERROR`    | `ACTIVITY` |

## 目標の中継 {#relay-targets}

ノードは非同期に動くため、活動 `h` と目標 `y` を別々の Port で送ると到着タイミングがズレる。活動に `y` と `time` を載せて 1 つのメッセージで中継すれば、予測・目標・誤差の対応が崩れない。

| 方式                                         | 挙動                                                                                                                   |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| 避ける: 目標を別の Port で送る               | `output` がサンプル 2 の `h` を読んだ時点で目標用 Port にサンプル 1 の `y` が残り、別サンプル同士を比較してしまう      |
| 推奨: `h`・`y`・`time` を 1 メッセージで送る | `output` は同じサンプルの `y` と比較して `(e, time)` を返し、`hidden` は保持する入力と同じ `time` の誤差のみで学習する |

`mujou.pc` のノードも [`pc.msg.Activity`][mujou.pc.msg.Activity] を使い、活動と `y`・`mask`・`time` を 1 つのメッセージにまとめて送信する。

`recv()` は新旧にかかわらず最新の値を返すため、各サンプルから 1 回だけ学習するノードは時刻で新しいサンプルを判別する（[新しい値か再読み取りか](ports.md#new-or-reread)）。

## `pc.clock.LearnClock` {#learnclock}

```python
tick = self.clock.tick(dt, t, self.timer.now())  # dt、入力の書き込み時刻、現在時刻
if tick.learn:
    self.optimizer.step_([grad], tick.elapsed)  # 前回の学習からの経過時間で重み付け
```

学習タイミングを決める [`LearnClock`][mujou.pc.clock.LearnClock] は `mujou.pc` に含まれるが、PC-ALM に限らずどの更新則でも利用できる。各ステップを `elapsed` で重み付けすると、学習量は更新回数ではなく経過時間に依存する（[mujou.pc の仕組み](pc-concepts.md#learnclock)）。
