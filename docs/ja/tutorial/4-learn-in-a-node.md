# 🔥 4. ノード内で学習する

ノード内の誤差逆伝播法（BP、`loss.backward()`）を使い、実行中に目標が変化するストリームから学習し続けるノードを書く。学習量はバッチ数ではなく時間で決める。前提は [2. ノードを書く](2-node.md)。

## プログラム {#program}

```mermaid
flowchart LR
    H1["ホスト"] -->|"a = 2.0、途中で −1.0 に変更<br/>（run.write）"| T["教師ノード<br/>y = a x + 0.5 を 8 サンプル<br/>period 10 ms"]
    T -->|"バッチ {x, y}<br/>10 ms ごと"| L["学習ノード<br/>period 5 ms"]
    L -->|"loss（学習前の損失）"| H2["ホスト<br/>run.wait_for"]
```

```sh
uv run python examples/online_learning.py
```

```text
t = 0.48 s: loss = 0.000090  (learned a = 2.0)
t = 0.49 s: loss = 3.405589  (a changed at 0.48 s)
t = 0.97 s: loss = 0.000095  (learned a = -1.0)
the learner's weight = -0.988, bias = 0.498
```

## 学習ノード {#node}

```python
--8<-- "examples/online_learning.py:node"
```

| 実装のポイント                                                                                                           | 理由                                                                           | 詳細                                                        |
| ------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------ | ----------------------------------------------------------- |
| `model` と `generator` は自動で状態に含まれ、`last` と `elapsed` は [`register_state`][mujou.Node.register_state] で登録 | 再開時に途中から学習を継続するため                                             | [独自の値を状態に含める](6-save-and-resume.md#custom-state) |
| 重みを `self.generator` で再初期化                                                                                       | `nn.Linear` の既定の初期化は全ノード共有のグローバル乱数を使い再現できないため | [seed と乱数](../topics/threads-and-devices.md#seed)        |
| [`recv_with_time`][mujou.Port.recv_with_time] の時刻を前回と比較し、新しいバッチごとに 1 回だけ学習                      | 学習ノードは教師より速く動作し同じバッチを複数回読み取るため                   | [新しい値か読み直しか](../topics/ports.md#new-or-reread)    |
| 勾配は通常の PyTorch で計算し、計算グラフは 1 回の更新内に完結                                                           | ノードをまたぐ計算グラフは局所性を損なうため                                   | [ノードが守る規則](../concepts.md#rules)                    |

```mermaid
sequenceDiagram
    participant T as 教師（10 ms ごと）
    participant C as 学習ノードの prev
    participant L as 学習ノード（5 ms ごと）
    L->>C: recv_with_time()
    C-->>L: 初期値、時刻 None → 学習しない
    T->>C: send(バッチ 1)
    L->>C: recv_with_time()
    C-->>L: バッチ 1、時刻 t1 → 学習する
    L->>C: recv_with_time()
    C-->>L: バッチ 1、時刻 t1（前回と同じ）→ 学習しない
    T->>C: send(バッチ 2)
    L->>C: recv_with_time()
    C-->>L: バッチ 2、時刻 t2 → 学習する
```

### 時間で学習する {#learn-by-time}

学習ノードはバッチごとの固定ステップではなく、前回の学習からの経過時間 `elapsed` にわたって勾配流をたどる。そのため学習量は実行頻度ではなく経過時間で決まる（この例では `rate` = 5.0、`MAX_STEP` = 0.01 秒）。

$$
\frac{dW}{dt} = -\text{rate}\,\frac{\partial L}{\partial W}
$$

<figure class="mujou-diagram">
<svg viewBox="0 0 640 130" role="img" aria-label="25 ms の elapsed を MAX_STEP（10 ms）以下の 3 つの等分ステップに分割する例">
<path class="mujou-brace" d="M 80 38 Q 80 30 88 30 L 572 30 Q 580 30 580 38"/>
<text class="mujou-label" x="330" y="22" text-anchor="middle">elapsed = 25 ms（例）</text>
<line class="mujou-axis" x1="80" y1="70" x2="580" y2="70"/>
<g class="mujou-tick-a"><line x1="80" y1="58" x2="80" y2="82"/><line x1="247" y1="58" x2="247" y2="82"/><line x1="413" y1="58" x2="413" y2="82"/><line x1="580" y1="58" x2="580" y2="82"/></g>
<text class="mujou-note" x="163" y="54" text-anchor="middle">ステップ 1 ≈ 8.3 ms</text>
<text class="mujou-note" x="330" y="54" text-anchor="middle">ステップ 2 ≈ 8.3 ms</text>
<text class="mujou-note" x="497" y="54" text-anchor="middle">ステップ 3 ≈ 8.3 ms</text>
<path class="mujou-brace" d="M 80 92 Q 80 100 88 100 L 272 100 Q 280 100 280 92"/>
<text class="mujou-note" x="180" y="118" text-anchor="middle">MAX_STEP = 10 ms</text>
<text class="mujou-label" x="440" y="118" text-anchor="middle">n = ceil(25 / 10) = 3</text>
</svg>
<figcaption><code>n = max(1, ceil(elapsed / MAX_STEP))</code> 個の等分ステップに分割し、各ステップで陽的 Euler 法を 1 回適用</figcaption>
</figure>

## 実行 {#run}

```python
--8<-- "examples/online_learning.py:run"
```

ホストは [`wait_for`][mujou.Run.wait_for] で損失を追跡し、[`write`][mujou.Run.write] で途中から目標 `a` を変更する。学習と推論を切り替えるモードは存在しない。

torch のスレッド数（この例では `torch.set_num_threads(1)`）はプロセス全体の設定であるため、ホストが実行前に設定する（[プロセス全体の設定](../topics/threads-and-devices.md#process-settings)）。

## 次へ

- ノード間をまたぐ更新則と経路に沿った目標の伝播: [更新則](../topics/update-rules.md)
- `mujou.pc` のノードによる学習: [5. PC-ALM で学習する](5-learn-with-pc.md)
