# 🏃 ホストの入出力

| 目的                       | 方法                                                                                                                                             | セクション                                     |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------- |
| 入力を書き込む             | [`run.write`][mujou.Run.write]                                                                                                                   | [書き込み](#write)                             |
| 最初の更新から入力を与える | [`mujou.run`][mujou.run] の `inputs=`                                                                                                            | [初期値](#initial-values)                      |
| 入力を一定時間与える       | [`run.timer.sleep`][mujou.time.Timer.sleep]                                                                                                      | [入力を一定時間与える](#show-input)            |
| 出力を読み取る・待つ       | [`run.read`][mujou.Run.read]・[`read_with_time`][mujou.Run.read_with_time]・[`subscribe`][mujou.Run.subscribe]・[`wait_for`][mujou.Run.wait_for] | [読み取り](#read)                              |
| 状態を取得する             | [`run.state_dict`][mujou.Run.state_dict]                                                                                                         | [保存と再開](../tutorial/6-save-and-resume.md) |
| 実行を終了する             | `with` ブロック・[`run.shutdown`][mujou.Run.shutdown]・[`run.join`][mujou.Run.join]                                                              | [終了](#shutdown)                              |

## 書き込み {#write}

ホストが [`Run.write`][mujou.Run.write] で書き込めるのは、受信用の未接続 Port に限られる（他の Port にはノードが書き込む）。
書き込まれた値は次の書き込みまで保持され、ノードはその間同じ値を繰り返し読み取る。
入力と目標値のように対になる値は 1 回の `write` でまとめて書き込む（理由は [組になる値は DictSpec で](ports.md#pairs)）。

```python
run.write({net.prev: x, net.teacher: y})  # x と y は同時に切り替わる
```

## 初期値 {#initial-values}

| 方法                                          | 対象 Port             | 受信側が受け取る値                     | 時刻                 |
| --------------------------------------------- | --------------------- | -------------------------------------- | -------------------- |
| 何もしない                                    | —                     | spec の初期値（[spec](ports.md#spec)） | `None`               |
| [`Port(send=..., initial=value)`][mujou.Port] | ノードが送信する Port | 最初の送信まで `value`                 | `None`               |
| `mujou.run(net, inputs={port: value})`        | ホストが書き込む Port | 最初の更新から `value`                 | 実行開始時刻         |
| `run.write({port: value})`                    | ホストが書き込む Port | 書き込み以降 `value`                   | `write` が返した時刻 |

=== "避ける"

    ```python
    with mujou.run(net) as run:  # mujou.run から戻ると即座にノードが更新を開始する
        run.write({net.prev: x})  # 書き込み前の数回の更新ではゼロを読み取る場合がある
    ```

=== "こう書く"

    ```python
    with mujou.run(net, inputs={net.prev: x}) as run:  # 最初の更新から x を与える
        ...
    ```

## 入力を一定時間与える {#show-input}

```python
for x in stream:
    run.write({net.prev: x})
    run.timer.sleep(0.1)  # 実行のタイマー上で 0.1 秒間 x を与える
    y = run.read(net.next)  # 提示終了時点の出力
```

<figure class="mujou-diagram">
<svg viewBox="0 0 640 230" role="img" aria-label="入力は write の時刻にステップ状に切り替わり、出力は遅れて滑らかに追従する。write 直後の read は前の入力に対する出力を返し、sleep 後の read は新しい入力に対する出力を返す">
<line class="mujou-axis" x1="90" y1="205" x2="620" y2="205"/>
<text class="mujou-label" x="620" y="222" text-anchor="end">実行のタイマー →</text>
<text class="mujou-label" x="10" y="64">入力</text>
<text class="mujou-label" x="10" y="150">出力</text>
<path d="M 90 80 L 330 80 L 330 45 L 620 45" style="fill: none; stroke: var(--md-typeset-a-color); stroke-width: 2.5"/>
<text class="mujou-note" x="200" y="72" text-anchor="middle">x₁</text>
<text class="mujou-note" x="475" y="37" text-anchor="middle">x₂</text>
<path d="M 90 175 C 140 175 170 137 330 136 C 380 136 410 110 620 108" style="fill: none; stroke: var(--md-accent-fg-color); stroke-width: 2.5"/>
<line class="mujou-lane" x1="330" y1="28" x2="330" y2="198" style="stroke-dasharray: 4 3"/>
<text class="mujou-note" x="330" y="20" text-anchor="middle">write(x₂)</text>
<circle cx="340" cy="136" r="4" style="fill: var(--md-default-fg-color--light)"/>
<text class="mujou-note" x="348" y="158">直後の read → x₁ に対する出力</text>
<circle cx="560" cy="109" r="4" style="fill: var(--md-default-fg-color--light)"/>
<text class="mujou-note" x="560" y="96" text-anchor="middle">sleep 後の read</text>
<path class="mujou-brace" d="M 332 186 Q 332 193 340 193 L 552 193 Q 560 193 560 186"/>
<text class="mujou-note" x="446" y="182" text-anchor="middle">run.timer.sleep で与える時間</text>
</svg>
<figcaption>出力の遅延はノードの時定数や段数に依存するため、入力は十分な時間与える</figcaption>
</figure>

期待する出力が分かっている場合は sleep ではなく [`wait_for`][mujou.Run.wait_for] で待つ（[実行](../tutorial/1-run.md#run)）。

## 読み取り {#read}

| 方法                                             | 用途                                 |
| ------------------------------------------------ | ------------------------------------ |
| [`run.read`][mujou.Run.read]                     | 任意のタイミングでの最新値の読み取り |
| [`run.read_with_time`][mujou.Run.read_with_time] | 値の新しさの確認                     |
| [`run.subscribe`][mujou.Run.subscribe]           | 新しい出力ごとの処理                 |
| [`run.wait_for`][mujou.Run.wait_for]             | 期待する出力が到達するまでの待機     |

実行中のネットワークで送信を行う Port であれば、接続の有無にかかわらず読み取れる。接続済みの Port を読み取れば、値を変更せずにネットワーク途中の値を観測できる。

### subscribe {#subscribe}

```mermaid
sequenceDiagram
    participant N as ノード
    participant H as ホスト（subscribe）
    Note over H: 呼び出し時点の最新値 v0 を即座に受け取る
    N-->>H: send(v1)
    Note over H: v1 を受け取り処理する
    N-->>H: send(v2)
    N-->>H: send(v3)
    Note over H: 処理完了時点の最新値 v3 を受け取る（v2 はスキップ）
```

```python
--8<-- "examples/subscribe.py:subscribe"
```

## 終了 {#shutdown}

=== "避ける"

    ```python
    run = mujou.run(net)
    ...  # run を破棄しても止まらず、shutdown かインタプリタ終了まで実行が続く
    ```

=== "こう書く"

    ```python
    with mujou.run(net) as run:
        ...  # ブロックを抜けると shutdown() が呼ばれる
    ```

終了後に `Run` のメソッドを呼び出した場合の挙動は [ホストが受け取る場所](errors.md#where) を参照。
