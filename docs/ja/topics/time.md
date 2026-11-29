# ⏱️ 時間

1 つの実行には 1 本の時間軸があり、ノードの `dt`・メッセージの時刻・一時停止はすべてその実行のタイマーを基準とする（`dt` で更新する理由は [Mujou の仕組みの時間](../concepts.md#time) を参照）。

## タイマー {#timers}

```mermaid
flowchart TD
    Q{"どう実行する？"}
    Q -- "mujou.run(net)" --> G["global_timer<br/>他の実行と共有"]
    Q -- "mujou.run(net, timer=Timer())" --> O["渡した Timer<br/>その実行専用"]
    Q -- "mujou.run(net, state=tree)" --> R["新しい Timer<br/>ツリーの時刻から開始"]
    Q -- "mujou.run_manually(net)" --> V["VirtualTimer<br/>進めたときだけ進む"]
```

タイマーの型（Timer・VirtualTimer・ReadOnlyTimer・Timestamp・global_timer）は [`mujou.time`][mujou.time] に含まれる。

### ホストとノードで使える操作 {#host-and-node}

| 操作                                                                 | ホスト（`run.timer`） | ノード（[`self.timer`][mujou.Node.timer]）     |
| -------------------------------------------------------------------- | --------------------- | ---------------------------------------------- |
| `now()`・`time_scale()`                                              | 使用可                | 使用可                                         |
| `is_paused()`                                                        | 使用可                | メソッドなし                                   |
| `sleep`・`pause`・`resume`・`set_time_scale`・`VirtualTimer.advance` | 使用可                | メソッドなし（hook 内で呼ぶと `RuntimeError`） |

=== "避ける"

    ```python
    def on_update(self, dt: float) -> None:
        super().on_update(dt)
        global_timer.sleep(0.1)  # hook 内では RuntimeError
    ```

=== "こう書く"

    ```python
    def __init__(self) -> None:
        super().__init__(period=0.1)  # 平均 0.1 秒ごとに更新
    ```

## 単位 {#units}

| 単位             | 対象                                                                                            |
| ---------------- | ----------------------------------------------------------------------------------------------- |
| 実行タイマーの秒 | `dt`、`period`、`Timer.sleep`、`VirtualTimer.advance`、`pc.show(seconds=)`、`mujou.pc` の時定数 |
| 実時間の秒       | すべての `timeout`                                                                              |

??? question "timeout が実時間である理由"

    時間倍率や一時停止の有無にかかわらず、動かなくなった実行を打ち切れるようにするため。

## Timestamp {#timestamp}

[`Timestamp`][mujou.time.Timestamp] 自体はどのタイマーに属するかを持たないため、比較対象は同一タイマー上の時刻同士（1 つの実行の時刻とその `run.timer.now()` など）に限る。

```python
--8<-- "examples/timers.py:timestamp"
```

```python
t_in = run.write({net.prev: x})
run.timer.sleep(0.1)
y, t_out = run.read_with_time(net.next)
if t_out is not None and t_out >= t_in:  # y は x の書き込み後に送信された
    print(t_out - t_in)  # x の書き込みから y の送信までの秒数
```

## 実行専用のタイマーと時間倍率 {#own-timer}

`mujou.run` に渡した [`Timer`][mujou.time.Timer] の時間倍率を変更したり一時停止したりしても、他の実行には影響しない（実行を分けるか 1 つにまとめるかは [Group](groups.md#one-or-many) を参照）。

```python
--8<-- "examples/timers.py:own-timer"
```

[`global_timer`][mujou.time.global_timer] の時間倍率も変更でき、そのタイマー上で動作するすべての実行に影響する。

```python
--8<-- "examples/timers.py:global-scale"
```

## 時間の一時停止 {#pause}

<figure class="mujou-diagram">
<svg viewBox="0 0 640 175" role="img" aria-label="ノードは一定間隔で更新されるが、pause から resume までは停止する。resume 後の最初の dt には停止中の時間が含まれない">
<rect x="260" y="28" width="160" height="112" style="fill: var(--md-default-fg-color--lightest)"/>
<text class="mujou-note" x="260" y="20" text-anchor="middle">pause()</text>
<text class="mujou-note" x="420" y="20" text-anchor="middle">resume()</text>
<text class="mujou-label" x="340" y="52" text-anchor="middle">一時停止中</text>
<text class="mujou-note" x="340" y="70" text-anchor="middle">更新なし・sleep も返らない</text>
<text class="mujou-label" x="10" y="104">ノード</text>
<line class="mujou-lane" x1="90" y1="100" x2="620" y2="100"/>
<g class="mujou-tick-a"><line x1="100" y1="88" x2="100" y2="112"/><line x1="160" y1="88" x2="160" y2="112"/><line x1="220" y1="88" x2="220" y2="112"/><line x1="450" y1="88" x2="450" y2="112"/><line x1="510" y1="88" x2="510" y2="112"/><line x1="570" y1="88" x2="570" y2="112"/></g>
<path class="mujou-brace" d="M 222 118 Q 222 126 230 126 L 442 126 Q 450 126 450 118"/>
<text class="mujou-note" x="336" y="142" text-anchor="middle">次の dt は停止前後の経過時間のみ</text>
<line class="mujou-axis" x1="90" y1="152" x2="620" y2="152"/>
<text class="mujou-label" x="620" y="168" text-anchor="end">実時間 →</text>
</svg>
</figure>

[`Timer.pause`][mujou.time.Timer.pause] から `resume` までの間、そのタイマーを使うすべての実行が停止する（`global_timer.pause()` ならグローバルタイマーを使うすべての実行）。
ユーザーによる一時停止と、状態取得のための停止（[保存と再開](../tutorial/6-save-and-resume.md#pause)）は独立したスイッチとして扱われる。

!!! warning "一時停止は状態取得と観測専用"

    ネットワークの学習手順の一部にしない。

### 複数の実行の状態を同時刻で取得する {#multi-run-state}

```python
--8<-- "examples/timers.py:pause"
```

=== "避ける"

    ```python
    global_timer.pause()
    tree_a = run_a.state_dict()
    tree_b = run_b.state_dict()
    global_timer.resume()  # 途中で例外が発生すると停止したままになる
    ```

=== "こう書く"

    ```python
    global_timer.pause()
    try:
        tree_a = run_a.state_dict()
        tree_b = run_b.state_dict()
    finally:
        global_timer.resume()  # 例外発生時も確実に再開する
    ```

## 再開した実行のタイマー {#restored-timer}

```mermaid
flowchart LR
    G["global_timer 上の a と b<br/>時刻 T で状態を取得"] --> TA["tree_a（時刻 T）"]
    G --> TB2["tree_b（時刻 T）"]
    TA -->|"mujou.run(a2, state=tree_a)"| RA["新しい Timer<br/>時刻 T から進行"]
    TB2 -->|"mujou.run(b2, state=tree_b)"| RB["別の新しい Timer<br/>時刻 T から進行"]
    RA -.-|"徐々にずれ、一方を停止しても他方は止まらない"| RB
```

```python
--8<-- "examples/timers.py:restore"
```

再開後も 1 本の時間軸を保ちたい場合は、最初から [`Group`][mujou.Group] で 1 つにまとめて実行する（`mujou.run(Group(a=a, b=b))`。1 つの実行の状態ツリーは 1 つのタイマーに復元される）。
