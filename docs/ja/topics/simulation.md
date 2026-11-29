# 🕹️ シミュレーション

## 2 通りの実行方法 {#two-ways}

|        | [`mujou.run`][mujou.run]                              | [`mujou.run_manually`][mujou.run_manually]                                 |
| ------ | ----------------------------------------------------- | -------------------------------------------------------------------------- |
| 用途   | 実環境への配備（センサー、ロボット）                  | 環境シミュレーション、実時間より高速な学習、テスト                         |
| 時間   | 実時間（既定は `global_timer`）。実時刻に合わせて待機 | 仮想時間（`step` でのみ進む `VirtualTimer`）。待機せず可能な限り高速に実行 |
| period | 各ノードが平均 `period` ごとに更新                    | 未使用。該当ノードを更新する `step` ごとに 1 回                            |
| 結果   | 実行ごとに変動                                        | 毎回ビット単位で一致                                                       |
| 戻り値 | [`Run`][mujou.Run]                                    | [`ManualRun`][mujou.ManualRun]（`step` を持つ `Run`）                      |

??? question "`mujou.run` で時間倍率を大きくするだけでは不十分か"

    `time_scale=10` を指定した `Timer` は 10 倍速く進むが、ノードの更新タイミングは依然として実行環境に依存するため、`dt` も結果も変動する。また、マシンがどれほど高速でも設定した倍率以上には速くならない。`ManualRun` は前のステップが完了するまで時間を進めない。

## シミュレーションのループ {#loop}

[ノードを書く](../tutorial/2-node.md#chain) の `LeakyChain` に正弦波を入力し、仮想時間で 2 秒分を 1 ms 刻みで進める。ループの各回では `run.write` で次のステップの入力を書き込んでから `run.step(H)` を呼び、読み取りはステップ間（ここでは最終ステップの後）に行う。

```python
--8<-- "examples/simulation.py:simulate"
```

## 2 種類のステップ {#steps}

更新順序が問題になる場合（`a` の次に `b` を更新するアルゴリズムと比較する場合など）以外は `step(dt)` を使う。どちらも先にタイマーを `dt` 進めてから更新を実行する。仕様の詳細は [`ManualRun.step`][mujou.ManualRun.step] を参照。

=== "`run.step(h)`（Jacobi）"

    ```mermaid
    sequenceDiagram
        participant H as ホスト
        participant R as ManualRun
        participant A as net.a
        participant B as net.b
        H->>R: run.step(h)
        R->>R: 仮想タイマーを h 進める
        par ワーカーで並列実行
            R->>A: on_update(h)
        and
            R->>B: on_update(h)（ステップ開始時の a の値を読み取る）
        end
        Note over A,B: a と b が送信した値がここで参照可能に
        R-->>H: 制御を戻す
    ```

=== "`run.step(h, net.a, net.b)`（Gauss-Seidel）"

    ```mermaid
    sequenceDiagram
        participant H as ホスト
        participant R as ManualRun
        participant A as net.a
        participant B as net.b
        H->>R: run.step(h, net.a, net.b)
        R->>R: 仮想タイマーを h 進める
        R->>A: on_update(h)
        A-->>B: send（即座に参照可能）
        R->>B: on_update(h)（a の新しい値を読み取る）
        R-->>H: 制御を戻す
    ```

### 更新順序を合わせる {#orders}

チェーン `u → a → b` を 3 通りの方法でステップ実行して比較する。全ノードを渡しても `step(dt)` と同じ結果になるとは限らない。

```python
--8<-- "examples/simulation.py:orders"
```

| ステップ方法            | `b` が読み取る `a`                   | 結果             |
| ----------------------- | ------------------------------------ | ---------------- |
| `step(h)`               | ステップ開始時の `a`                 | 基準             |
| `step(h, net.b, net.a)` | 古い `a`（`b` が先に更新されるため） | `step(h)` と一致 |
| `step(h, net.a, net.b)` | このステップで送信された `a`         | 異なる           |

### ステップをまたぐ dt {#dt-across-steps}

各ノードに渡る `dt` は、そのノードが前回更新されてから（未更新なら実行開始から）の経過時間であり、更新がスキップされたステップの時間も合算される。

| ステップ | 呼び出し         | 仮想時刻 | `net.a` の `dt` | `net.b` の `dt`                         |
| -------- | ---------------- | -------- | --------------- | --------------------------------------- |
| 1 回目   | `step(h, net.a)` | `h`      | `h`             | —（スキップ）                           |
| 2 回目   | `step(h, net.a)` | `2h`     | `h`             | —（スキップ）                           |
| 3 回目   | `step(h)`        | `3h`     | `h`             | `3h`（スキップした 2 ステップ分を合算） |

## 決定性を保つ {#determinism}

以下のルールを守ると `ManualRun` はワーカー数やスレッド割り当てに関係なく毎回ビット単位で同じ結果を返す（ワーカーが多い環境で torch スレッド間のコア競合を防ぐ設定は [プロセス全体の設定](threads-and-devices.md#process-settings) を参照）。

| ルール                                                                                            | 理由                                                                                                     |
| ------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| 乱数は `seed` を指定した [`self.generator`][mujou.Node.generator] から生成する                    | 既定の乱数生成器は全ノードで共有され、消費順序が毎回変わる（[seed と乱数](threads-and-devices.md#seed)） |
| 時間は `step` でのみ進め、`run.timer.advance` を呼ばない                                          | ノードに想定外の `dt` が渡る                                                                             |
| `write` はステップ間に呼ぶ                                                                        | ステップ中の書き込みは、現ステップで届くノードと次ステップで届くノードに分かれる                         |
| ノード間で Python オブジェクトを共有しない                                                        | 共通リストへの追記などでは順序が毎回変わる                                                               |
| ステップを実行するスレッドでは `wait_for`・`subscribe`・`run.timer.sleep` を呼ばず、`read` を使う | 次のステップまで送信も時間経過も起きず、タイムアウトまで（未指定なら無限に）待機する                     |
| 複数の実行で時間を同期させる場合は、同じ `VirtualTimer` を各実行に渡す                            | 単一の時間軸を共有し、いずれかの実行の `step` で他の実行の時間も進む                                     |

```python
timer = mujou.time.VirtualTimer()  # 複数の実行で単一の時間軸を共有する
with (
    mujou.run_manually(a, timer=timer) as run_a,
    mujou.run_manually(b, timer=timer) as run_b,
):
    run_a.step(0.001)  # run_b のタイマーも 1 ms 進む
```

## ステップ境界はシミュレーション専用 {#boundaries}

更新則はステップ境界に依存してはならない。`run.step(dt)` でしか動作しないネットワークは、`mujou.run` で実環境に配備すると破綻する（[ノードが守る規則](../concepts.md#rules)）。

|                      | `ManualRun` のステップ間                                                   | `mujou.run`                              |
| -------------------- | -------------------------------------------------------------------------- | ---------------------------------------- |
| 全ノードの更新       | 完了済み                                                                   | 各ノードが独自のタイミングで非同期に実行 |
| 時間                 | 停止中（境界はどのノードにも属さず、ステップ間に存在）                     | 進行し続ける                             |
| 全ノードがそろう瞬間 | あり                                                                       | なし                                     |
| ノードが参照する値   | 自身の状態と隣接ノードの最新値のみ（`ManualRun` 下であることは意識しない） | 同様                                     |

## 保存・再開と例外 {#save-and-errors}

ステップ間に `run.state_dict()` で状態を取得し、新しいインスタンスへ `mujou.run_manually(..., state=tree)` で渡すと、以降のステップは中断せず継続した実行と同じ結果になる（[ノードをテストする](../tutorial/3-test.md#restore)）。
ノードが例外を送出すると `step` は `NetworkError` を送出する（[例外と終了](errors.md)、pytest での記述方法は [ノードをテストする](../tutorial/3-test.md#exceptions)）。
