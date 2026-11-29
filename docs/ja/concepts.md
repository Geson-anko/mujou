# 🧠 Mujou の仕組み

PyTorch の `nn.Module` とテンソルの使用経験があることを前提とする。コードから試すなら [ネットワークを実行する](tutorial/1-run.md) へ。

## 全体像 {#overview}

```mermaid
flowchart TB
    H["ホスト（ネットワークを駆動する Python コード）"]
    subgraph N["ネットワーク"]
        direction LR
        A["ノード A"] <-->|Channel| B["ノード B"] <-->|Channel| C["ノード C"]
    end
    T["実行タイマー"]
    H -->|"mujou.run(net) が返す Run 経由で入力を書き込み、出力を読み取り、状態を取得"| N
    T -.->|"時刻と dt"| N
```

| 構成要素         | 概要                                                                                                                          | 詳細                                              |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| ノード           | 1 回分の更新を `on_update(dt)` に記述し、mujou が繰り返し呼び出すクラス                                                       | [ノード](#nodes)                                  |
| Port と Channel  | ノードの接続口と 2 つをつなぐ経路。値は溜まらず最新の値のみ残る                                                               | [Port と Channel](#ports)                         |
| ネットワーク     | ノードをまとめるコンテナ。内部のノードはパスで指定                                                                            | [ネットワークとパス](#networks)                   |
| 実行             | [`mujou.run`][mujou.run] が全ノードをバックグラウンド実行して `Run` を返す。ホストは `Run` のみを通じてネットワークとやり取り | [ネットワークを実行する](tutorial/1-run.md#run)   |
| 時間             | ノードは前回の更新からの経過時間 `dt` に比例して状態を進める                                                                  | [時間](#time)                                     |
| 状態             | [`run.state_dict()`][mujou.Run.state_dict] で実行を終えずに取得し、新しいインスタンスへ `state=` で渡して途中から再開         | [保存と再開](tutorial/6-save-and-resume.md)       |
| シミュレーション | [`mujou.run_manually`][mujou.run_manually] は仮想時間を `step` で進め、毎回同じ結果が得られる                                 | [シミュレーション](topics/simulation.md#two-ways) |
| 学習             | 更新則はノード内に記述し、どの更新則で学ぶかはノードが決める                                                                  | [学習](#learning)                                 |

### PyTorch との対応 {#pytorch}

| PyTorch                                    | mujou                                                       |
| ------------------------------------------ | ----------------------------------------------------------- |
| 自前のループ内でモデルの `forward` を呼ぶ  | mujou がノードの `on_update(dt)` を呼ぶ（ループ記述は不要） |
| `forward` の引数と戻り値                   | Port の `recv()` と `send()`                                |
| 親モジュールの属性に子モジュールを代入     | `Network` の属性にノードを代入                              |
| `model.train()` と `model.eval()`          | なし（推論と学習を同時に実行）                              |
| `loss.backward()` の勾配がモデル全体に伝播 | 勾配はノード内部に閉じ、ノード間はメッセージで通信          |
| `model.state_dict()`                       | ノードごとの `state_dict()` と実行全体の `run.state_dict()` |

## ノード {#nodes}

```mermaid
stateDiagram-v2
    [*] --> on_start
    on_start --> load_state_dict : 状態からの再開時
    on_start --> on_update : 新規開始時
    load_state_dict --> on_update
    on_update --> on_update : 平均 period ごと
    on_update --> on_pause : run.state_dict()
    on_pause --> on_resume : 状態の複製後
    on_resume --> on_update
    on_update --> on_stop : 正常終了
    on_update --> on_exception : いずれかのノードの hook で例外発生
    on_exception --> on_stop
    on_stop --> [*]
```

!!! tip "オーバーライド時は最初に `super()` を呼び出す"

    `__init__` や各 hook の先頭で `super().__init__(...)` や `super().on_update(dt)` を呼び出す（[`Node`][mujou.Node]）。

|          | ノード内部                    | ノード間                                                  |
| -------- | ----------------------------- | --------------------------------------------------------- |
| 実行     | 同期（通常の PyTorch コード） | 非同期（他ノードを待機しない）                            |
| やり取り | 変数と計算グラフ              | Port 経由のメッセージ（計算グラフから切り離されたコピー） |
| 勾配     | 通常の PyTorch と同様に記録   | ノード境界を越えない                                      |

1 つのノードに含める計算の粒度（単一層、複数層、モデル全体）は設定ではなくノードのクラスで決まる。BP で一緒に学習させたい層は 1 つのクラスにまとめる。

```mermaid
flowchart LR
    subgraph N1["ノード 1（BP で一緒に学習する 2 層。内部は同期）"]
        direction LR
        L1["Linear"] --> R["ReLU"] --> L2["Linear"]
    end
    subgraph N2["ノード 2"]
        L3["Linear"]
    end
    N1 -. "メッセージ（非同期）" .-> N2
```

??? question "ノードにループを書かないのはなぜ？"

    mujou は少数のワーカースレッドで多数のノードを実行する。ノードが 1 回分の更新だけを担うことで、いつどのスレッドで呼ぶかを mujou が制御できる。状態取得のために全ノードを一時停止したり、テストで 1 ステップずつ進めたりできるのもこの構造による。

## Port と Channel {#ports}

```mermaid
sequenceDiagram
    participant A as ノード A（送信側）
    participant C as Channel
    participant B as ノード B（受信側）
    B->>C: recv()
    C-->>B: 初期値（既定はゼロ、時刻は None）
    A->>C: send(1)
    A->>C: send(2)
    B->>C: recv()
    C-->>B: 2（1 は読まれずに上書き）
    B->>C: recv()
    C-->>B: 2（同じ値をもう一度）
    A->>C: send(3)
```

??? question "キューにしないのはなぜ？"

    キューに溜めると送信側と受信側の速度差で値が増え続け、遅い側に歩調が揃ってしまう。最新の値だけを読み書きすれば、各ノードは互いを待たずに自分の速度で動作できる。

受信側は待機しない。相手がまだ送信していなければ初期値を返し、時刻は `None` になる（[`Port.recv`][mujou.Port.recv]・[`Port.recv_with_time`][mujou.Port.recv_with_time]）。

メッセージの型は Port の [spec](topics/ports.md#spec) で定義され、送信された値は計算グラフから切り離されたコピーとして届く。

受信相手が 1 つなら [`Port`][mujou.Port]（送信なら接続先は複数可）、同じ役割の複数相手から受信してまとめるなら [`MultiPort`][mujou.MultiPort] を使う（使い分けは [Port の種類](topics/ports.md#kinds)）。

## ネットワークとパス {#networks}

[`Network`][mujou.Network] はノードを属性に代入して Port を `connect` でつなぐコンテナで、自身では何も実行しない。子の Port を自身の属性（慣例で `prev`・`next`）に代入して公開すると、外部からノードと同様に接続できる（実装例は [ネットワーク](tutorial/1-run.md#network)）。

```mermaid
flowchart TB
    subgraph net["mujou.run(Classifier())"]
        R["Classifier（ルート）"] -->|body| B["Stack"]
        R -->|head| H["Head<br/>パス head"]
        B -->|l1| L1["Hidden<br/>パス body.l1"]
        B -->|l2| L2["Hidden<br/>パス body.l2"]
    end
    subgraph one["mujou.run(Head())"]
        N["Head（ルートノード）<br/>パス #quot;#quot;"]
    end
```

パスは状態ツリーのキーになる（属性名を変更した場合は [再開するときの注意](tutorial/6-save-and-resume.md#restore)）。

複数のネットワークを 1 つの実行に並べるには [`Group`][mujou.Group] を使う（[Group](topics/groups.md)）。

## 時間 {#time}

<figure class="mujou-diagram">
<svg viewBox="0 0 640 170" role="img" aria-label="2 つのノードの更新時刻。ノード A は一定間隔で、ノード B は不規則な間隔で更新し、途中で 1 回だけ間隔が長くなる">
<text class="mujou-note" x="90" y="12">縦線 = on_update の呼び出し時刻、前回からの間隔が dt</text>
<line class="mujou-axis" x1="90" y1="150" x2="620" y2="150"/>
<text class="mujou-label" x="620" y="166" text-anchor="end">実行タイマー →</text>
<text class="mujou-label" x="10" y="54">ノード A</text>
<line class="mujou-lane" x1="90" y1="50" x2="620" y2="50"/>
<g class="mujou-tick-a"><line x1="100" y1="38" x2="100" y2="62"/><line x1="160" y1="38" x2="160" y2="62"/><line x1="220" y1="38" x2="220" y2="62"/><line x1="280" y1="38" x2="280" y2="62"/><line x1="340" y1="38" x2="340" y2="62"/><line x1="400" y1="38" x2="400" y2="62"/><line x1="460" y1="38" x2="460" y2="62"/><line x1="520" y1="38" x2="520" y2="62"/><line x1="580" y1="38" x2="580" y2="62"/></g>
<text class="mujou-note" x="130" y="30" text-anchor="middle">dt</text>
<text class="mujou-note" x="190" y="30" text-anchor="middle">dt</text>
<text class="mujou-label" x="10" y="114">ノード B</text>
<line class="mujou-lane" x1="90" y1="110" x2="620" y2="110"/>
<g class="mujou-tick-b"><line x1="100" y1="98" x2="100" y2="122"/><line x1="175" y1="98" x2="175" y2="122"/><line x1="235" y1="98" x2="235" y2="122"/><line x1="400" y1="98" x2="400" y2="122"/><line x1="455" y1="98" x2="455" y2="122"/><line x1="530" y1="98" x2="530" y2="122"/><line x1="590" y1="98" x2="590" y2="122"/></g>
<path class="mujou-brace" d="M 237 92 Q 237 84 245 84 L 390 84 Q 398 84 398 92"/>
<text class="mujou-note" x="317" y="78" text-anchor="middle">高負荷で遅延しても dt が伸びるだけ</text>
</svg>
</figure>

実行ごとに時間軸は 1 本のタイマーとなり、全ノードとホストがこれを使う（[時間](topics/time.md)）。

更新間隔はノードごとに異なり変動するため、`on_update` は呼び出し回数ではなく引数の `dt` に比例して状態を進める（実装例は [dt に比例して更新する](tutorial/2-node.md#dt)）。

## 学習 {#learning}

mujou はノード・Port・スケジューラに更新則を組み込まない。

| 更新則               | 勾配の計算範囲                               | 詳細                                                |
| -------------------- | -------------------------------------------- | --------------------------------------------------- |
| ノード内の BP        | 単一ノード内部（通常の `loss.backward()`）   | [ノード内で学習する](tutorial/4-learn-in-a-node.md) |
| PC-ALM（`mujou.pc`） | 各ノード内部（隣接ノードとはメッセージ通信） | [PC-ALM で学習する](tutorial/5-learn-with-pc.md)    |
| 自作の更新則         | ノードごとに任意に決定                       | [更新則](topics/update-rules.md)                    |

## ノードが守る規則 {#rules}

| 規則                                                             | 違反時の影響                             | 代替手段                                                                                                                                                                          |
| ---------------------------------------------------------------- | ---------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `time.sleep` でブロックしない                                    | 他ノードの `dt` が伸びる                 | 定期更新には [`period`][mujou.Node.period]、待機が必須なら [`dedicated_thread=True`][mujou.Node.dedicated_thread]、ホスト側の待機には [`run.timer.sleep`][mujou.time.Timer.sleep] |
| ノードは 1 回のみ実行可能                                        | `RuntimeError`                           | 再実行時は新しいインスタンスを生成する（[`mujou.run`][mujou.run]）                                                                                                                |
| 実行中はホストからノードの属性を読み取らない                     | ノードの更新処理と競合する               | Port は [`run.read`][mujou.Run.read]、状態は [`run.state_dict()`][mujou.Run.state_dict] で取得する。属性は実行終了後に読み取り可能                                                |
| `on_start` で状態に依存する値を送信しない                        | 復元前の状態が送信される                 | 初回の `on_update` で送信する（`load_state_dict` は `on_start` の後に呼ばれる。[ノード](#nodes) の状態遷移図）                                                                    |
| `on_stop` で状態を変更しない                                     | 正常終了後に取得する状態が変わる         | `on_stop` では I/O などのリソース解放のみ行う                                                                                                                                     |
| 実行中に変化するプリミティブ値とテンソル用コンテナは登録する     | 復元時に初期状態へ戻る                   | カウンタ・最終観測時刻・テンソルのリストや dict は [`register_state`][mujou.Node.register_state] で登録する                                                                       |
| 計算グラフを 1 回の更新内に閉じる                                | グラフが肥大化し続ける                   | 次回更新へ持ち越す値は `detach` し、パラメータは `torch.no_grad()` 内で更新する（下記コード）                                                                                     |
| `on_exception`・`on_stop` で `self.timer` を使って時間計測しない | 実行終了時に時刻が停止し時間が経過しない | 実時間で計測する（[`Node.timer`][mujou.Node.timer]）                                                                                                                              |
| 時間を操作できるのはホストのみ、ノードは Port だけで通信する     | `RuntimeError`                           | 時間の操作はホストの [`run.timer`][mujou.Run.timer] を使う。ノードは `Run` のメソッドや `mujou.run` を呼ばず、自身の Port 経由でやり取りする                                      |

```python
self.last_y = self.model(x).detach()  # 次の更新へ持ち越す値はグラフから切り離す
with torch.no_grad():  # パラメータの更新は記録しない
    for p in self.model.parameters():
        p -= lr * p.grad
```
