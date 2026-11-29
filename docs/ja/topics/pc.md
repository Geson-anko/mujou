# 🧠 PC-ALM

`mujou.pc` は PyTorch モデルをノードに分割し、PC-ALM（Augmented Lagrangian Predictive Coding、<https://pub.sakana.ai/pc-alm/>）で学習する。仕組みは [mujou.pc の仕組み](pc-concepts.md)、使い方は [5. PC-ALM で学習する](../tutorial/5-learn-with-pc.md) を参照。本ページでは各設定値の決め方を解説する。

## ノード {#nodes}

```mermaid
flowchart LR
    H1["ホスト"] -->|"Sample"| I["input<br/>pc.Input"]
    subgraph C["pc.Chain(m0, m1, m2)"]
        direction LR
        I --> L0["layer0<br/>pc.Layer(m0)"] --> L1["layer1<br/>pc.Layer(m1)"] --> O["output<br/>pc.Output(m2)"]
    end
    O -->|"Prediction"| H2["ホスト"]
```

[`pc.Chain`][mujou.pc.Chain] の子ノード名 `input`・`layer0`・…・`output` は `run.state_dict()` のパスにもそのまま使われる。

### ノードを 1 つずつ組む {#build-by-hand}

`pc.Chain` は全ノードを同じ周期で実行する。ノードごとに周期を変える場合やチェーン以外の構成にする場合は、`pc.Input`・`pc.Layer`・`pc.Output` を個別に作成して接続する。`pc.show` でサンプルを提示するには `mujou.Network` とあわせて [`pc.Shown`][mujou.pc.Shown] を継承し、`Input` の `prev` と `Output` の `next` をネットワークの `prev` と `next` として公開する。

### ノードに組み込むモジュール {#modules}

| モジュール                                                                     | 可否・対応                   | 理由・注意点                                     |
| ------------------------------------------------------------------------------ | ---------------------------- | ------------------------------------------------ |
| バッチの各サンプルを独立に扱う `nn.Module`（1 層、多層スタック、残差ブロック） | 使用可能                     | —                                                |
| `LayerNorm`                                                                    | 使用可能                     | —                                                |
| `Dropout`、`BatchNorm`                                                         | 使用不可                     | training mode でドロップやサンプル間の混合が発生 |
| 学習させないパラメータ                                                         | `requires_grad=False` を設定 | —                                                |
| 重みの初期化                                                                   | モジュール作成時に実施       | ノードによる初期化なし                           |

## 新規サンプルの開始: `reset` {#reset}

| データ                             | [`reset`][mujou.pc.msg.Sample]                 |
| ---------------------------------- | ---------------------------------------------- |
| シャッフル済みバッチ、独立サンプル | 全サンプル `True`                              |
| 各フレームが連続するストリーム     | `False`（エピソードの先頭フレームのみ `True`） |
| テスト用バッチ                     | 学習時と同様 `True`                            |

```mermaid
flowchart TD
    W["ノードが書き込みを初めて参照した更新"] --> Q{"サンプルの reset"}
    Q -->|"True"| Z["r と lam を 0 に初期化（1 回のみ）<br/>credit は 0 から再蓄積"]
    Q -->|"False"| K["r と lam を維持<br/>credit を前フレームから引き継ぎ"]
    SKIP["ノードが参照しなかった書き込み<br/>（更新前にホストが次の値を書き込んだ場合）"] --> N["リセットなし"]
```

## 時定数の決め方 {#choose-time-constants}

```mermaid
flowchart LR
    H["tau.h"] --> R["tau.r = tau.h"]
    H --> LAM["tau.lam = tau.h / 2"]
    R --> P["周期 = tau.period"]
    H --> P
    P --> MAX["max_dt = tau.max_dt"]
    LAM --> MAX
    P --> S["提示時間 = S 周期"]
    S --> LI["learn_interval"]
    S --> OPT["optimizer の tau"]
```

| 設定値（意味は [TimeConstants](pc-concepts.md#time-constants)） | 決め方                                                                                                        | MNIST                    |
| --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- | ------------------------ |
| `tau.h`                                                         | 最初に決定（他の値はここから決まる）                                                                          | 4 ms                     |
| `tau.r`                                                         | `tau.h`                                                                                                       | 4 ms                     |
| `tau.lam`                                                       | `tau.h / 2`                                                                                                   | 2 ms                     |
| 周期                                                            | 既定の [`tau.period`][mujou.pc.TimeConstants.period]（`tau.r = tau.h` なら `tau.h / 2`）                      | 2 ms                     |
| `max_dt`                                                        | 既定の [`tau.max_dt`][mujou.pc.TimeConstants.max_dt]（上記の設定なら 1 周期）                                 | 2 ms                     |
| 提示時間                                                        | `S` 周期（`S` は [credit の往復](#credit) の `2 × hops` 周期より数周期長く設定）                              | 16 周期（32 ms）         |
| `learn_interval`                                                | 提示時間の半分より長く、提示時間未満、かつ `2 × hops × 周期` より長く設定（下表）。MNIST では提示時間の 3/4   | 24 ms                    |
| optimizer の `tau`                                              | `tau.h` より十分長く設定（重みは活動が収束した後の `delta` で学習）。具体的な値は [換算表](#optimizer) を参照 | `pc.optim.SGD(tau=0.32)` |

<figure class="mujou-diagram">
<svg viewBox="0 0 640 210" role="img" aria-label="MNIST で 1 バッチを提示する 32 ms のタイムライン。ホストは 0 ms で書き込み、32 ms で次を書き込む。ノードは 2 ms ごとに更新する。credit の往復は最大 12 ms。learn_interval は提示時間の半分の 16 ms から提示時間 32 ms の間に設定し、MNIST では 24 ms で学習する">
<text class="mujou-label" x="10" y="54">ホスト</text>
<line class="mujou-lane" x1="90" y1="50" x2="620" y2="50"/>
<g class="mujou-tick-b"><line x1="90" y1="38" x2="90" y2="62"/><line x1="602" y1="38" x2="602" y2="62"/></g>
<text class="mujou-note" x="94" y="30">書き込み</text>
<text class="mujou-note" x="602" y="30" text-anchor="end">次の書き込み</text>
<text class="mujou-label" x="10" y="114">ノード</text>
<rect x="346" y="94" width="256" height="32" style="fill: var(--md-accent-fg-color--transparent)"/>
<line class="mujou-lane" x1="90" y1="110" x2="620" y2="110"/>
<g class="mujou-tick-a"><line x1="122" y1="100" x2="122" y2="120"/><line x1="154" y1="100" x2="154" y2="120"/><line x1="186" y1="100" x2="186" y2="120"/><line x1="218" y1="100" x2="218" y2="120"/><line x1="250" y1="100" x2="250" y2="120"/><line x1="282" y1="100" x2="282" y2="120"/><line x1="314" y1="100" x2="314" y2="120"/><line x1="346" y1="100" x2="346" y2="120"/><line x1="378" y1="100" x2="378" y2="120"/><line x1="410" y1="100" x2="410" y2="120"/><line x1="442" y1="100" x2="442" y2="120"/><line x1="506" y1="100" x2="506" y2="120"/><line x1="538" y1="100" x2="538" y2="120"/><line x1="570" y1="100" x2="570" y2="120"/><line x1="602" y1="100" x2="602" y2="120"/></g>
<g class="mujou-tick-b"><line x1="474" y1="90" x2="474" y2="130"/></g>
<text class="mujou-note" x="474" y="144" text-anchor="middle">学習（24 ms）</text>
<path class="mujou-brace" d="M 92 92 Q 92 84 100 84 L 274 84 Q 282 84 282 92"/>
<text class="mujou-note" x="186" y="78" text-anchor="middle">credit の往復 ≤ 2 × 3 × 2 ms = 12 ms</text>
<line class="mujou-axis" x1="90" y1="160" x2="620" y2="160"/>
<text class="mujou-note" x="90" y="176" text-anchor="middle">0</text>
<text class="mujou-note" x="282" y="176" text-anchor="middle">12 ms</text>
<text class="mujou-note" x="346" y="176" text-anchor="middle">S/2 = 16 ms</text>
<text class="mujou-note" x="602" y="176" text-anchor="end">S = 32 ms</text>
<text class="mujou-note" x="474" y="196" text-anchor="middle">learn_interval の設定範囲</text>
<text class="mujou-label" x="90" y="206">実行タイマー →</text>
</svg>
</figure>

| `learn_interval`                     | 挙動                                                                                              |
| ------------------------------------ | ------------------------------------------------------------------------------------------------- |
| 提示時間の半分未満                   | 1 バッチあたり 2 回以上学習                                                                       |
| 提示時間の半分より長く、提示時間未満 | 1 バッチあたり 1 回学習（推奨範囲）                                                               |
| 提示時間以上                         | 次のバッチが先に書き込まれ、ノードは学習しない                                                    |
| `2 × hops × 周期` 未満               | チェックなし。credit が戻りきる前に学習するため、入力側のノードは一部の credit からしか学習しない |
| `None`                               | 更新ごとに毎回学習。フレームごとに入力が変わるストリーム向け（ストリームでの適切な値は未測定）    |

`hops` は `Input` から `Output` までの接続数であり、`pc.Chain` ではモジュール数と一致する（MNIST では 3）。各ノードは 1 周期ごとに forward と VJP を 1 回ずつ計算するため、大きなノードを少数配置するほど 1 バッチあたりに必要な周期数は減る（[ノードの数と周期](pc-benchmarks.md#node-count)）。

### credit の往復 {#credit}

| 実行方法                                                                    | credit が 1 ホップ戻る所要時間 | 往復（入力が `Output` に到達し、credit が先頭 `Layer` に戻るまで） |
| --------------------------------------------------------------------------- | ------------------------------ | ------------------------------------------------------------------ |
| [`ManualRun.step(dt)`][mujou.ManualRun.step]（1 ステップで全ノードが 1 回） | 1 ステップ                     | 正確に `2 × hops` ステップ                                         |
| [`mujou.run`][mujou.run]（全ノード同一周期）                                | 最大 1 周期                    | 約 `hops` 周期（最大 `2 × hops` 周期）                             |
| ノードごとに異なる周期                                                      | 転送先ノードの約 1 周期以内    | 上限のみ算出可能                                                   |

## optimizer の選び方 {#optimizer}

| optimizer                                                                    | `elapsed` 秒あたりの 1 回の学習ステップ                                                                                    |
| ---------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| [`pc.optim.SGD(tau=..., tau_m=None)`][mujou.pc.optim.SGD]                    | `p -= (elapsed / tau) * g`。`tau_m` 指定時は `g` の代わりに時定数 `tau_m` で平均化した勾配 `m_hat`（momentum）を使用       |
| [`pc.optim.RMSProp(tau=..., tau_v=..., eps=1e-8)`][mujou.pc.optim.RMSProp]   | 学習率 `elapsed / tau` の RMSProp。二乗平均 `v` は時定数 `tau_v` で減衰                                                    |
| [`pc.optim.AdamW(tau=..., tau_m=..., tau_v=..., ...)`][mujou.pc.optim.AdamW] | 学習率 `elapsed / tau` の AdamW。モーメント `m`・`v` は時定数 `tau_m`・`tau_v` で減衰                                      |
| [`pc.optim.TimeScaled(optimizer, scale=...)`][mujou.pc.optim.TimeScaled]     | `optimizer` を `elapsed * scale` 秒分進める（[1 本のストリームのバッチ化](#one-stream-as-a-batch-of-consecutive-samples)） |

`Δt` は学習ステップ間の経過時間であり、1 バッチあたり 1 回学習する場合は提示時間と等しい。

| optimizer      | 挙動                                                                                                        | PyTorch からの換算式                                                                                                                                                        | `mujou.pc` での測定例                 |
| -------------- | ----------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------- |
| SGD            | 勾配に比例して更新                                                                                          | `tau` = 提示時間 / 1 バッチあたりの学習率                                                                                                                                   | [MNIST](pc-benchmarks.md#mnist)       |
| SGD (momentum) | 勾配を直近約 `tau_m` 秒で平均し、学習率は維持（勾配が一定なら momentum なしと同じ更新幅）                   | `torch.optim.SGD(lr, momentum=beta, dampening=beta)` の場合は `tau = Δt / lr`、`tau_m = -Δt / ln(beta)`。既定の `dampening=0` に合わせる場合は `tau = (1 - beta) * Δt / lr` | 未測定                                |
| RMSProp        | 勾配を二乗平均平方根で正規化（momentum・weight decay なし）。各重みを 1 回あたり最大約 `elapsed / tau` 更新 | `torch.optim.RMSprop(lr, alpha, eps)` の場合は `tau = Δt / lr`、`tau_v = -Δt / ln(alpha)`                                                                                   | 未測定                                |
| AdamW          | 勾配の大きさに依存せず、各重みを 1 回あたり約 `elapsed / tau` 更新                                          | `torch.optim.AdamW` の `lr`・`betas` から `tau = Δt / lr`、`tau_m = -Δt / ln(beta1)`、`tau_v = -Δt / ln(beta2)`。`Δt` が一定なら更新ステップは `torch.optim.AdamW` と一致   | [CIFAR-10](pc-benchmarks.md#cifar-10) |

特定のノードで学習を無効にするには、optimizer の `tau` を無限大にするのではなく `learn_interval=math.inf` を渡す。

=== "避ける"

    ```python
    optimizer = pc.optim.SGD(tau=math.inf)  # ValueError
    ```

=== "こう書く"

    ```python
    # 対象の pc.Layer または pc.Output に指定する（pc.Chain では全ノードに共通の learn_interval が適用される）
    layer = pc.Layer(module, act_spec=spec, tau=tau, optimizer=optimizer, learn_interval=math.inf)
    ```

## relaxer の選び方 {#choose-relaxer}

`pc.Layer` と `pc.Chain` の `relaxer=` 引数は省略可能で、既定値は [`pc.relax.Euler`][mujou.pc.relax.Euler] である。`pc.Output` は `r` を持たないため `relaxer` 引数を持たない。relaxer の仕組みと自作方法は [mujou.pc の仕組み](pc-concepts.md#relaxer) を参照。

## バッチ {#batch}

| [`batch`][mujou.pc.Chain] | `x`（入力次元 784） | `y`（単一クラス） | `mask`   | 用途                                                                                                |
| ------------------------- | ------------------- | ----------------- | -------- | --------------------------------------------------------------------------------------------------- |
| `()`（既定）              | `(784,)`            | `()`              | `()`     | センサー入力など 1 サンプルずつの処理                                                               |
| `64`                      | `(64, 784)`         | `(64,)`           | `(64,)`  | 64 サンプルのバッチ                                                                                 |
| `(8, 4)`                  | `(8, 4, 784)`       | `(8, 4)`          | `(8, 4)` | 8 環境 × 4 エージェントなどの多次元バッチ（`batch=32` と同等に学習）                                |
| `64`                      | `(64, T, 784)`      | `(64,)`           | `(64,)`  | 長さ `T` ステップの系列 64 本（モジュール内で時間方向に扱う次元は、バッチではなくサンプル側の次元） |

## 1 本のストリームの連続サンプルをバッチ化する {#one-stream-as-a-batch-of-consecutive-samples}

| バッチ（`c = 4`。数値はストリーム内のサンプル番号） | 行 0 | 行 1 | 行 2 | 行 3 |
| --------------------------------------------------- | ---- | ---- | ---- | ---- |
| 1 番目                                              | 0    | 1    | 2    | 3    |
| 2 番目                                              | 4    | 5    | 6    | 7    |
| 3 番目                                              | 8    | 9    | 10   | 11   |

| 手順 | 設定                                                                                                                                                         | 理由                                                                                        | 1 サンプルずつの実行との違い                                                                                                                                                   |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1    | 各バッチをストリームの 1 サンプル分の時間だけ提示する（これを提示時間とする）                                                                                | 提示時間まで `c` 倍にすると時間が二重にスケールされ、重みの学習速度が `c` 倍速くなりすぎる  | —                                                                                                                                                                              |
| 2    | `optimizer` の時定数は、1 サンプルずつ実行する場合と同じくストリームの秒単位で指定                                                                           | `TimeScaled` が自動で `c` で割るため、換算漏れを防げる                                      | 1 バッチでの更新幅は、1 サンプルずつ `c` ステップ進めた合計と比べ、`pc.optim.SGD` では 1 次近似で等しく、RMSProp と AdamW では 1〜約 `√c` 倍（勾配平均によりノイズが減るため） |
| 3    | 学習する全ノードの optimizer を同一の [`pc.optim.TimeScaled(optimizer, scale=c)`][mujou.pc.optim.TimeScaled] でラップ（`pc.Chain` なら `optimizer=` に指定） | ノードごとに `scale` が異なると学習速度にばらつきが生じる                                   | 重みは `c` ステップ分ではなく `c` 倍の時間分を 1 ステップで更新。`c` が大きいと追従が遅れたり、過剰に更新されて不安定になったりする                                            |
| 4    | `tau.h`・`tau.r`・`tau.lam`・周期・`learn_interval` は、この提示時間を基準に [時定数の決め方](#choose-time-constants) に従って設定                           | これらはいずれも実行時間（run の秒）のまま扱う。`TimeScaled` が変換するのは重みの時間軸のみ | `reset` が `False` の場合、各行は直前のサンプルではなく `c` 個前のサンプル（前バッチの同じ行）から状態を引き継ぐ                                                               |

RMSProp や AdamW で更新幅が大きすぎる場合は `tau` を大きくする。適切な倍率は未測定である。

## 落とし穴 {#pitfalls}

| 落とし穴                                                                                               | 症状                                                                                                                      | 対処法                                                                                |
| ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| チェーンまたは損失関数の片方にしか `batch` を渡さない（`batch` は spec の shape から自動推論されない） | どちらにも渡さない場合、各サンプルの credit が 1/64 になる（64 サンプル時）。片方のみ渡すとエラー                         | `pc.Chain`（または `pc.Input`）と損失関数の両方に同じ `batch` を指定                  |
| バッチ平均を取る損失関数（`nn.MSELoss()` など）を渡す                                                  | `pc.Output` が `ValueError` を送出                                                                                        | サンプルごとの損失を返す [`pc.loss.MSELoss(batch)`][mujou.pc.loss.MSELoss] などを使用 |
| `Layer` の `next` から予測を読み取る                                                                   | ネットワークの最終予測は含まれていない                                                                                    | `pc.Output` の `next`（`pc.Chain` なら `net.next`）を参照                             |
| 最初のサンプルが到達する前に読み取る                                                                   | `mask` がすべて `False` の予測が返る                                                                                      | `write` の戻り値である時刻と予測の `time` を照合（`pc.show` と同様）                  |
| 計算負荷が高い                                                                                         | 発散または精度低下。MNIST では `y_hat` が非有限値になると停止するが、予測値が有限のまま発散すると精度低下としてのみ現れる | 時間の速さを下げる。他に処理が動いていないマシンで実行（下表）                        |
| シャッフル済みサンプルで `reset` を有効にしない                                                        | 入力側のノードが別サンプルの credit を誤って学習                                                                          | 前のサンプルと連続しない場合は `reset` を `True` に設定（[reset](#reset)）            |

=== "避ける"

    ```python
    net = pc.Chain(*modules, x=TensorSpec((64, 784)), y=y_spec, loss=pc.loss.MSELoss(), ...)  # credit が 1/64
    out = pc.Output(module, act_spec=spec, loss=nn.MSELoss(), ...)  # ValueError
    ```

=== "こう書く"

    ```python
    net = pc.Chain(*modules, x=TensorSpec((64, 784)), y=y_spec, batch=64, loss=pc.loss.MSELoss(64), ...)
    out = pc.Output(module, act_spec=spec, loss=pc.loss.MSELoss(64), ...)
    ```

いずれかのノードの処理が遅延すると、隣接ノードは古いメッセージを参照して学習し続ける。既知の原因は 2 つある。`max_dt` は 1 回の更新で計上する時間の上限を定め、超過分を緩和と重み更新の両方から切り捨てるだけなので、この問題は防げない。

| 負荷の原因                    | 観測された現象                                                                                                                                                                                                                                                                     | 対処法                                                                               |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| 時間の速さが大きすぎる        | サンプルでは `--time-scale` で実行タイマーを加速する。速すぎると最も遅いノードの計算が 1 周期に収まらなくなる。残差ブロック単位で分割した CIFAR-10 で周期を実時間 2 ms にしたところ、更新間隔が平均 1.1〜1.3 周期に伸び、最大約 100 周期のストールが発生し精度が約 20 ポイント低下 | `--watch` 付きで 1 epoch 実行し（MNIST）、警告も発散も起きない最大の時間の速さを選択 |
| 他プロセスによる CPU コア競合 | コア割り当て待ちでノードが停滞すると、隣接ノードが先に進む。32 コア環境・時間の速さ 1 では、busy loop 26 本と並行して 1 epoch 完走したが 32 本で発散。時間の速さ 0.5 なら 32 本並行でも完走                                                                                        | 他プロセスが動いていないマシンで実行するか、時間の速さを下げる                       |

## 独自ノードの実装 {#own-node}

`pc.Layer` で表現できないノード（複数入力を持つノードなど）は、[`pc.functional`][mujou.pc.functional] の各演算と [`pc.clock.LearnClock`][mujou.pc.clock.LearnClock]、optimizer、relaxer を組み合わせて実装する。1 回の更新ステップの構成は [Layer の 1 回の更新](pc-concepts.md#layer-update) に合わせ、optimizer と relaxer はノードごとにバインドしてノード間で共有しない。

```mermaid
flowchart LR
    H1["ホスト"] -->|"Sample"| I["inp<br/>pc.Input"]
    I -->|"Activity"| A["a<br/>pc.Layer"]
    I -->|"Activity"| B["b<br/>pc.Layer"]
    A -->|"Activity → Port a"| M["merge<br/>Merge"]
    B -->|"Activity → Port b"| M
    M -->|"Activity"| O["out<br/>pc.Output"]
    O -->|"Prediction"| H2["ホスト"]
    M -.->|"g_a を返送（h_a 分）"| A
    M -.->|"g_b を返送（h_b 分）"| B
```

```python
--8<-- "examples/pc_merge.py:merge"
```

| `pc.Layer` との相違点 | `Merge`（`examples/pc_merge.py`）                                           |
| --------------------- | --------------------------------------------------------------------------- |
| Port                  | 各入力に対応して個別に配置（`a` と `b`）                                    |
| `g_in`                | `h_a` と `h_b` の幅に応じて `g_a` と `g_b` に分割し、対応する Port から返送 |
