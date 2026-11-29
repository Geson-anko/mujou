# 🔩 mujou.pc の仕組み

前提は PyTorch・BP と「Mujou の仕組み」の [ノード](../concepts.md#nodes)・[`dt`](../concepts.md#time) で、predictive coding の知識は不要。
使い方は [5. PC-ALM で学習する](../tutorial/5-learn-with-pc.md)、値の決め方は [PC-ALM](pc.md)、理論は [PC-ALM の記事](https://pub.sakana.ai/pc-alm/) を参照。

## BP との違い {#vs-bp}

| 項目              | 通常の PyTorch の BP                                                | `mujou.pc`                                                                                                                                                                                                                       |
| ----------------- | ------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 推論と学習        | `forward`、`backward`、`optimizer.step()` を順次実行                | 同時に進行。各ノードが独自の周期で更新し、ホストが入力を提示している間に学習する。モードはなく、`mask` が False のサンプルからは学習しない                                                                                       |
| 損失              | 通常はバッチ平均                                                    | サンプルごとの損失（バッチと同 shape）を `Output` で合計                                                                                                                                                                         |
| 勾配と計算グラフ  | モデル全体を通して `.backward()`                                    | 各ノード内部のみ（`vjp` が `h_in` を detach）。隣接ノードとは活動と勾配 `g_in` をメッセージでやり取りする                                                                                                                        |
| credit の伝播     | 1 回の逆方向スイープ。受け取った勾配に VJP を掛けて即座に前段へ伝達 | 受信した `g_in` の総和 `g` で自身の `r` と `lam` を更新し、更新後の `delta` から計算した `g_in` を送信。更新 1 回につき 1 ノードずつ入力側へ伝わる。フェーズ分けや待ち合わせはなく、手元にある最新の `g`（古い場合もある）を使用 |
| BP の勾配との一致 | 常に一致                                                            | 平衡点のみ。そのためノードは `learn_interval` 経過してから学習する                                                                                                                                                               |
| 1 バッチの計算量  | `forward` と `backward` が各 1 回                                   | バッチを `S` 周期提示すると、ノードごとに forward と VJP を `S` 回実行（実測値は [PC-ALM の実験](pc-benchmarks.md#mnist)）                                                                                                       |

## ノードが持つ量 {#quantities}

```mermaid
flowchart LR
    PREV["前のノード"] -->|"h_in（活動、順方向）"| F["module<br/>mu = f(h_in; θ)"]
    F -->|"mu（予測、順方向）"| NEXT["次のノード"]
    subgraph HOLD["ノード内部に保持（h = mu + r は送信しない）"]
        R["r = h − mu<br/>（ずれ）"]
        LAM["lam<br/>（双対変数）"]
    end
    NEXT -.->|"g_in の総和 = g（逆方向）"| R
    R --> D["delta = r + lam"]
    LAM --> D
    D -.->|"g_in = −J_hᵀ delta（逆方向）"| PREV
```

| 量      | 式                                   | 意味                                                                   |
| ------- | ------------------------------------ | ---------------------------------------------------------------------- |
| `h_in`  |                                      | 前のノードから受け取った活動                                           |
| `mu`    | $\mu = f(h_{\mathrm{in}};\theta)$    | 予測値（ノードの `module` の出力）。$\theta$ は `module` の重み        |
| `r`     | $r = h - \mu$                        | 予測からのずれ（ノードが保持）                                         |
| `h`     | $h = \mu + r$                        | 自身の活動。ノード内に留まり、次のノードは `mu` を読む                 |
| `lam`   | $\tau_\lambda\dot\lambda = r$        | 双対変数。ずれの時間積分                                               |
| `delta` | $\delta = r + \lambda$               | ノードの誤差                                                           |
| `g_in`  | $g_{\mathrm{in}} = -J_h^\top \delta$ | 前のノードへ返す勾配（$J_h$ は `h_in` に対する `module` のヤコビアン） |
| `g`     |                                      | 次のノード群から届いた `g_in` の総和                                   |

`r` と `lam` がともに停止した平衡点では `r = 0` となり、`lam` が BP の credit $-\partial\ell/\partial h$ に一致して重みの勾配が BP と等しくなる（[`pc.Layer`][mujou.pc.Layer]）。

### ノードが r を保持し、mu を送る理由 {#r-mu}

| 設計の選択               | 記事のノード: `h` を保持し $\mu + r$ を送信                             | mujou のノード: `r` を保持し `mu` を送信     |
| ------------------------ | ----------------------------------------------------------------------- | -------------------------------------------- |
| `mu` 急変時              | `h` が変化せず $r = h - \mu$ が急増。偽の誤差が `g_in` と重み勾配に混入 | ずれ `r` をそのまま維持                      |
| 順方向に流れる活動       | $\mu + r$                                                               | 順伝播の出力 `mu`                            |
| credit の流れ            | `r` の変化が後段ノードの活動を動かし、自身へ戻るループを形成            | 逆方向のみ                                   |
| 順伝播が増幅するチェーン | 時間刻みをどれだけ短くしても発散                                        | 1 ノードで安定な刻みは、どのチェーンでも安定 |
| 平衡点                   | 同じ                                                                    | 同じ                                         |

新しいサンプルの到着時、前段ノードの学習時、自身の学習時には予測 `mu` が一度に急変するが、`r` を保持するノードはいずれの場合もずれを維持する。

$\mu + r$ ではなく `mu` を送る設計は predictive coding の固定予測仮定（fixed prediction assumption）にあたり、後段ノードを経由して自身に戻るループを遮断する。

## 構成要素 {#parts}

| 要素                                                           | 種類       | 役割                                                                      | 利用場面            |
| -------------------------------------------------------------- | ---------- | ------------------------------------------------------------------------- | ------------------- |
| [`pc.Chain`][mujou.pc.Chain]                                   | Network    | `Input → Layer → … → Output` の生成と接続                                 | 通常利用            |
| [`pc.show`][mujou.pc.show]                                     | 関数       | サンプルを書き込み一定時間提示し、学習前の予測を返却                      | 通常利用            |
| [`pc.TimeConstants`][mujou.pc.TimeConstants]                   | 設定       | `r` と `lam` の応答速度（[TimeConstants](#time-constants)）               | 通常利用            |
| [`pc.optim`][mujou.pc.optim] の `SGD`・`RMSProp`・`AdamW`      | 設定       | 重みの時間発展（[optimizer](#optimizer)）                                 | 通常利用            |
| [`pc.loss`][mujou.pc.loss] の `MSELoss`・`CrossEntropyLoss`    | 損失       | `Output` に渡すサンプルごとの損失                                         | 通常利用            |
| [`pc.msg`][mujou.pc.msg] の `Sample`・`Activity`・`Prediction` | メッセージ | 流れるデータの型（[接続とメッセージ](#messages)）                         | `Sample` は通常利用 |
| [`pc.Input`][mujou.pc.Input]                                   | ノード     | ホストが書き込んだ `x` を活動として送信（状態なし）                       | 手動構築            |
| [`pc.Layer`][mujou.pc.Layer]                                   | ノード     | 単一の `module` を保持し、`r` と `lam` を更新して重みを学習               | 手動構築            |
| [`pc.Output`][mujou.pc.Output]                                 | ノード     | 最終 `module` と損失を保持し、予測を送信して重みを学習（`r`・`lam` なし） | 手動構築            |
| [`pc.relax.Euler`][mujou.pc.relax.Euler]                       | 設定       | `r` を時間で更新する既定の relaxer（[relaxer](#relaxer)）                 | 既定のまま          |
| [`pc.clock.LearnClock`][mujou.pc.clock.LearnClock]             | 部品       | 学習タイミングの判定（[LearnClock](#learnclock)）                         | 独自ノード実装      |
| [`pc.functional`][mujou.pc.functional]                         | 関数群     | 状態を持たない式（`vjp`・`loss_vjp`・`relax_`）                           | 独自ノード実装      |
| [`pc.msg.activity_spec`][mujou.pc.msg.activity_spec]           | 関数       | `Activity` の spec 生成                                                   | 独自ノード実装      |

`Layer` と `Output` は `LearnClock`・`functional`・optimizer の組み合わせであり、同じ要素を使えば 2 入力ノードのように `Layer` で表現できない独自ノードも作成できる（[独自ノードの実装](pc.md#own-node)）。

## 接続とメッセージ {#messages}

```mermaid
flowchart LR
    H1["ホスト"] -->|"Sample"| I["Input"]
    I -->|"Activity"| L0["Layer"]
    L0 -->|"Activity"| L1["Layer"]
    L1 -->|"Activity"| O["Output"]
    O -->|"Prediction"| H2["ホスト"]
    O -.->|"g_in（逆方向）"| L1
    L1 -.->|"g_in（逆方向）"| L0
    L0 -.->|"g_in（Input は読まない）"| I
```

| メッセージ                                     | フィールド                        | 流れ                         |
| ---------------------------------------------- | --------------------------------- | ---------------------------- |
| [`pc.msg.Sample`][mujou.pc.msg.Sample]         | `x`、`y`、`mask`、`reset`         | ホスト → `Input.prev`        |
| [`pc.msg.Activity`][mujou.pc.msg.Activity]     | `h`、`y`、`mask`、`reset`、`time` | `next` → 次のノードの `prev` |
| `g_in`                                         | テンソル（`h_in` と同 shape）     | `prev` → 前のノードの `next` |
| [`pc.msg.Prediction`][mujou.pc.msg.Prediction] | `y_hat`、`y`、`mask`、`time`      | `Output.next` → ホスト       |

| ノード   | Port   | 種類        | 受信                                       | 送信         |
| -------- | ------ | ----------- | ------------------------------------------ | ------------ |
| `Input`  | `prev` | `Port`      | `Sample`（ホストが書き込み）               | —            |
| `Input`  | `next` | `MultiPort` | `g_in`（参照しない）                       | `Activity`   |
| `Layer`  | `prev` | `Port`      | `Activity`                                 | `g_in`       |
| `Layer`  | `next` | `MultiPort` | 各接続先からの `g_in`（総和を `g` とする） | `Activity`   |
| `Output` | `prev` | `Port`      | `Activity`                                 | `g_in`       |
| `Output` | `next` | `Port`      | —                                          | `Prediction` |

目標 `y`・`mask`・`reset`・時刻 `time` を活動と同じメッセージで運ぶ理由は [目標の中継](update-rules.md#relay-targets) を参照。

## Layer の 1 回の更新 {#layer-update}

```mermaid
flowchart TB
    S1["ステップ 1: prev から Activity を読み込み<br/>tick = clock.tick(...)"] --> NEW{"tick.new?"}
    NEW -->|"はい"| RESET["reset が有効なサンプルの<br/>r と lam を 0 に初期化<br/>relaxer.reset_(reset)"]
    NEW -->|"いいえ"| S2
    RESET --> S2["ステップ 2: relax_<br/>g = 受信した g_in の総和<br/>r を更新し、続けて lam を更新"]
    S2 --> S3["ステップ 3: vjp<br/>更新後の delta から<br/>mu・g_in（学習時は g_θ も）を計算し<br/>g_in を prev から送信"]
    S3 --> S4["ステップ 4: mu を h として<br/>Activity を next から送信"]
    S4 --> LEARN{"tick.learn かつ<br/>mask に True がある?"}
    LEARN -->|"はい"| S5["ステップ 5: optimizer.step_<br/>g_θ / B を tick.elapsed 秒分適用"]
    LEARN -->|"いいえ"| END_["更新完了"]
    S5 --> END_
```

=== "避ける: 緩和の前に g_in を送信"

    ```python
    # 受信した credit の送信が 1 更新分遅れる
    mu, g_in, g_theta = pc.functional.vjp(self.module, act["h"], lambda _: self.r + self.lam, params)
    self.prev.send(g_in)
    pc.functional.relax_(self.r, self.lam, g, tick.dt, tau, self.relaxer)
    ```

=== "こう書く: 緩和してから送信"

    ```python
    # 更新後の delta から g_in を計算するため、受信した credit が同じ更新内で前段へ渡る
    pc.functional.relax_(self.r, self.lam, g, tick.dt, tau, self.relaxer)
    mu, g_in, g_theta = pc.functional.vjp(self.module, act["h"], lambda _: self.r + self.lam, params)
    self.prev.send(g_in)
    ```

| ステップ | `Layer`                      | `Output`（`r` と `lam` を持たない）                                                                                                     |
| -------- | ---------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| 2        | `relax_`                     | なし                                                                                                                                    |
| 3        | `vjp`。`g_in = -J_h^T delta` | `functional.loss_vjp`。損失 $\ell = \sum_b \mathrm{mask}_b\,\ell_b$ の勾配 $\partial\ell/\partial h_{\mathrm{in}}$ を `g_in` として送信 |
| 4        | `Activity` を送信            | `Prediction` を送信                                                                                                                     |
| 5        | 学習条件と `optimizer.step_` | `Layer` と同じ                                                                                                                          |

## LearnClock {#learnclock}

<figure class="mujou-diagram">
<svg viewBox="0 0 640 200" role="img" aria-label="LearnClock の学習タイミング。ホストが時刻 time に入力を書き込み、ノードは一定間隔で更新する。time + L、time + 2L、time + 3L 以降の最初の更新で学習し、学習更新間の経過時間が elapsed となる">
<text class="mujou-label" x="10" y="54">ホスト</text>
<line class="mujou-lane" x1="90" y1="50" x2="620" y2="50"/>
<g class="mujou-tick-b"><line x1="110" y1="38" x2="110" y2="62"/></g>
<text class="mujou-note" x="110" y="30" text-anchor="middle">書込（time）</text>
<text class="mujou-label" x="10" y="114">ノード</text>
<line class="mujou-lane" x1="90" y1="110" x2="620" y2="110"/>
<line class="mujou-lane" x1="270" y1="40" x2="270" y2="160" stroke-dasharray="4 3"/>
<line class="mujou-lane" x1="430" y1="40" x2="430" y2="160" stroke-dasharray="4 3"/>
<line class="mujou-lane" x1="590" y1="40" x2="590" y2="160" stroke-dasharray="4 3"/>
<g class="mujou-tick-a"><line x1="130" y1="98" x2="130" y2="122"/><line x1="170" y1="98" x2="170" y2="122"/><line x1="210" y1="98" x2="210" y2="122"/><line x1="250" y1="98" x2="250" y2="122"/><line x1="330" y1="98" x2="330" y2="122"/><line x1="370" y1="98" x2="370" y2="122"/><line x1="410" y1="98" x2="410" y2="122"/><line x1="490" y1="98" x2="490" y2="122"/><line x1="530" y1="98" x2="530" y2="122"/><line x1="570" y1="98" x2="570" y2="122"/></g>
<g class="mujou-tick-b"><line x1="290" y1="92" x2="290" y2="128"/><line x1="450" y1="92" x2="450" y2="128"/><line x1="610" y1="92" x2="610" y2="128"/></g>
<text class="mujou-note" x="130" y="142" text-anchor="middle">new</text>
<text class="mujou-note" x="290" y="142" text-anchor="middle">学習</text>
<text class="mujou-note" x="450" y="142" text-anchor="middle">学習</text>
<text class="mujou-note" x="610" y="142" text-anchor="end">学習</text>
<path class="mujou-brace" d="M 292 90 Q 292 82 300 82 L 440 82 Q 448 82 448 90"/>
<text class="mujou-note" x="370" y="76" text-anchor="middle">elapsed ≈ L</text>
<line class="mujou-axis" x1="90" y1="160" x2="620" y2="160"/>
<text class="mujou-note" x="270" y="176" text-anchor="middle">time + L</text>
<text class="mujou-note" x="430" y="176" text-anchor="middle">time + 2L</text>
<text class="mujou-note" x="590" y="176" text-anchor="middle">time + 3L</text>
<text class="mujou-label" x="90" y="196">実行タイマー →</text>
</svg>
<figcaption>L は正の <code>learn_interval</code></figcaption>
</figure>

各学習ステップを [`Tick`][mujou.pc.clock.Tick] の `elapsed`（前回学習からの経過時間）で重み付けするため、ステップ列は勾配流をたどり、学習量は更新回数ではなく経過時間で決まる。

$$W \leftarrow W - \frac{\text{elapsed}}{\tau}\,\nabla \qquad\Longrightarrow\qquad \tau \dot W = -\nabla$$

[`LearnClock`][mujou.pc.clock.LearnClock] はノードの受信時刻ではなくホストの書き込み時刻 `time` を起点に計時するため、経路上のノードは深さに関わらずほぼ同時に学習する（受信時刻を起点にすると深いノードほど学習が遅れ、前段ノードの重み更新がまだ反映されていない `delta` で学習してしまう）。学習させない設定方法は [optimizer の選び方](pc.md#optimizer) を参照。

## TimeConstants {#time-constants}

| 値        | 制御する速度                | `math.inf` 指定時の挙動                                                      |
| --------- | --------------------------- | ---------------------------------------------------------------------------- |
| `tau.h`   | ずれ `r` の緩和速度         | 指定不可（有限の正数）                                                       |
| `tau.lam` | `lam` が `r` を積分する速度 | `lam` は 0 のまま。`r` が 0 に戻らず、代わりに credit を保持                 |
| `tau.r`   | ずれ `r` の減衰速度         | 減衰しない。安定ではあるが、`delta` が `-g` に追従するまで複数回の更新が必要 |

??? question "なぜ通常は `tau.r = tau.h`、`tau.lam = tau.h / 2`、周期 `tau.h / 2` にするのか"

    この設定では 1 周期の更新で `delta = r + lam` がちょうど `-g` になり、オーバーシュートせずに同じ更新内で前段へ送り返せる。
    時間刻みを長くするとオーバーシュートが生じ、通過するノードごとに誤差が増幅する。
    更新周期の既定値は [`period`][mujou.pc.TimeConstants.period]、1 回の更新で計上する `dt` の上限は [`max_dt`][mujou.pc.TimeConstants.max_dt] であり、どちらも時定数から決まる。

[`TimeConstants`][mujou.pc.TimeConstants] は `r` と `lam` の時定数を秒単位で保持し、重みの時定数は optimizer が管理する。重みの時定数と `tau.h` の関係は [時定数の決め方](pc.md#choose-time-constants)、credit の往復時間は [credit の往復](pc.md#credit) を参照。

## optimizer {#optimizer}

```mermaid
flowchart LR
    S["pc.optim.AdamW(...)<br/>設定のみ（状態なし）"] -->|"bind(params)"| B0["Layer 0: バインド済み optimizer<br/>m, v, c_m, c_v"]
    S -->|"bind(params)"| B1["Layer 1: バインド済み optimizer<br/>m, v, c_m, c_v"]
    S -->|"bind(params)"| B2["Output: バインド済み optimizer<br/>m, v, c_m, c_v"]
```

optimizer は重みを連続時間の流れとして更新し、1 ステップあたり `elapsed` 秒分だけ進めるため、学習頻度を変えても単位時間あたりの重み変化速度は変わらない。

<figure class="mujou-diagram">
<svg viewBox="0 0 640 220" role="img" aria-label="質量 c_m の時間変化。τ_m = 0.1 秒で c_m = 1 − e^(−t/τ_m)。0.05 秒を 2 回進めても 0.1 秒を 1 回進めても 0.1 秒の時点で 0.632 になる。β を 0.05 秒に固定してステップ数で計算すると、0.1 秒の 1 ステップでは 0.393 になる">
<line class="mujou-axis" x1="80" y1="180" x2="580" y2="180"/>
<line class="mujou-axis" x1="80" y1="180" x2="80" y2="20"/>
<line class="mujou-lane" x1="80" y1="30" x2="580" y2="30" stroke-dasharray="4 3"/>
<text class="mujou-note" x="72" y="34" text-anchor="end">1</text>
<text class="mujou-note" x="72" y="89" text-anchor="end">0.632</text>
<text class="mujou-note" x="72" y="125" text-anchor="end">0.393</text>
<text class="mujou-note" x="72" y="184" text-anchor="end">0</text>
<text class="mujou-note" x="80" y="196" text-anchor="middle">0</text>
<text class="mujou-note" x="200" y="196" text-anchor="middle">0.05</text>
<text class="mujou-note" x="320" y="196" text-anchor="middle">0.1</text>
<text class="mujou-note" x="440" y="196" text-anchor="middle">0.15</text>
<text class="mujou-note" x="560" y="196" text-anchor="middle">0.2</text>
<text class="mujou-label" x="580" y="214" text-anchor="end">経過時間の合計（秒）→</text>
<text class="mujou-label" x="12" y="16">c_m</text>
<path class="mujou-brace" d="M 80 180 L 110 162.7 L 140 146.8 L 170 133.1 L 200 121.0 L 230 110.3 L 260 100.9 L 290 92.6 L 320 85.2 L 380 73.0 L 440 63.5 L 500 56.1 L 560 50.3"/>
<text class="mujou-note" x="420" y="48" text-anchor="middle">c_m = 1 − e^(−t/τ_m)、τ_m = 0.1 秒</text>
<circle cx="200" cy="121" r="5" style="fill: var(--md-typeset-a-color)"/>
<circle cx="320" cy="85.2" r="5" style="fill: var(--md-typeset-a-color)"/>
<circle cx="320" cy="85.2" r="9" style="fill: none; stroke: var(--md-typeset-a-color); stroke-width: 1.5"/>
<circle cx="320" cy="121" r="5" style="fill: var(--md-accent-fg-color)"/>
<text class="mujou-note" x="336" y="100">0.05 秒 × 2 も 0.1 秒 × 1 も 0.632</text>
<text class="mujou-note" x="336" y="136">β 固定のステップ数計算では 0.1 秒 × 1 が 0.393</text>
</svg>
<figcaption>バイアス補正に使う質量 c_m（モーメントのうち累積勾配が占める割合）は経過時間の合計のみで決まる。ステップ数を数える補正は、ステップ幅が変わると値がずれる</figcaption>
</figure>

| `pc.optim`（$\beta = e^{-\Delta t/\tau}$、$\Delta t$ は学習ステップ間の時間） | 対応する PyTorch optimizer                       | PyTorch のバイアス補正               | 更新ステップが一致する条件（$\Delta t$ が一定）                        |
| ----------------------------------------------------------------------------- | ------------------------------------------------ | ------------------------------------ | ---------------------------------------------------------------------- |
| [`AdamW`][mujou.pc.optim.AdamW]                                               | `torch.optim.AdamW`                              | ステップ数 $t$ で $1 - \beta^t$ 除算 | 初回から                                                               |
| [`SGD`][mujou.pc.optim.SGD]（`tau_m` を指定）                                 | `torch.optim.SGD`（`momentum=β`、`dampening=β`） | なし（バッファを最初の勾配で初期化） | 質量が 1 に収束した後（差は $\beta^t$ で減衰）。$g$ が一定なら初回から |
| [`RMSProp`][mujou.pc.optim.RMSProp]                                           | `torch.optim.RMSprop`（`alpha=β`）               | なし（二乗平均を 0 から開始）        | 質量が 1 に収束した後（差は $\beta^t$ で減衰）                         |

`torch.optim` を使わない理由は [`mujou.pc.optim`][mujou.pc.optim] を参照。

## relaxer {#relaxer}

|                    | optimizer                                                                                  | relaxer                                                                            |
| ------------------ | ------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------- |
| 更新対象           | 重み $\theta$ を `elapsed` 秒分                                                            | ずれ `r` を `dt` 秒分                                                              |
| 駆動する量         | 勾配                                                                                       | `r` に作用する力 $F$（[`pc.relax`][mujou.pc.relax]）                               |
| 自作時の基底クラス | [`Optimizer`][mujou.pc.optim.Optimizer]・[`BoundOptimizer`][mujou.pc.optim.BoundOptimizer] | [`Relaxer`][mujou.pc.relax.Relaxer]・[`BoundRelaxer`][mujou.pc.relax.BoundRelaxer] |
| 既定値             | なし（必須）                                                                               | [`pc.relax.Euler()`][mujou.pc.relax.Euler]                                         |
| `Output`           | 受け取る                                                                                   | 受け取らない（`r` を持たない）                                                     |

予測が急変しても `r` と力は急変しないため、[`reset_`][mujou.pc.relax.BoundRelaxer.reset_] はノードが `reset` の立ったサンプルを初めて受信したときにのみ呼ばれる。
