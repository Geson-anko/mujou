# 🧩 2. ノードを書く

状態が微分方程式に従うリーク積分器 `Leaky` を実装し 2 つ直列につないで実行する。すべてのノードが守る規則は [Mujou の仕組み](../concepts.md#rules) にある。

## ノード {#node}

`Leaky` は時定数 $\tau$ で入力 $u$ に追従する。状態 $x$ は次の微分方程式に従う。

$$
\frac{dx}{dt} = \frac{u - x}{\tau}
$$

```python
--8<-- "examples/leaky.py:node"
```

## `dt` に比例して更新する {#dt}

`dt` は一定ではなくマシンの負荷が高いと長くなる（[Mujou の仕組み](../concepts.md#time)）。そのため更新は常に `dt` に比例させる。

<figure class="mujou-diagram">
<svg viewBox="0 0 640 250" role="img" aria-label="更新頻度が異なる 2 つのノード。更新幅を固定すると速いノードほど速く変化し、dt に比例させると両方が同じ曲線に沿う">
<line class="mujou-axis" x1="50" y1="190" x2="300" y2="190"/>
<line class="mujou-axis" x1="50" y1="190" x2="50" y2="40"/>
<text class="mujou-label" x="175.0" y="24" text-anchor="middle">1 回の更新幅を固定（避ける）</text>
<polyline class="mujou-lane" style="fill: none; stroke-dasharray: 4 4" points="50,190 52.5,185.4 55,181 57.5,176.7 60,172.5 62.5,168.5 65,164.6 67.5,160.9 70,157.2 72.5,153.7 75,150.3 77.5,147 80,143.8 82.5,140.8 85,137.8 87.5,134.9 90,132.1 92.5,129.4 95,126.8 97.5,124.3 100,121.9 102.5,119.5 105,117.2 107.5,115 110,112.9 112.5,110.8 115,108.8 117.5,106.9 120,105.1 122.5,103.2 125,101.5 127.5,99.8 130,98.2 132.5,96.6 135,95.1 137.5,93.6 140,92.2 142.5,90.8 145,89.4 147.5,88.2 150,86.9 152.5,85.7 155,84.5 157.5,83.4 160,82.3 162.5,81.2 165,80.2 167.5,79.2 170,78.3 172.5,77.3 175,76.4 177.5,75.6 180,74.7 182.5,73.9 185,73.1 187.5,72.4 190,71.6 192.5,70.9 195,70.3 197.5,69.6 200,68.9 202.5,68.3 205,67.7 207.5,67.1 210,66.6 212.5,66 215,65.5 217.5,65 220,64.5 222.5,64 225,63.6 227.5,63.1 230,62.7 232.5,62.3 235,61.9 237.5,61.5 240,61.1 242.5,60.8 245,60.4 247.5,60.1 250,59.7 252.5,59.4 255,59.1 257.5,58.8 260,58.5 262.5,58.2 265,58 267.5,57.7 270,57.5 272.5,57.2 275,57 277.5,56.7 280,56.5 282.5,56.3 285,56.1 287.5,55.9 290,55.7 292.5,55.5 295,55.3 297.5,55.2 300,55"/>
<circle style="fill: var(--md-typeset-a-color)" cx="75" cy="150.3" r="4"/>
<circle style="fill: var(--md-typeset-a-color)" cx="100" cy="121.9" r="4"/>
<circle style="fill: var(--md-typeset-a-color)" cx="125" cy="101.5" r="4"/>
<circle style="fill: var(--md-typeset-a-color)" cx="150" cy="86.9" r="4"/>
<circle style="fill: var(--md-typeset-a-color)" cx="175" cy="76.4" r="4"/>
<circle style="fill: var(--md-typeset-a-color)" cx="200" cy="68.9" r="4"/>
<circle style="fill: var(--md-typeset-a-color)" cx="225" cy="63.6" r="4"/>
<circle style="fill: var(--md-typeset-a-color)" cx="250" cy="59.7" r="4"/>
<circle style="fill: var(--md-typeset-a-color)" cx="275" cy="57" r="4"/>
<circle style="fill: var(--md-typeset-a-color)" cx="300" cy="55" r="4"/>
<rect style="fill: var(--md-accent-fg-color)" x="108.5" y="146.3" width="8" height="8"/>
<rect style="fill: var(--md-accent-fg-color)" x="171" y="117.9" width="8" height="8"/>
<rect style="fill: var(--md-accent-fg-color)" x="233.5" y="97.5" width="8" height="8"/>
<rect style="fill: var(--md-accent-fg-color)" x="296" y="82.9" width="8" height="8"/>
<text class="mujou-note" x="300" y="206" text-anchor="end">時刻 →</text>
<line class="mujou-axis" x1="360" y1="190" x2="610" y2="190"/>
<line class="mujou-axis" x1="360" y1="190" x2="360" y2="40"/>
<text class="mujou-label" x="485.0" y="24" text-anchor="middle">dt に比例（こう書く）</text>
<polyline class="mujou-lane" style="fill: none; stroke-dasharray: 4 4" points="360,190 362.5,185.4 365,181 367.5,176.7 370,172.5 372.5,168.5 375,164.6 377.5,160.9 380,157.2 382.5,153.7 385,150.3 387.5,147 390,143.8 392.5,140.8 395,137.8 397.5,134.9 400,132.1 402.5,129.4 405,126.8 407.5,124.3 410,121.9 412.5,119.5 415,117.2 417.5,115 420,112.9 422.5,110.8 425,108.8 427.5,106.9 430,105.1 432.5,103.2 435,101.5 437.5,99.8 440,98.2 442.5,96.6 445,95.1 447.5,93.6 450,92.2 452.5,90.8 455,89.4 457.5,88.2 460,86.9 462.5,85.7 465,84.5 467.5,83.4 470,82.3 472.5,81.2 475,80.2 477.5,79.2 480,78.3 482.5,77.3 485,76.4 487.5,75.6 490,74.7 492.5,73.9 495,73.1 497.5,72.4 500,71.6 502.5,70.9 505,70.3 507.5,69.6 510,68.9 512.5,68.3 515,67.7 517.5,67.1 520,66.6 522.5,66 525,65.5 527.5,65 530,64.5 532.5,64 535,63.6 537.5,63.1 540,62.7 542.5,62.3 545,61.9 547.5,61.5 550,61.1 552.5,60.8 555,60.4 557.5,60.1 560,59.7 562.5,59.4 565,59.1 567.5,58.8 570,58.5 572.5,58.2 575,58 577.5,57.7 580,57.5 582.5,57.2 585,57 587.5,56.7 590,56.5 592.5,56.3 595,56.1 597.5,55.9 600,55.7 602.5,55.5 605,55.3 607.5,55.2 610,55"/>
<circle style="fill: var(--md-typeset-a-color)" cx="385" cy="150.3" r="4"/>
<circle style="fill: var(--md-typeset-a-color)" cx="410" cy="121.9" r="4"/>
<circle style="fill: var(--md-typeset-a-color)" cx="435" cy="101.5" r="4"/>
<circle style="fill: var(--md-typeset-a-color)" cx="460" cy="86.9" r="4"/>
<circle style="fill: var(--md-typeset-a-color)" cx="485" cy="76.4" r="4"/>
<circle style="fill: var(--md-typeset-a-color)" cx="510" cy="68.9" r="4"/>
<circle style="fill: var(--md-typeset-a-color)" cx="535" cy="63.6" r="4"/>
<circle style="fill: var(--md-typeset-a-color)" cx="560" cy="59.7" r="4"/>
<circle style="fill: var(--md-typeset-a-color)" cx="585" cy="57" r="4"/>
<circle style="fill: var(--md-typeset-a-color)" cx="610" cy="55" r="4"/>
<rect style="fill: var(--md-accent-fg-color)" x="418.5" y="106.8" width="8" height="8"/>
<rect style="fill: var(--md-accent-fg-color)" x="481" y="72.4" width="8" height="8"/>
<rect style="fill: var(--md-accent-fg-color)" x="543.5" y="57.5" width="8" height="8"/>
<rect style="fill: var(--md-accent-fg-color)" x="606" y="51" width="8" height="8"/>
<text class="mujou-note" x="610" y="206" text-anchor="end">時刻 →</text>
<circle style="fill: var(--md-typeset-a-color)" cx="60" cy="232" r="4"/>
<text class="mujou-note" x="70" y="236">ノード A（更新が速い）</text>
<rect style="fill: var(--md-accent-fg-color)" x="216" y="228" width="8" height="8"/>
<text class="mujou-note" x="230" y="236">ノード B（更新が遅い）</text>
<line class="mujou-lane" style="fill: none; stroke-dasharray: 4 4" x1="380" y1="232" x2="410" y2="232"/>
<text class="mujou-note" x="416" y="236">連続時間の解</text>
</svg>
</figure>

=== "避ける"

    ```python
    # 1 回の更新幅を固定する: 更新が速いノードほど速く変化する
    self.x += 0.001 * (u - self.x) / self.tau

    # dt を切り捨てる: 切り捨てた分の時間が失われ、連続時間の解からずれる（例外は下の「長い dt でも安定に保つ」を参照）
    self.x += min(dt, 0.001) * (u - self.x) / self.tau
    ```

=== "こう書く"

    ```python
    # dt に比例させる。dx/dt = f(x) に対する最も単純な更新は陽的 Euler 法 x += dt * f(x)
    self.x += dt * (u - self.x) / self.tau
    ```

### 長い `dt` でも安定に保つ {#stability}

| 条件                                   | 方法                                                                                                             | 例                                                                                         |
| -------------------------------------- | ---------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| 厳密解がある場合                       | 厳密解で `dt` 分進める                                                                                           | `Leaky`（下式）                                                                            |
| 厳密解がない場合                       | 1 回の `on_update` 内で、安定な刻み幅以下になるよう `dt` を `n` 個のステップに分割して `n` 回更新する            | [4. ノード内で学習する](4-learn-in-a-node.md#learn-by-time)                                |
| 他ノードとの結合により不安定になる場合 | 時間が失われるのを許容し、使用する `dt` に上限を設ける。受信値は `dt` の間一定のため、刻みを分割しても安定しない | `mujou.pc` 各ノードの `max_dt`（[TimeConstants](../topics/pc-concepts.md#time-constants)） |

$$
x \leftarrow x + \left(1 - e^{-\Delta t / \tau}\right)(u - x)
$$

`Leaky` はこの式で更新する。$u$ が一定の間は厳密解となり、係数 $1 - e^{-\Delta t / \tau}$ は任意の `dt` で 1 未満であるため $x$ は $u$ をオーバーシュートしない。

### ノイズを加える場合 {#noise}

連続時間の更新にノイズを加えるときは、変化量を `dt` に、ノイズの標準偏差を $\sqrt{dt}$ に比例させる。これにより、結果がノードの更新頻度に依存しなくなる。

## 状態 {#state}

テンソル属性（`self.x`）は自動的に状態に含まれ、引数から設定した値（`self.tau`）は含まれない（[何が状態になるか](6-save-and-resume.md#custom-state)）。

=== "避ける"

    ```python
    # 新しいテンソルを再代入: optimizer などの参照が古いテンソルを指したまま残る
    self.x = self.x + (1 - math.exp(-dt / self.tau)) * (u - self.x)
    ```

=== "こう書く"

    ```python
    self.x += (1 - math.exp(-dt / self.tau)) * (u - self.x)  # インプレースで更新する（+=、copy_ など）
    ```

## 周期 {#period}

| 状況                                                     | 周期の決め方                                                                           |
| -------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| 下流から見た遅延（最大約 1 周期）を小さく抑える場合      | 時定数より十分短く設定する。`Leaky` の既定値は `tau` より短い 1 ms                     |
| 周期を持つノード（センサーなど）から入力を受けるチェーン | 下流ノードの周期は入力側の周期以下にする。次の入力が到着するまで同じ値を読み続けるため |
| 待機してはならないノード                                 | `period=0.0`                                                                           |

`period=0.0` のノードは CPU コアを 1 つ使い切る（[`Node`][mujou.Node]）。

## 2 つ直列につなぐ {#chain}

```python
--8<-- "examples/leaky.py:chain"
```

入力を 0 から 1 に切り替えると、厳密解では `a` が $1 - e^{-t/\tau}$ で立ち上がり、`b` が $1 - e^{-t/\tau}(1 + t/\tau)$ でさらに遅れて追従してどちらも 1 に近づく。

```python
--8<-- "examples/leaky.py:main"
```

```sh
uv run python examples/leaky.py
```

マシンの負荷が高いと、入力の切り替え後にノードがまだ値を送信しておらず、出力時刻と `start` の差が負になることがある。その場合は切り替え前の厳密解 0 と比較する。

## 次へ

- このノードの決定的なテスト: [3. ノードをテストする](3-test.md)
- Port の詳細（spec、初期値、値の組）: [Port と Channel](../topics/ports.md)
- ノードの seed、デバイス、スレッド: [スレッドとデバイス](../topics/threads-and-devices.md)
