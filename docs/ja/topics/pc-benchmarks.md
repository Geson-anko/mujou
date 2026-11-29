# 📊 PC-ALM の実験

`examples/mnist/` と `examples/cifar10/` で [`pc.Chain`][mujou.pc.Chain] を学習させ、同一の初期重み・バッチを用いる BP と比較した結果と、ネットワークの分割粒度や `cuda_graph` が速度に与える影響を示す。

## MNIST {#mnist}

```mermaid
flowchart LR
    I["input<br/>784"] --> L0["layer0<br/>784 → 256、ReLU"] --> L1["layer1<br/>256 → 256、ReLU"] --> O["output<br/>256 → 10<br/>交差エントロピー"]
```

| 結果（seed 0）            | PC-ALM                                    | BP     |
| ------------------------- | ----------------------------------------- | ------ |
| 3 epoch 後のテスト精度    | 97.69%                                    | 97.53% |
| prequential 精度          | 全 epoch で BP との差が 0.11 ポイント以内 | —      |
| 1 バッチの計算時間（CPU） | BP の約 40 倍                             | —      |

```sh
uv run python examples/mnist/main.py            # 3 epoch、約 2 分
uv run python examples/mnist/main.py --epochs 1 --watch
```

```python
--8<-- "examples/mnist/main.py:chain"
```

```python
--8<-- "examples/mnist/main.py:run"
```

| 用語・オプション           | 意味                                                                                                                                                                             |
| -------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| prequential 精度（学習中） | 各バッチに対する初回予測（[`pc.show`][mujou.pc.show] の戻り値）で計測する未知データへの予測精度                                                                                  |
| テスト精度                 | ホストが全 `mask` を False にしてテストバッチを提示するため、どのノードも学習しない。評価には元の `mask` を保持して使用する。切り替える推論モードはない                          |
| 最後のバッチ               | `data.batches` は全バッチのサイズを spec に揃えるため、最終バッチの不足分を `mask` が False のゼロでパディングする。正解数の集計対象は元の `mask` が True のサンプルのみ         |
| `--watch`                  | 各ノードの `dt` を計測し（`watch.py`）、更新が中央値で 1.5 周期・99% 点で 2 周期を超えると警告する。`--time-scale 2` でも更新の 99% が 1.25 周期以内に収まり、同じ精度が得られた |

| ファイル     | `mnist/`                            | `cifar10/`                                           |
| ------------ | ----------------------------------- | ---------------------------------------------------- |
| `main.py`    | エントリポイント                    | エントリポイント                                     |
| `data.py`    | データの読み込み                    | データの読み込みと拡張                               |
| `metrics.py` | 計測                                | 計測                                                 |
| `bp.py`      | BP ベースラインの学習               | BP ベースラインの学習                                |
| `watch.py`   | 各ノードの `dt` の計測（`--watch`） | —                                                    |
| `resnet.py`  | —                                   | ネットワーク構築と少ないノード数に分割する理由の説明 |

`data.py`・`metrics.py`・`bp.py` は `mujou.pc` に依存しない。データは通常のテンソル、BP ベースラインは純粋な PyTorch で記述している。

## CIFAR-10 {#cifar-10}

```mermaid
flowchart LR
    I["input"] --> L0
    subgraph R["ResNet-20（CUDA 上）"]
        direction LR
        L0["layer0<br/>stem と第 1 ステージ"] --> L1["layer1<br/>第 2 ステージ"] --> L2["layer2<br/>第 3 ステージ"] --> O["output<br/>head"]
    end
```

| 結果（seed 0）            | PC-ALM | BP      |
| ------------------------- | ------ | ------- |
| 3 epoch 目の prequential  | 57.11% | 55.91%  |
| 3 epoch 後のテスト        | 59.47% | 61.76%  |
| 10 epoch 目の prequential | 73.05% | 73.20%  |
| 10 epoch 後のテスト       | 73.90% | 74.35%  |
| 1 epoch あたりの時間      | 48 秒  | 8〜9 秒 |

学習率を減衰させないため、テスト精度は両者とも epoch ごとに数ポイント変動する。また GPU の計算結果は実行ごとにビット単位では一致しない。

```sh
uv run python examples/cifar10/main.py              # 3 epoch、RTX 4090 で約 4 分
uv run python examples/cifar10/main.py --epochs 10  # 約 13 分
```

```python
--8<-- "examples/cifar10/main.py:chain"
```

| 設定                 | 内容                                                                                                                                                                                            |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ステージごとのノード | ノード内部では autograd がモジュール（ブロック・スキップ接続・活性化関数を含む）を微分（BP）し、ノード間は PC-ALM のメッセージのみが伝播する                                                    |
| 1 バッチに 12 周期   | 32 サンプルのバッチを 12 周期ずつ提示し、その 0.9 倍の時点で学習する。`Input` から `Output` までの credit の往復は最大 8 周期                                                                   |
| GPU で実時間の 2 倍  | `device="cuda"`（[メッセージの経路](threads-and-devices.md#message-paths)）。`tau.h` は 10 ms のためタイマー上の周期は 5 ms、`--time-scale 2` により実時間では 2.5 ms。更新間隔は平均 1.00 周期 |
| バッチは 32          | 1 回の更新コストは 32 サンプルでも 128 サンプルでもほぼ同等。大バッチ化の恩恵は BP の方が大きい                                                                                                 |
| AdamW                | [optimizer の選び方](pc.md#optimizer) の換算で Adam の `lr` から設定する。BP ベースラインも同一の `pc.optim.AdamW` をモデル全体に適用し、1 バッチに 1 回、提示時間分だけステップを進める        |
| GroupNorm            | BatchNorm の代替。移動統計量も切り替えるモードもなく、パディングを含めバッチ内のサンプルは互いに影響しない                                                                                      |

## ノードの数と周期 {#node-count}

GPU 1 枚ではネットワークの分割粒度によらず全ノード 1 周期あたりのコストがほぼ同じで、CPU からのカーネル起動が律速となる（1 回の更新に約 1.7 ms）。

| 分割単位             | ノード数 | バッチ | 1 バッチの周期 | 周期                           | 結果                                                               |
| -------------------- | -------- | ------ | -------------- | ------------------------------ | ------------------------------------------------------------------ |
| ステージごと（既定） | 5        | 32     | 12             | タイマーで 5 ms、実時間 2.5 ms | [CIFAR-10](#cifar-10) の結果                                       |
| 残差ブロックごと     | 11       | —      | 24             | 実時間 2.5 ms                  | ノードが周期に追いつかなかった                                     |
| 残差ブロックごと     | 11       | 128    | —              | 5 ms                           | 3 epoch 目は prequential 53.94%、テスト 57.67%。時間は BP の 17 倍 |

## cuda_graph {#cuda-graph}

```python
layer = pc.Layer(stage, act_spec=spec, tau=tau, optimizer=optimizer, learn_interval=learn_interval, device="cuda", cuda_graph=True)
```

GPU で小さいバッチを扱う [`pc.Layer`][mujou.pc.Layer] の更新は CPU からのカーネル起動が律速となる。`cuda_graph=True` で vector-Jacobian product（VJP）を CUDA graph から再生すると、ViT の vision ステージ・1 サンプル（RTX 4090）で実行時間が 2.06 ms から 0.47 ms に短縮された。
