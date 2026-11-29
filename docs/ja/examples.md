# 💡 サンプル

サンプルはすべてリポジトリの `examples/` にあり、各ページは該当ファイルをそのまま取り込んでいるため、掲載コードはそのまま実行できる。

```mermaid
flowchart LR
    subgraph T["チュートリアル（1 → 6）"]
        direction LR
        q["quickstart.py"] --> l["leaky.py"] --> t["test_leaky.py"] --> o["online_learning.py"] --> p["pc_regression.py"] --> s["save_and_restore.py"]
    end
    subgraph U["トピック「更新則」"]
        f["feedback_alignment.py"]
    end
    subgraph P["トピック「PC-ALM」"]
        m["pc_merge.py"]
    end
    subgraph B["トピック「PC-ALM の実験」"]
        b["mnist/<br>cifar10/"]
    end
    o --> f
    p --> m
    p --> b
```

## やりたいことから探す {#by-goal}

| やりたいこと                                                 | プログラム              | 主な API                                                                                                               | 解説ページ                                             |
| ------------------------------------------------------------ | ----------------------- | ---------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| とにかく 1 つ動かす                                          | `quickstart.py`         | [`run`][mujou.run]、[`write`][mujou.Run.write]、[`wait_for`][mujou.Run.wait_for]                                       | [1. ネットワークを実行する](tutorial/1-run.md)         |
| ネットワークを分岐・合流させる                               | `branching.py`          | [`Port`][mujou.Port]、[`MultiPort`][mujou.MultiPort]、[`Channel`][mujou.Channel]、[`send_to`][mujou.MultiPort.send_to] | [Port と Channel](topics/ports.md#fan-out)             |
| 連続時間で状態が変化するノードを書く                         | `leaky.py`              | [`on_update`][mujou.Node.on_update]                                                                                    | [2. ノードを書く](tutorial/2-node.md)                  |
| ノードを決定的にテストする                                   | `test_leaky.py`         | [`run_manually`][mujou.run_manually]、[`step`][mujou.ManualRun.step]                                                   | [3. ノードをテストする](tutorial/3-test.md)            |
| ノード内の BP でストリームから学び続ける                     | `online_learning.py`    | PyTorch の autograd                                                                                                    | [4. ノード内で学習する](tutorial/4-learn-in-a-node.md) |
| 自作の更新則でノードをまたいで学習する                       | `feedback_alignment.py` | [`pc.clock.LearnClock`][mujou.pc.clock.LearnClock]                                                                     | [更新則](topics/update-rules.md)                       |
| PC-ALM による回帰を数十行で学習する                          | `pc_regression.py`      | [`pc.Chain`][mujou.pc.Chain]、[`pc.show`][mujou.pc.show]                                                               | [5. PC-ALM で学習する](tutorial/5-learn-with-pc.md)    |
| 2 入力の PC-ALM ノードを自作する                             | `pc_merge.py`           | [`pc.functional`][mujou.pc.functional]、`pc.clock.LearnClock`                                                          | [PC-ALM](topics/pc.md#own-node)                        |
| PC-ALM で MNIST を学習し BP と比較する                       | `mnist/`                | `pc.Chain`                                                                                                             | [PC-ALM の実験](topics/pc-benchmarks.md#mnist)         |
| GPU 上の ResNet で CIFAR-10 を学習し BP と比較する           | `cifar10/`              | `pc.Chain`、[`pc.optim.AdamW`][mujou.pc.optim.AdamW]                                                                   | [PC-ALM の実験](topics/pc-benchmarks.md#cifar-10)      |
| 状態を保存して続きから再開する                               | `save_and_restore.py`   | [`Run.state_dict`][mujou.Run.state_dict]、`run(..., state=...)`                                                        | [6. 保存と再開](tutorial/6-save-and-resume.md)         |
| 複数のネットワークをまとめて実行する                         | `group.py`              | [`Group`][mujou.Group]                                                                                                 | [Group](topics/groups.md)                              |
| 新しい出力を追い続ける（途中の値はスキップされる場合がある） | `subscribe.py`          | [`subscribe`][mujou.Run.subscribe]                                                                                     | [ホストの入出力](topics/host-io.md#read)               |
| 実行専用のタイマー、時間スケール、複数実行の一時停止を使う   | `timers.py`             | [`Timer`][mujou.time.Timer]、[`Timestamp`][mujou.time.Timestamp]                                                       | [時間](topics/time.md)                                 |
| 計算能力の上限でネットワークをシミュレーションする           | `simulation.py`         | `run_manually`、`step`                                                                                                 | [シミュレーション](topics/simulation.md)               |
| ノードで例外が発生したときの挙動を確認する                   | `errors.py`             | [`NetworkError`][mujou.NetworkError]                                                                                   | [例外と終了](topics/errors.md)                         |
| ネットワークのグラフを描画してブラウザで開く                 | `visualize.py`          | [`viz.to_html`][mujou.viz.to_html]                                                                                     | [ネットワークの可視化](topics/visualize.md)            |

## 実行方法 {#run}

[ソースからビルドした](install.md#source)環境で、リポジトリのルートから `uv run python` を使って実行する。

```sh
uv run python examples/quickstart.py
uv run python examples/mnist/main.py
uv run python examples/cifar10/main.py
```

| プログラム                  | 実行時間                                    | 初回ダウンロード      | GPU         |
| --------------------------- | ------------------------------------------- | --------------------- | ----------- |
| `mnist/` と `cifar10/` 以外 | 15 秒以内                                   | —                     | 不要        |
| `mnist/`                    | 既定の 3 epoch で約 2 分                    | MNIST（約 11 MB）     | 不要        |
| `cifar10/`                  | 既定の 3 epoch で約 4 分（RTX 4090 の場合） | CIFAR-10（約 160 MB） | CUDA が必要 |
