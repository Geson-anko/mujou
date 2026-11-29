# 🧵 スレッドとデバイス

```mermaid
flowchart LR
    R["mujou.run"] --> P["ワーカープール<br/>（workers 本）"]
    R --> D["専用スレッド<br/>（ノードごとに 1 本）"]
    P -->|"ノードを分担"| N1["ノード"]
    P --> N2["ノード"]
    P --> N3["ノード"]
    D --> N4["dedicated_thread=True<br/>のノード"]
```

## ワーカー {#workers}

各ワーカーは期限が早い順に更新予定を取り出し、hook を 1 回実行するごとに次の予定へ移る。ノードごとにスレッドを立てないため、ノードが多くてもスレッド数は少なく抑えられ、OS のスレッド切り替えに時間を取られない。ワーカー数と既定値は [`mujou.run`][mujou.run] の `workers` を参照。

??? question "GIL が有効なとき、既定値が半分なのはなぜか"

    GIL が有効な場合（GIL ありビルド、または free-threaded ビルドで `PYTHON_GIL=1` を指定した場合）、Python コードを同時に実行できるのは 1 スレッドのみで、ノードが並列実行できるのは torch の演算中に限られる。CPU 数の半分を超えてワーカーを増やしても主に GIL の奪い合いになるため、既定値は半分としている。Python 処理が大半を占めるノードであれば、さらに減らしても速度はほとんど変わらない。

## 専用スレッド {#dedicated}

hook がデバイス・ソケット・lock の待機でブロックするノードや、`on_start` で 1 回だけ設定するスレッド固有の状態に依存するノードには [`dedicated_thread=True`][mujou.Node.dedicated_thread] を指定する。

```python
class Camera(Node):
    def __init__(self) -> None:
        super().__init__(period=1 / 30, dedicated_thread=True)
```

## スレッドごとの設定 {#per-thread}

| 設定                                                                     | ワーカー上での挙動                                                                                                        | 書き方                           |
| ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------- | -------------------------------- |
| `threading.local`・`threading.current_thread()`・`threading.get_ident()` | hook ごとに変わりうる                                                                                                     | 1 回だけ設定するなら専用スレッド |
| torch のスレッドごとの設定（`torch.autocast`、勾配記録など）             | 戻さないと同一ワーカー上の次のノードへ漏れる                                                                              | hook 内の `with` に限定          |
| `contextvars`                                                            | 保持される。各ノードは専用の `contextvars.Context` で hook を実行する（空から始まり、ホストのコンテキストは引き継がない） | そのまま使用可能                 |
| 現在の CUDA デバイスとストリーム                                         | CUDA ノードの各 hook 実行前に mujou が設定（mujou 自身が設定するのはこれのみ）                                            | —                                |

=== "避ける"

    ```python
    @override
    def on_update(self, dt: float) -> None:
        super().on_update(dt)
        torch.set_grad_enabled(False)  # 戻さないと同一ワーカーの次のノードに漏れる
        ...
    ```

=== "こう書く"

    ```python
    @override
    def on_update(self, dt: float) -> None:
        super().on_update(dt)
        with torch.no_grad():  # hook を抜ける前に元に戻る
            ...
    ```

## seed と乱数 {#seed}

`seed` で再現できるのはノード自身の乱数生成器 [`self.generator`][mujou.Node.generator] のみのため、`nn.Linear` などもこの生成器で初期化し直す（既定の初期化では全ノード共有の生成器が使われる）。

=== "避ける"

    ```python
    super().__init__(seed=0)
    torch.manual_seed(0)  # 他のノードの乱数まで変わる
    self.model = nn.Linear(4, 2)  # 全ノードが共有する生成器で初期化される
    ```

=== "こう書く"

    ```python
    super().__init__(seed=0)
    self.model = nn.Linear(4, 2)
    nn.init.normal_(self.model.weight, std=0.1, generator=self.generator)
    nn.init.zeros_(self.model.bias)
    ```

## デバイス {#devices}

受信メッセージはノードの [`device`][mujou.Node.device] に届くため、テンソルは `device=self.device` で確保する。CUDA ノードから取得した状態ツリーは CUDA ノードにのみ復元できる（GPU 搭載の別マシンでも可能。理由は [`Node.load_state_dict`][mujou.Node.load_state_dict] を参照）。

### CUDA ノードに対する mujou の処理 {#cuda}

各 CUDA ノードは専用ストリームを持ち、切り替えと待ち合わせは mujou が行うため、ノード側で同期処理を書く必要はない。ワーカーは次の順で hook を実行する。

1. ノードのデバイスと専用ストリームを設定
2. `on_update(dt)` を実行し、専用ストリームへ演算を投入
3. 投入した処理の完了を待機し、完了後に次の処理へ移行

状態取得前後の待機は mujou 独自のスレッドが行うため、ワーカーは待たない。

### メッセージの経路 {#message-paths}

CUDA ノードが自デバイス上のテンソルを送信した場合、受信先に応じて次のように転送される。

| 送信元 → 受信先                  | Port での保持と転送経路                                                                                                            |
| -------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| CUDA ノード → CUDA ノード        | ノードのストリームでコピーしてデバイス上に保持し、ホストメモリを経由せずデバイス間転送（ピアアクセス不可時はドライバが中継しうる） |
| CUDA ノード → CPU ノード・ホスト | 読み取り時に CPU へコピー（CUDA ノードも読む Port では送信側デバイス上に保持）                                                     |

規則の全体は [`Port.send`][mujou.Port.send]、ホストからの書き込みは [`Run.write`][mujou.Run.write] を参照。別デバイス上の CUDA ノードからメッセージを受信するノード（CPU ノードや別 GPU のノード）は、そのデバイス上の専用ストリームでコピーを行い、mujou はこのストリームも各 hook 内で現在のストリームに設定する。CUDA ノードから受信しない CPU ノードは CUDA に触れず、ワーカーに残った CUDA ノードのストリームも使わない。

### 同期とストリーム {#streams}

=== "避ける"

    ```python
    torch.cuda.synchronize()  # デバイス全体を待機（他ノードの処理も含む）
    ```

=== "こう書く"

    ```python
    torch.cuda.current_stream().record_event().synchronize()  # 自分のストリームのみ
    ```

ストリームはデバイスごとに 32 本のプールから割り当てられ、ノード自身のストリームと別デバイスから読み取るノードのコピー用ストリームがこれに含まれる。32 本を超えると一部のノードがストリームを共有する。結果は正しいまま保たれるが、送信側と同じストリームを共有する受信側は送信後に積まれた処理の完了も待つため遅くなる場合がある（CPU ノードの場合はホスト上でも待機する）。

!!! tip "CUDA のテンソルとモジュールは `on_start` で作成する"

    `mujou.run` はノード起動前にホストのストリームを同期するため、`__init__` で CUDA 上に作成しても動作はするが、作成は `on_start` 以降に行うのが望ましい。PyTorch のキャッシュアロケータはメモリを確保した時点のストリームに紐付けるため、`__init__` で確保したメモリはホストのストリームに紐付いたままとなる。ノードがそのテンソルを破棄すると、ノードの計算が終わる前にホスト側のメモリ確保に再利用されうる。復元時には `on_start` の後に状態が読み込まれるため、ここで作成した状態も復元される。

    === "避ける"

        ```python
        def __init__(self) -> None:
            super().__init__(device="cuda:0")
            self.w = torch.zeros(256, 256, device=self.device)  # ホストのストリームに紐付く
        ```

    === "こう書く"

        ```python
        @override
        def on_start(self) -> None:
            super().on_start()
            self.w = torch.zeros(256, 256, device=self.device)  # ノードのストリームで確保
        ```

## プロセス全体の設定 {#process-settings}

プロセス全体で共有される設定はノード内で変更せず、ホスト側で `mujou.run` の前に 1 回だけ設定する。

| 種類                 | 設定・操作                                                                                 |
| -------------------- | ------------------------------------------------------------------------------------------ |
| 乱数                 | `torch.manual_seed` と既定の乱数生成器                                                     |
| torch の動作         | `torch.set_num_threads`、`torch.use_deterministic_algorithms`、`torch.backends.*` のフラグ |
| デバイス全体への操作 | `torch.cuda.synchronize()`、`torch.cuda.empty_cache()` など                                |

```python
--8<-- "examples/online_learning.py:threads"
```

!!! tip "スレッド数の目安"

    **（ワーカー数 ＋ `dedicated_thread=True` のノード数）× `n` ≦ 物理コア数**

    `n` は `torch.set_num_threads(n)` の値。小さな行列を扱うノードが多い場合は `n = 1` で十分。
