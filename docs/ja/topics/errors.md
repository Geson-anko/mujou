# 🚨 例外と終了

## 1 つのノードの例外で全体が停止する {#stop}

ノードのいずれかの hook（`on_update`・`on_start`・`state_dict` などすべて）が例外を送出すると、実行全体が次の順序で停止する。

1. 例外をログに出力
2. 各ノードが実行中の hook を終えて停止し、他ノードを待たずに `on_exception()` を実行（例外を送出していないノードも対象）
3. 全ノードの `on_exception()` が戻った後、全ノードで `on_stop()` を実行（例外を送出したノードも含む）

ホストには最初の例外を `__cause__` とする [`NetworkError`][mujou.NetworkError] が送出される。

```python
--8<-- "examples/errors.py"
```

??? question "例外を送出したノードだけを停止しないのはなぜ？"

    例外を送出したノードだけを停止すると、隣接ノードが古い値を読み続け、気づかないうちに平衡から外れる。

## ホストが受け取る場所 {#where}

実行開始時（`on_start` など）の例外は `mujou.run` から、開始後の例外はホストが次に呼び出す [`Run`][mujou.Run] メソッドから [`NetworkError`][mujou.NetworkError] として送出される。待機するだけのホストは `run.timer.sleep` ではなく `run.join(timeout=...)` で待つ。

=== "避ける"

    ```python
    run = mujou.run(net)
    run.timer.sleep(10.0)  # ノードが例外を送出しても検知できない
    ```

=== "こう書く"

    ```python
    run = mujou.run(net)
    run.join(timeout=10.0)  # ノードの例外は NetworkError として届く（10 秒で停止しなければ TimeoutError）
    ```

## `on_exception` と `on_stop` {#hooks}

| hook                                        | 実装する処理                                     |
| ------------------------------------------- | ------------------------------------------------ |
| [`on_exception()`][mujou.Node.on_exception] | アクチュエータの安全停止など異常終了時の固有処理 |
| [`on_stop()`][mujou.Node.on_stop]           | I/O などのリソース解放（すべての終了時に実行）   |

`on_exception` は引数を取らないため、ノード側では停止原因を判別できない。原因に応じた対処はホストが `NetworkError` の `__cause__` を参照して行う。ノード内で例外に対処するには、対象の hook 内で `try` により捕捉する（捕捉した例外は実行を停止しない）。

## ログ {#logging}

ノードの例外は traceback 付きでログに出力される（logger 名とレベルは [`NetworkError`][mujou.NetworkError] を参照）。出力先は Python の `logging` で変更できる。[上記のプログラム](#stop) では `logging.basicConfig` の行で標準出力に出力している（未設定時は標準エラー出力）。

## 例外発生後の状態 {#state}

例外で終了した実行の状態は保持されない。保存したい状態は実行中（長時間の実行では定期的）に取得し、再実行するには新しいインスタンスを作成する。

## タイムアウト {#timeouts}

待機を伴う呼び出しの `timeout` がどの秒を基準に計測されるかは [時間の単位](time.md#units) の表で確認できる。

!!! warning "長い `on_update` は一時停止を遅らせる"

    1 回の `on_update` に時間がかかるノード（重い BP など）があると、各ノードが実行中の `on_update` を完了してから停止するため、状態取得のための一時停止が毎回遅れる。

## インタプリタの終了 {#exit}

インタプリタの終了時、Python はまず他の非 daemon スレッドの終了を待つ。それらが終了した後、mujou が実行を終了させ、全ノードの `on_stop()` が完了してからインタプリタが終了する。

なお、`subscribe` を反復処理する非 daemon スレッドはその実行が完了するまで終了しない。
