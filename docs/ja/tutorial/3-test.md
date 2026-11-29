# 🧪 3. ノードをテストする

[2. ノードを書く](2-node.md) の `Leaky` を [`mujou.run_manually`][mujou.run_manually] でテストする。この実行は [`step`][mujou.ManualRun.step] でのみ進む仮想時間上で動作する（[2 つの実行方法](../topics/simulation.md#two-ways)）。

## テスト {#test}

```sh
uv run pytest examples/test_leaky.py
```

```python
--8<-- "examples/test_leaky.py:test"
```

出力は同じ係数で計算した厳密解と比較する。手動実行には実時間が関与しないため、出力時刻はちょうど `steps` ミリ秒（`t.ns == steps * 1_000_000`）になる。

期待値をノードと同じ演算・同じ順序で計算すれば、`assert_close` の代わりに `torch.equal` でビット単位で比較できる（次節のテスト）。

## 更新順序 {#order}

```python
--8<-- "examples/test_leaky.py:chain"
```

`step(h, net.a, net.b)` は指定した順にノードを更新するため、`b` は同一ステップ内で `a` が送信した値を読み取る。一方、`step(h)` では全ノードがステップ開始時の値を読み取る（[2 種類のステップ](../topics/simulation.md#steps)）。

## 保存と復元 {#restore}

```python
--8<-- "examples/test_leaky.py:restore"
```

途中で状態を取得して新しいインスタンスで再開した結果は、中断せず継続した結果とビット単位で一致する。

## 例外 {#exceptions}

=== "避ける"

    ```python
    with mujou.run_manually(net) as run:
        with pytest.raises(NetworkError):
            run.step(0.001)  # ここでノードが ValueError を送出する
    # with ブロック終了時の shutdown が同じ NetworkError を再送出する
    ```

=== "こう書く"

    ```python
    from mujou import NetworkError

    with pytest.raises(NetworkError) as info, mujou.run_manually(net) as run:
        run.step(0.001)  # ここでノードが ValueError を送出する
    assert isinstance(info.value.__cause__, ValueError)
    ```

`step` だけでなく `with` ブロックを抜ける際の `shutdown` も [`NetworkError`][mujou.NetworkError] を送出するため、`pytest.raises` は `run_manually` と同じ `with` 文に並べてブロック全体を囲む。

## 次へ

- 学習するノード: [4. ノード内で学習する](4-learn-in-a-node.md)
- 決定性の条件（乱数、共有オブジェクト、複数の実行）: [シミュレーション](../topics/simulation.md#determinism)
