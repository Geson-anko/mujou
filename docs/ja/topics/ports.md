# 🔌 Port と Channel

## Port の種類 {#kinds}

| 種類                           | 接続相手                                    | `recv()` の戻り値                  |
| ------------------------------ | ------------------------------------------- | ---------------------------------- |
| [`Port`][mujou.Port]           | 受信する場合は最大 1 つ、送信専用なら任意数 | 値                                 |
| [`MultiPort`][mujou.MultiPort] | 同じ役割の接続相手を任意数                  | `connect` 順の `dict[Channel, 値]` |

役割の異なる入力（入力と教師信号、予測と誤差など）は、役割に応じた名前の別個の `Port` で受ける。`MultiPort` は、ノードが同じ方法で集約する同一役割の接続相手に使う。

=== "避ける"

    ```python
    class Bad(Node):
        prev = Port(recv=VECTOR)  # クラス属性はクラス定義時に TypeError

        def __init__(self) -> None:
            super().__init__()
            self.inputs = [Port(recv=VECTOR), Port(recv=VECTOR)]  # リストは実行時に TypeError
    ```

=== "こう書く"

    ```python
    class Good(Node):
        def __init__(self) -> None:
            super().__init__()  # Port はこの後に宣言する
            self.a = Port(recv=VECTOR)  # 1 つずつ属性に代入
            self.b = Port(recv=VECTOR)
            self.many = MultiPort(recv=VECTOR)  # 同じ役割の接続相手を任意数
    ```

## spec {#spec}

| spec                                                                                                                             | 用途                                                | 初期値                                 |
| -------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------- | -------------------------------------- |
| [`TensorSpec`][mujou.TensorSpec]                                                                                                 | 活動や誤差などの単一テンソル                        | ゼロ                                   |
| [`IntSpec`][mujou.IntSpec]・[`FloatSpec`][mujou.FloatSpec]・[`BoolSpec`][mujou.BoolSpec]・[`TimestampSpec`][mujou.TimestampSpec] | 回数・フラグ・時刻                                  | `0`・`0.0`・`False`・`Timestamp(ns=0)` |
| [`DictSpec`][mujou.DictSpec]                                                                                                     | 入力と目標のように同時に届ける値の組（`TypedDict`） | キーごとの初期値                       |

回数・フラグ・時刻はテンソルに格納せず、スカラー spec で Python スカラーとして送受信する。受信側は `int(...)` で取り出さずにそのまま使える。

### 組になる値は DictSpec で {#pairs}

2 つの Port の値は別々に届くため、一方の新しい値ともう一方の古い値を組み合わせて読むことがある。入力と目標のように組で扱う値は 1 つの `DictSpec` にまとめれば dict 全体が一度に届く。

```python
class Sample(TypedDict):
    x: torch.Tensor
    y: torch.Tensor


SAMPLE = DictSpec(Sample, x=TensorSpec((32, 4)), y=TensorSpec((32, 2)))

self.next = Port(send=SAMPLE)  # 送信側: self.next.send({"x": x, "y": y})
self.prev = Port(recv=SAMPLE)  # 受信側: sample = self.prev.recv(); sample["x"]
```

### 型注釈 {#typing}

Port の型は型チェッカーが spec から推論する。ヘルパー関数の引数など必要な場合のみ `Port[S, R]` や `MultiPort[S, R]`（`S` が送信、`R` が受信）と注釈する。省略した方向は `Never` になり、送信しない Port への `send` は型チェッカーが拒否する。任意の spec を受け取る関数は [`MessageSpec`][mujou.MessageSpec] で注釈する。

```python
def mean_of(port: MultiPort[Never, torch.Tensor]) -> torch.Tensor:
    return torch.stack(list(port.recv().values())).mean(0)
```

## Port の接続 {#connect}

[`connect`][mujou.Port.connect] は Port 同士のみを接続し、ノードとネットワークは `connect` を持たない。ノードは入出力を多く持つ場合があるため、両方の Port を明記すると経路が読みやすい。
循環（`mujou.pc` のノードは双方向 Port で循環を作る）や同一ノードの Port 同士の接続も可能。実行対象のツリー外の Port と接続されている場合、[`mujou.run`][mujou.run] は `ValueError` を送出する。

## fan-out と合流 {#fan-out}

```mermaid
flowchart LR
    IN(["入力 x"]) --> SH["shift<br/>x + 1"]
    SH -->|"同じ値を両方へ"| D["double<br/>2x"]
    SH --> SQ["square<br/>x²"]
    D --> SUM["sum（MultiPort）<br/>Channel ごとの最新値を加算"]
    SQ --> SUM
    SUM --> OUT(["出力 y = 2(x + 1) + (x + 1)²"])
```

```python
--8<-- "examples/branching.py:fan-out"
```

値の集約方法（加算、平均、接続相手ごとの重み付け）は受信側ノードが決める。

### 接続相手ごとに扱いを変える {#per-channel}

接続相手ごとに扱いを変える場合は、`connect` が返した Channel を受信側ノードの属性に保持し、`recv()` が返す dict のキーとして使う。

```python
# ネットワーク
self.sum.from_double = self.double.next.connect(self.sum.prev)

# 受信ノード（sum）
x = self.prev.recv()[self.from_double]
```

## 1 つの Channel に送信する {#send-to}

```mermaid
flowchart LR
    IN(["入力 x"]) --> SP["split（MultiPort）"]
    SP -->|"send_to(plus, x)"| P["pos<br/>relu"]
    SP -->|"send_to(minus, -x)"| N["neg<br/>relu"]
    P --> SUM["sum"]
    N --> SUM
    SUM --> OUT(["出力 y = relu(x) + relu(-x)<br/>（x の絶対値）"])
```

```python
--8<-- "examples/branching.py:send-to"
```

[`send_to`][mujou.MultiPort.send_to] に指定する Channel は、ネットワークが `connect` の戻り値をノードの属性へ代入して保持させる。Channel を保持する属性は状態に含まれない。

=== "避ける"

    ```python
    # connect の順を変えると、エラーを出さずに plus と minus が入れ替わる
    self.split.plus, self.split.minus = self.split.next.channels
    ```

=== "こう書く"

    ```python
    self.split.plus = self.split.next.connect(self.pos.prev)
    self.split.minus = self.split.next.connect(self.neg.prev)
    ```

## 新しい値か再読み取りか {#new-or-reread}

```python
value, t = self.prev.recv_with_time()
if t is not None and t != self.last_t:  # 前回の読み取り以降に新しい値が届いた
    self.last_t = t
```

送信側が最初の値を送信するまで、[`recv_with_time`][mujou.Port.recv_with_time] は初期値と時刻 `None` を返す。ホストが書き込む Port の初期値については [初期値](host-io.md#initial-values) を参照。
