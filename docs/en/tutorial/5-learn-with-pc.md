# 🧠 5. Learn with PC-ALM

[`mujou.pc`][mujou.pc] splits a PyTorch model into nodes and learns it with PC-ALM (Augmented Lagrangian Predictive Coding, <https://pub.sakana.ai/pc-alm/>). Each node holds a part of the model and learns from its neighbors' messages only. This page learns a regression with `pc.Chain`. It builds on [4. Learn in a Node](4-learn-in-a-node.md).

## The program {#program}

The chain learns $y = \sin(2 x_1)\cos(x_2)$ from a stream of batches of 32 samples, and the loss before learning falls from about 0.4 to below 0.01.

```sh
uv run python examples/pc_regression.py
```

```text
batch   1: loss 0.4157 (the mean of the last 1)
batch  50: loss 0.1686 (the mean of the last 50)
...
batch 300: loss 0.0043 (the mean of the last 50)
```

## The chain {#chain}

```python
--8<-- "examples/pc_regression.py:chain"
```

```mermaid
flowchart LR
    H1["Host"] -->|"pc.msg.Sample"| I["input<br/>pc.Input"]
    I -->|"activity (forward)"| L0["layer0<br/>pc.Layer<br/>Linear(2, 64) + Tanh"]
    L0 -->|"activity (forward)"| L1["layer1<br/>pc.Layer<br/>Linear(64, 64) + Tanh"]
    L1 -->|"activity (forward)"| O["output<br/>pc.Output<br/>Linear(64, 1) + loss"]
    O -->|"pc.msg.Prediction"| H2["Host"]
    O -.->|"g_in (gradient, back)"| L1
    L1 -.->|"g_in (gradient, back)"| L0
    L0 -.->|"g_in (gradient, back)"| I
```

The `batch=B` of [`pc.Chain`][mujou.pc.Chain] is the shape the specs of `x` and `y` start with; given the same `B`, `loss` returns the loss of each sample, of shape `(B,)` ([The batch](../topics/pc.md#batch)).

## Choosing the values {#values}

| Value                        | What it sets                                                             | Here                                                                  | How to choose                                                        |
| ---------------------------- | ------------------------------------------------------------------------ | --------------------------------------------------------------------- | -------------------------------------------------------------------- |
| `tau`                        | How fast the activities `h`, the duals `lam` and the deviations `r` move | `pc.TimeConstants(h=4e-3, lam=2e-3, r=4e-3)`                          | [Choosing the time constants](../topics/pc.md#choose-time-constants) |
| `optimizer`                  | How fast the weights move                                                | `pc.optim.SGD(tau=SHOWN / 0.3)`: a learning rate Δt/τ = 0.3 per batch | [Choosing the optimizer](../topics/pc.md#optimizer)                  |
| `learn_interval`             | When to learn while a batch is shown                                     | `0.75 * SHOWN`: after 24 ms from the write                            | [Choosing the time constants](../topics/pc.md#choose-time-constants) |
| How long to show (`seconds`) | How long each batch is shown                                             | `SHOWN = 0.032`                                                       | [Choosing the time constants](../topics/pc.md#choose-time-constants) |

While this example shows one batch for 32 ms (`SHOWN`), each node updates every `tau.period` = 2 ms. Each node learns once at the first update after `learn_interval` = 24 ms has passed since the write, and `pc.show` returns at 32 ms (see [Choosing the time constants](../topics/pc.md#choose-time-constants) for the timeline).

The weights are set when the modules are made (here by `torch.manual_seed(0)` in the host, before the run); the nodes of `mujou.pc` do not initialize them again.

## Show and learn {#show}

```python
--8<-- "examples/pc_regression.py:run"
```

[`pc.show`][mujou.pc.show] returns the prediction made before any node learned from the batch, so the example's loss is the loss on data the chain has not seen yet.

=== "Learn"

    ```python
    every = torch.ones(B, dtype=torch.bool)
    sample = pc.msg.Sample(x=x, y=y, mask=every, reset=every)
    ```

=== "Evaluate"

    ```python
    every = torch.ones(B, dtype=torch.bool)
    none = torch.zeros(B, dtype=torch.bool)
    sample = pc.msg.Sample(x=x, y=y, mask=none, reset=every)  # no weight moves
    ```

With every `mask` False, the same running chain evaluates without learning; there is no inference mode to switch to. This example draws each batch afresh, so no sample continues the one before, and `reset=every` (all True) makes the nodes set the `r` and `lam` they held for the previous batch back to 0 ([Starting anew](../topics/pc.md#reset)).

A node's state can be taken by its path, as `run.state_dict()["nodes"]["layer0"]["state"]` at the end of the example; its keys are in [`pc.Layer`][mujou.pc.Layer].

## Next

- How the parts connect, and what a node does in one update: [How mujou.pc Works](../topics/pc-concepts.md)
- How to choose the values, the pitfalls, and nodes of your own: [PC-ALM](../topics/pc.md)
- Comparing with BP on MNIST and CIFAR-10: [PC-ALM Benchmarks](../topics/pc-benchmarks.md)
