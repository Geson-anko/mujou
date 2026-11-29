# 🔥 4. Learn in a Node

This page writes a node that keeps learning, with backpropagation (BP, `loss.backward()`) inside itself, from a stream whose target changes while it runs. How far it learns is set by time, not by the number of batches. It builds on [2. Write a Node](2-node.md).

## The program {#program}

```mermaid
flowchart LR
    H1["Host"] -->|"a = 2.0, later −1.0<br/>(run.write)"| T["Teacher node<br/>8 samples of y = a x + 0.5<br/>period 10 ms"]
    T -->|"batch {x, y}<br/>every 10 ms"| L["Learner node<br/>period 5 ms"]
    L -->|"loss (before learning)"| H2["Host<br/>run.wait_for"]
```

```sh
uv run python examples/online_learning.py
```

```text
t = 0.48 s: loss = 0.000090  (learned a = 2.0)
t = 0.49 s: loss = 3.405589  (a changed at 0.48 s)
t = 0.97 s: loss = 0.000095  (learned a = -1.0)
the learner's weight = -0.988, bias = 0.498
```

## The learner {#node}

```python
--8<-- "examples/online_learning.py:node"
```

| How this example writes it                                                                                                                    | Why                                                                                                                 | More                                                                 |
| --------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| `model` and `generator` enter the state by themselves; `last` and `elapsed` are registered with [`register_state`][mujou.Node.register_state] | So that a resumed run continues learning where it left off                                                          | [Values of your own in the state](6-save-and-resume.md#custom-state) |
| The weights are initialized again from `self.generator`                                                                                       | The default initialization of `nn.Linear` draws from the global generator every node shares, and does not reproduce | [Seeds and random numbers](../topics/threads-and-devices.md#seed)    |
| It compares the time from [`recv_with_time`][mujou.Port.recv_with_time] with the last one, and learns once from each new batch                | The learner runs faster than the teacher and reads the same batch more than once                                    | [New value or re-read](../topics/ports.md#new-or-reread)             |
| Gradients come from plain PyTorch, and the graph stays inside one update                                                                      | A graph that crosses nodes breaks locality                                                                          | [Rules a node keeps](../concepts.md#rules)                           |

When `recv_with_time()` returns `None` (the initial value) or the same time as before, the learner skips learning and updates only when a batch with a new time arrives.

### Learn by time {#learn-by-time}

The learner does not take a fixed step per batch: it follows the gradient flow for the time `elapsed` since it last learned, so how far it learns depends on the time that passed, not on how often it runs (here `rate` = 5.0 and `MAX_STEP` = 0.01 s).

$$
\frac{dW}{dt} = -\text{rate}\,\frac{\partial L}{\partial W}
$$

The node splits `elapsed` into `n = max(1, ceil(elapsed / MAX_STEP))` equal steps and applies one step of explicit Euler per step (for example, 25 ms with `MAX_STEP` of 10 ms is split into 3 steps of about 8.3 ms each).

## The run {#run}

```python
--8<-- "examples/online_learning.py:run"
```

The host follows the loss with [`wait_for`][mujou.Run.wait_for] and changes the target `a` midway with [`write`][mujou.Run.write]. There is no mode to switch between learning and inference.

The number of torch's threads (here `torch.set_num_threads(1)`) is a setting of the whole process, so the host sets it before the run ([Settings of the whole process](../topics/threads-and-devices.md#process-settings)).

## Next

- A rule that learns across nodes, with a target that travels along the path: [Update Rules](../topics/update-rules.md)
- Learning with the nodes of `mujou.pc`: [5. Learn with PC-ALM](5-learn-with-pc.md)
