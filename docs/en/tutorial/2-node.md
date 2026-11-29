# 🧩 2. Write a Node

This page writes `Leaky`, a leaky integrator whose state follows a differential equation, and runs two of them in a row. The rules every node keeps are in [How Mujou Works](../concepts.md#rules).

## The node {#node}

`Leaky` follows its input $u$ with the time constant $\tau$. Its state $x$ follows this differential equation.

$$
\frac{dx}{dt} = \frac{u - x}{\tau}
$$

```python
--8<-- "examples/leaky.py:node"
```

## Update in proportion to `dt` {#dt}

`dt` is not constant: it gets longer when the machine is busy ([How Mujou Works](../concepts.md#time)), so always make the update proportional to `dt`.

<figure class="mujou-diagram">
<svg viewBox="0 0 640 250" role="img" aria-label="Two nodes that update at different rates. With a fixed step per update the faster node changes faster; in proportion to dt both follow the same curve">
<line class="mujou-axis" x1="50" y1="190" x2="300" y2="190"/>
<line class="mujou-axis" x1="50" y1="190" x2="50" y2="40"/>
<text class="mujou-label" x="175.0" y="24" text-anchor="middle">Fixed step per update (avoid)</text>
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
<text class="mujou-note" x="300" y="206" text-anchor="end">time →</text>
<line class="mujou-axis" x1="360" y1="190" x2="610" y2="190"/>
<line class="mujou-axis" x1="360" y1="190" x2="360" y2="40"/>
<text class="mujou-label" x="485.0" y="24" text-anchor="middle">Proportional to dt (write this)</text>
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
<text class="mujou-note" x="610" y="206" text-anchor="end">time →</text>
<circle style="fill: var(--md-typeset-a-color)" cx="60" cy="232" r="4"/>
<text class="mujou-note" x="70" y="236">node A (loops fast)</text>
<rect style="fill: var(--md-accent-fg-color)" x="216" y="228" width="8" height="8"/>
<text class="mujou-note" x="230" y="236">node B (loops slow)</text>
<line class="mujou-lane" style="fill: none; stroke-dasharray: 4 4" x1="380" y1="232" x2="410" y2="232"/>
<text class="mujou-note" x="416" y="236">continuous-time solution</text>
</svg>
</figure>

=== "Avoid"

    ```python
    # A fixed step per update: a node that loops faster changes faster
    self.x += 0.001 * (u - self.x) / self.tau

    # Cutting dt: the time cut off is lost, and the result drifts from the
    # continuous-time solution (the exception is in "Stay stable for a long dt" below)
    self.x += min(dt, 0.001) * (u - self.x) / self.tau
    ```

=== "Write this"

    ```python
    # Proportional to dt. For dx/dt = f(x), the simplest update is explicit Euler, x += dt * f(x)
    self.x += dt * (u - self.x) / self.tau
    ```

### Stay stable for a long `dt` {#stability}

| When                                                 | Way                                                                                                                                                       | Example                                                                                        |
| ---------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| There is an exact solution                           | Advance by `dt` with the exact solution                                                                                                                   | `Leaky` (the equation below)                                                                   |
| There is no exact solution                           | In one `on_update`, split `dt` into `n` steps no longer than a stable length, and update `n` times                                                        | [4. Learn in a Node](4-learn-in-a-node.md#learn-by-time)                                       |
| The instability comes from coupling with other nodes | Cap the `dt` you use, at the cost of the time you drop. The values a node receives stay constant over `dt`, so splitting the step does not make it stable | `max_dt` of the nodes of `mujou.pc` ([TimeConstants](../topics/pc-concepts.md#time-constants)) |

$$
x \leftarrow x + \left(1 - e^{-\Delta t / \tau}\right)(u - x)
$$

`Leaky` updates with this equation. It is exact while $u$ stays constant, and the coefficient $1 - e^{-\Delta t / \tau}$ is below 1 for any `dt`, so $x$ never overshoots $u$.

### Adding noise {#noise}

To add noise to a continuous-time update, scale the change by `dt` and the standard deviation of the noise by $\sqrt{dt}$, so that the result does not depend on how often the node updates.

## The state {#state}

Tensor attributes (`self.x`) join the state by themselves; settings from the arguments (`self.tau`) do not ([what goes in the state](6-save-and-resume.md#custom-state)).

=== "Avoid"

    ```python
    # Assigns a new tensor: references held by an optimizer and the like still point at the old one
    self.x = self.x + (1 - math.exp(-dt / self.tau)) * (u - self.x)
    ```

=== "Write this"

    ```python
    self.x += (1 - math.exp(-dt / self.tau)) * (u - self.x)  # in place (+=, copy_ and the like)
    ```

## The period {#period}

| Case                                                            | How to choose the period                                                                                              |
| --------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| Keep the delay seen downstream (at most about one period) small | Well below the time constant. `Leaky` defaults to 1 ms, below `tau`                                                   |
| A chain fed by a node with a period (a sensor, say)             | The period downstream is no longer than the period of the input, since it reads the same input until the next arrives |
| A node that must not wait                                       | `period=0.0`                                                                                                          |

A node with `period=0.0` keeps a CPU core busy ([`Node`][mujou.Node]).

## Two in a row {#chain}

```python
--8<-- "examples/leaky.py:chain"
```

After the input steps from 0 to 1, the exact solution has `a` rise as $1 - e^{-t/\tau}$ and `b` follow later as $1 - e^{-t/\tau}(1 + t/\tau)$, with both approaching 1.

```python
--8<-- "examples/leaky.py:main"
```

```sh
uv run python examples/leaky.py
```

On a busy machine a node may not have sent anything since the step yet, and the difference between the time of the output and `start` is negative. Then the output is compared with 0, the exact solution before the step.

## Next

- Test this node deterministically: [3. Test a Node](3-test.md)
- More about ports (specs, initial values, values that belong together): [Ports and Channels](../topics/ports.md)
- The seed, the device and the threads of a node: [Threads and Devices](../topics/threads-and-devices.md)
