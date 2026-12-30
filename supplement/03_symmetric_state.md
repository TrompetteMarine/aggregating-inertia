# S3. The symmetric state in the reference system

Figure S1 sketches cycles under a gated clock with a partial reset, and Figure S2 the killing and reinjection terms of the forward equation. Figure S3 computes the symmetric state and the kernel for the reference system.

![](figures/cycles_partial_reset.png)

**Figure S1.** Cycles under a gated clock with a capped reset (schematic). Inside the dead band the clock pauses; outside it, the clock variable grows (shaded) and the resetting rate rises, so resets tend to follow exits from the band, with a delay. At a reset the state jumps to the reset level: here $`R(u)=\mathop{\mathrm{sgn}}(u)\min(|u|,\theta/2)`$. The event record keeps only the times $`T_1,T_2`$ and the jumps $`\Delta`$. Drawn with code written with Claude (Anthropic).

![](figures/killing_reinjection.png)

**Figure S2.** Killing and reinjection in the forward equation (schematic, with the capped reset of Figure S1). (A) The stationary density of states; outside the dead band the clock variable has grown and resets concentrate. (B) Resets remove that mass and reinject it at the reset level. (C) Just after: thinner tails and mass at the reset level (dashed: before). (D) Drift, diffusion and reinjection balance in the stationary law $`\pi`$. Dashed: the direction $`-\partial_u\pi`$ of a small common force. Drawn with code written with Claude (Anthropic).

![](figures/symmetric_state.png)

**Figure S3.** The symmetric state in the reference system (Example 1). Panel A: the stationary joint density of the state $`U`$ and the clock variable $`A`$, on a logarithmic scale, for $`A\ge0.003`$; agents with a smaller clock variable, among them the 41% with $`A=0`$, are not shown. Panel B: the first-order change in the density of states after a small common displacement of every agent’s state at $`t=0`$, per unit of displacement. It starts as $`-\partial_u\pi`$, and its mean, at the bottom, is the response kernel $`k(t)`$. Stationary solver of Section S4.2. Drawn with code written with Claude (Anthropic).

The clock variable is concentrated near zero: 41% of agents have not left the dead band since their last reset and have $`A=0`$, and most of the others have $`A<0.1`$. The clock variable grows only outside the band, where it also raises the resetting rate. A small common displacement of every agent’s state changes the density of states by $`-\partial_u\pi`$ per unit of displacement; the change spreads and fades as resets return displaced agents to the origin and the restoring force draws the others back, and its mean is $`k(t)`$.
