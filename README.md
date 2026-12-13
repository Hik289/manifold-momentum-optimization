<div align="center">

<h1>BuresMomentum: Optimal-Transport Averaging<br>for Adaptive Optimization</h1>

<p><i>A one-line, hyperparameter-free change to Shampoo-type optimizers:<br>average the preconditioner's statistics along the Bures–Wasserstein geodesic.</i></p>

<p>
  <a href="#installation"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="#installation"><img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.1+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0D8479.svg" alt="MIT License"></a>
</p>

<p>
  <a href="#abstract">Abstract</a>&ensp;·&ensp;
  <a href="#method">Method</a>&ensp;·&ensp;
  <a href="#theory">Theory</a>&ensp;·&ensp;
  <a href="#results">Results</a>&ensp;·&ensp;
  <a href="#quick-start">Quick start</a>&ensp;·&ensp;
  <a href="#reproducing-the-paper">Reproduce</a>&ensp;·&ensp;
  <a href="#citation">Citation</a>
</p>

</div>

<p align="center">
  <img src="assets/fig_buresmomentum_method.png" width="100%" alt="BuresMomentum at a glance: the gradient forms the momentum and two SPD statistics, each state is averaged with its statistic by Bures transport and spectrally clipped, its inverse root preconditions the momentum, and the weights are updated; the Euclidean moving average is the dashed alternative">
</p>

This is the official PyTorch implementation of **BuresMomentum**. It contains the optimizer, the experiments and simulations from the paper, and numerical checks of the theory.

## News

- **[2026-12]** The code, figures, and this page now follow the latest version of the paper, including the theory summary, the recorded optimizer states, and all ablations.
- **[2026-11]** Initial code release.

## Abstract

Adaptive optimizers precondition each update with running averages of gradient second moments. Matrix preconditioners such as Shampoo keep these averages as positive-definite matrices. Few works ask how to average such matrices, and nearly every method uses a Euclidean moving average. We show that this default is biased. If the statistics are viewed as Gaussian covariances, the Euclidean average exceeds the optimal-transport (Bures–Wasserstein) average by a positive semidefinite gap whose trace is proportional to the squared transport distance between the state and the statistic. A Euclidean preconditioner thus treats gradient noise as signal and adapts slowly when gradients shrink. We propose BuresMomentum, a drop-in replacement that moves the state along the Bures–Wasserstein geodesic and leaves the rest of the optimizer unchanged. We prove that its state settles around the Wasserstein barycenter with explicit first-order fluctuations and adapts to a shrinking gradient scale in half as many steps. Its update also reaches stationarity at the optimal rate $`O(T^{-1/2})`$, even though its preconditioner uses the current minibatch. With only the averaging rule changed, we found that BuresMomentum outperforms its Euclidean counterpart and AdamW in eight of nine graph-network and all four language-modeling configurations, with the smallest variance across runs.

## Highlights

- **The Euclidean default is biased.** The Bures–Wasserstein (BW) step is the unique two-point Wasserstein barycenter, and the Euclidean moving average exceeds it by the transport gap $`D_\alpha=\alpha(1-\alpha)(T-I)A(T-I)\succeq0`$, whose trace is $`\alpha(1-\alpha)\,d_{\mathrm{BW}}^2(A,S)`$. The gap vanishes only if $`A=S`$.
- **A calibrated state that adapts twice as fast.** The Euclidean state settles at $`\mathbb E S`$, which exceeds the BW barycenter $`C_\star`$ in trace by the Wasserstein variance $`D_\star`$. The Bures state fluctuates around $`C_\star`$ with excess risk $`\tfrac\alpha4D_\star+o(\alpha)`$, tracks a drifting barycenter to within $`O(\sqrt\alpha\,\sigma+\delta/\alpha)`$, and leaves an identity initialization in half as many steps.
- **Guarantees for the update as implemented.** Each norm-matched step $`d`$ obeys the tight bound $`\cos\angle(g,d)\ge2\sqrt\kappa/(1+\kappa)`$, and the update reaches stationarity at the optimal order $`O(T^{-1/2})`$ even though its preconditioner uses the gradient's own minibatch.
- **Better and more stable in practice.** With only the averaging rule changed, BuresMomentum is the best optimizer in eight of nine graph and all four language-modeling configurations. Over repeated runs it wins 17 of 18 paired comparisons and varies least from run to run, and in simulations the predicted constants hold to within 6%.

## Method

### Why the averaging rule matters

For a weight matrix $`W\in\mathbb R^{m\times n}`$ with stochastic gradient $`G_t`$, Shampoo-type methods form two symmetric positive-definite (SPD) statistics,

```math
S_{L,t}=\tfrac1n\,G_tG_t^\top+\varepsilon_{\mathrm{stat}}I_m,\qquad
S_{R,t}=\tfrac1m\,G_t^\top G_t+\varepsilon_{\mathrm{stat}}I_n,
```

average them into states $`L_t`$ and $`R_t`$, and precondition with $`L_t^{-1/2}(\,\cdot\,)R_t^{-1/2}`$. Nearly all of them average with the Euclidean exponential moving average (EMA) $`L_t=(1-\alpha)L_{t-1}+\alpha S_{L,t}`$, $`\alpha=1-\beta_2`$, a habit inherited from diagonal methods. Yet the statistics are covariance matrices. Identifying a statistic $`S`$ with the Gaussian $`\mathcal N(0,S)`$ turns averaging into interpolation between Gaussians, whose optimal-transport geometry is the **Bures–Wasserstein** geometry of SPD matrices.

**One dimension already shows the difference.** For scalar statistics $`S_t=y_t^2`$, the BW average is the square of an EMA of the standard deviations $`y_t`$ and settles near $`(\mathbb E\,y_t)^2`$. The Euclidean EMA instead settles at

```math
\mathbb E\,y_t^2=(\mathbb E\,y_t)^2+\mathrm{Var}\,y_t .
```

It adds the fluctuation of the statistics to their level, which inflates the state and shrinks every preconditioned step. Because it averages square roots, the BW state also forgets a large initial scale at the square of the Euclidean rate. Diagonal methods such as Adam face exactly this scalar case in every coordinate.

**Both effects carry over to noncommuting matrices.** For a state $`A`$ and a statistic $`S`$, the Euclidean excess is exactly the transport energy between them:

```math
D_\alpha=\big[(1-\alpha)A+\alpha S\big]-\Gamma_\alpha(A,S)=\alpha(1-\alpha)\,(T-I)\,A\,(T-I)\succeq 0,
\qquad
\mathrm{tr}\,D_\alpha=\alpha(1-\alpha)\,d_{\mathrm{BW}}^2(A,S),
```

where $`\Gamma_\alpha`$ is the BW geodesic step defined below, $`T=T(A,S)`$ is the optimal transport map from $`\mathcal N(0,A)`$ to $`\mathcal N(0,S)`$, and $`d_{\mathrm{BW}}`$ is the 2-Wasserstein distance between the two Gaussians.

### The one-line change

BuresMomentum moves each Kronecker factor a fraction $`\alpha=1-\beta_2`$ of the way along the BW geodesic toward its new statistic, then clips its eigenvalues to $`[a,b]`$:

```math
L_t=\Pi_{[a,b]}\,\Gamma_\alpha\big(L_{t-1},S_{L,t}\big),\qquad
R_t=\Pi_{[a,b]}\,\Gamma_\alpha\big(R_{t-1},S_{R,t}\big),
```

```math
\Gamma_\alpha(A,S)=H_\alpha\,A\,H_\alpha,\qquad
H_\alpha=(1-\alpha)I+\alpha\,T(A,S),\qquad
T(A,S)=A^{-1/2}\big(A^{1/2}SA^{1/2}\big)^{1/2}A^{-1/2}.
```

$`\Gamma_\alpha(A,S)`$ is the two-point Wasserstein barycenter of $`A`$ and $`S`$ with weights $`(1-\alpha,\alpha)`$, that is, McCann's displacement interpolation between $`\mathcal N(0,A)`$ and $`\mathcal N(0,S)`$. If the two matrices commute, with eigenvalues $`a_i`$ and $`b_i`$, it averages standard deviations, $`\lambda_i=\big((1-\alpha)\sqrt{a_i}+\alpha\sqrt{b_i}\big)^2`$, whereas the Euclidean rule averages variances. If they do not commute, the update follows the transport map. For example, when the statistic is a rotation $`S=OAO^\top`$ of the state, the Euclidean average keeps the trace, whereas the Bures average lowers it by exactly $`\alpha(1-\alpha)\,d_{\mathrm{BW}}^2(A,S)`$. The weights stay unconstrained: the geometry acts on the optimizer *state*, not on the parameters.

| | Euclidean twin | **BuresMomentum** |
|:--|:--|:--|
| State update | $`\Pi_{[a,b]}\big[(1-\alpha)L_{t-1}+\alpha S_{L,t}\big]`$ | $`\Pi_{[a,b]}\,\Gamma_\alpha\big(L_{t-1},S_{L,t}\big)`$ |
| Cubic-cost work per factor | an inverse root every $`\tau_{\mathrm{root}}`$ steps | the same, plus two symmetric eigendecompositions per step |

Everything else is shared: momentum, statistics, clipping, cached inverse roots, norm matching, weight decay, and tiling. Every comparison between the two optimizers therefore isolates the averaging geometry. No hyperparameter is added, and any optimizer that averages SPD statistics, such as Shampoo, SOAP, or K-FAC, can adopt the change.

### One iteration in detail

<p align="center">
  <img src="assets/fig_buresmomentum_update_detailed.png" width="100%" alt="One BuresMomentum iteration on a matrix tile, from the gradient to the parameter update, with the optimal transport map, the Bures covariance average, and the cached inverse roots">
</p>
<p align="center">
  <i><b>Figure 1. One BuresMomentum iteration on a matrix tile.</b> Top: the momentum and the two statistics are formed from the gradient G<sub>t</sub>, the momentum is preconditioned by the cached inverse roots and rescaled to its own norm, and a decoupled-decay step gives W<sub>t+1</sub>. Bottom: each state moves toward its statistic along the Bures–Wasserstein geodesic Γ<sub>α</sub>, is clipped by Π<sub>[a,b]</sub>, and refreshes its inverse root every τ<sub>root</sub> steps (t′ is the latest refresh). The Euclidean twin replaces only the geodesic step (solid) by the arithmetic average (dashed).</i>
</p>

<p align="center"><b>Algorithm 1.</b> One BuresMomentum step on a weight tile W<sub>t</sub>&nbsp;∈&nbsp;ℝ<sup>m×n</sup>.</p>

```math
\begin{aligned}
&\textbf{Input: } \text{gradient } G_t;\ \text{states } M_{t-1},L_{t-1},R_{t-1};\ \text{cached roots};\ \eta_t,\ \lambda_{\mathrm{wd}},\ \beta_1;\ \alpha=1-\beta_2\\
&M_t\gets\beta_1M_{t-1}+(1-\beta_1)G_t,\qquad \widehat M_t\gets M_t/(1-\beta_1^t)\\
&S_L\gets\tfrac1n\,G_tG_t^\top+\varepsilon_{\mathrm{stat}}I,\qquad S_R\gets\tfrac1m\,G_t^\top G_t+\varepsilon_{\mathrm{stat}}I\\
&\color{#1f883d}{L_t\gets\Pi_{[a,b]}\,\Gamma_\alpha(L_{t-1},S_L),\qquad R_t\gets\Pi_{[a,b]}\,\Gamma_\alpha(R_{t-1},S_R)}\\
&\color{#1f883d}{\qquad\text{where } \Gamma_\alpha(A,S)=HAH,\ \ H=(1-\alpha)I+\alpha\,T(A,S)}\\
&\color{gray}{\qquad\text{Euclidean twin: } L_t\gets\Pi_{[a,b]}\big[(1-\alpha)L_{t-1}+\alpha S_L\big]}\\
&\textbf{if } t=1 \textbf{ or } t\equiv0\pmod{\tau_{\mathrm{root}}}\textbf{:}\quad \widetilde L_t^{-1/2}\gets L_t^{-1/2},\ \ \widetilde R_t^{-1/2}\gets R_t^{-1/2}\\
&D_t^0\gets\widetilde L_t^{-1/2}\,\widehat M_t\,\widetilde R_t^{-1/2}\\
&s_t\gets\mathrm{clip}\big(\lVert\widehat M_t\rVert_F/(\lVert D_t^0\rVert_F+\varepsilon_{\mathrm{norm}}),\ s_-,\ s_+\big)\\
&W_{t+1}\gets(1-\eta_t\lambda_{\mathrm{wd}})\,W_t-\eta_t\,s_t\,D_t^0
\end{aligned}
```

Only the green lines differ from the Euclidean twin. The scale $`s_t`$ grafts the norm of the momentum onto the preconditioned direction, so the preconditioner sets the direction and the learning rate sets the length. Non-matrix parameters are updated by AdamW, and matrices with a dimension above the tile size (256 by default) are split into tiles, each with its own states and cached roots.

## Theory

Each result below is stated and proved in the paper, under the same number. The scripts in [`experiments/tests/`](experiments/tests) check the exact identities and the predicted constants numerically.

<p align="center"><b>Table 1.</b> Main theoretical results.</p>

| Result | Statement and what it means for the optimizer | Paper |
|:--|:--|:--:|
| **Transport gap** | $`\mathrm{tr}\big[\mathcal A_\alpha(A,S)-\Gamma_\alpha(A,S)\big]=\alpha(1-\alpha)\,d_{\mathrm{BW}}^2(A,S)`$, and the gap is positive semidefinite.<br>*The Euclidean state is always larger, so every step of the Euclidean twin is smaller.* | Thm.&nbsp;4.3 |
| **Adaptation** | $`t_{\mathrm B}/t_{\mathrm E}\to\tfrac12`$ as $`s\downarrow0`$.<br>*BuresMomentum leaves the matching floor in about half the steps, without a larger $`\alpha`$ or a higher noise floor.* | Prop.&nbsp;4.5 |
| **Descent angle** | $`\cos\angle(g_j,d_j)\ge\gamma_j=2\sqrt{\kappa_j}/(1+\kappa_j)`$, and $`\gamma_j`$ is attained.<br>*No analysis of this update can improve the angle, and eigenvalue clipping keeps it away from zero.* | Thm.&nbsp;4.6 |
| **Stationarity** | $`\tfrac1T\sum_{t\le T}\mathbb E\lVert\nabla f(\theta_t)\rVert^2=O(T^{-1/2})`$, with a preconditioner computed from the gradient's own minibatch.<br>*The guarantee covers the update as implemented and matches the lower bound in order.* | Thm.&nbsp;4.7 |
| **Tracking** | $`\limsup_t r_t\le\sqrt{\alpha/\mu}\,\sigma_B+2(\delta+c)/(\mu\alpha)`$.<br>*The state follows a drifting barycenter with a noise floor of order $`\sqrt\alpha`$ and a lag of order $`1/\alpha`$; balancing the two gives the best gain $`\alpha\asymp\big(\delta^2/(\mu\sigma_B^2)\big)^{1/3}`$.* | Thm.&nbsp;4.10 |
| **Stationary law** | The clipped chain has a unique invariant law, with Gaussian fluctuations of order $`\sqrt\alpha`$ around $`C_\star`$, and $`\mathbb E\,F(A_\alpha)-F(C_\star)=\tfrac\alpha4D_\star+o(\alpha)`$.<br>*A constant gain costs an excess risk that depends on neither the dimension nor the conditioning.* | Thm.&nbsp;4.11 |
| **Posterior cost** | $`\Delta_\lambda(H)\le p\log^2\kappa(K_H)/(16\lambda)`$, and $`\Delta_\lambda(H)=0`$ if and only if $`H\propto B_\lambda`$.<br>*A state that tracks curvature loses little by shaping a PAC-Bayes posterior.* | Prop.&nbsp;4.12 |
| **Stability** | The expected generalization gap is at most $`\epsilon_T\propto1/N`$ for $`N`$ training samples.<br>*The analysis covers the full optimizer state: parameters, momentum, Bures states, and cached roots.* | Thm.&nbsp;B.45 |
| **A.s. limit** | $`\liminf_t\lVert\nabla f(\theta_t)\rVert=0`$ almost surely under summable residuals.<br>*The asymptotic counterpart of the finite-time rate.* | Thm.&nbsp;C.25 |

Here $`\mathcal A_\alpha(A,S)=(1-\alpha)A+\alpha S`$ is the Euclidean average. For tile $`j`$, $`g_j`$ is the gradient, $`d_j`$ the norm-matched step, and $`\kappa_j`$ the condition number of its preconditioner. In the tracking bound, $`r_t`$ is the root-mean-square distance to a drifting barycenter, $`\mu`$ the strong monotonicity, $`\sigma_B`$ the noise, and $`\delta`$ and $`c`$ the drift and clipping per step. The barycenter $`C_\star`$ minimizes $`F(A)=\tfrac12\mathbb E\,d_{\mathrm{BW}}^2(A,S)`$, and $`D_\star=\mathbb E\,d_{\mathrm{BW}}^2(C_\star,S)`$ is the Wasserstein variance of the statistics. The matrix $`K_H`$ measures the mismatch between a state $`H`$ and the curvature-regularized precision $`B_\lambda`$.

## Results

We compare BuresMomentum with its **Euclidean twin**, which differs only in the averaging rule, and with **AdamW**. Both matrix methods use $`\beta_1=0.9`$, $`\beta_2=0.99`$, $`\tau_{\mathrm{root}}=10`$, and $`[s_-,s_+]=[0.1,10]`$. In each comparison, the optimizers share the architecture, initialization, data order, budget, and learning rate ($`10^{-3}`$ for graphs, $`3\cdot10^{-4}`$ otherwise). Checkpoints are selected on validation data, and each test set is used once. Table and figure numbers follow the paper.

- **Graphs:** two-layer GAT and GraphSAGE and eight-layer GCNII on Cora, CiteSeer, and PubMed; 1000 full-batch epochs.
- **Language:** LSTMs of width 64 and 128 on WikiText-2 and WikiText-103; 5000 updates, with the matrix optimizers on the recurrent weights.
- **Vision:** classifier heads of ResNet-18 and ResNet-50 on CIFAR-10 and CIFAR-100; 1000 epochs, with AdamW on the backbone.

### Does the averaging rule matter?

<p align="center"><b>Table 2.</b> Test performance at the best-validation checkpoint. <b>Bold</b>: best in the column; <sup>†</sup>: the run never leaves its initial plateau.</p>

<p align="center"><b>(a)</b> Node classification: test accuracy (%) ↑</p>

<table align="center">
  <thead>
    <tr>
      <th rowspan="2" align="left">Optimizer</th>
      <th colspan="3">CiteSeer</th>
      <th colspan="3">Cora</th>
      <th colspan="3">PubMed</th>
      <th rowspan="2">Mean</th>
    </tr>
    <tr>
      <th>GAT</th><th>GCNII</th><th>SAGE</th>
      <th>GAT</th><th>GCNII</th><th>SAGE</th>
      <th>GAT</th><th>GCNII</th><th>SAGE</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>AdamW</td>
      <td align="center"><b>71.4</b></td><td align="center">67.4</td><td align="center">66.4</td>
      <td align="center">81.3</td><td align="center">73.2</td><td align="center">79.6</td>
      <td align="center">75.2</td><td align="center">73.1</td><td align="center">76.0</td>
      <td align="center">73.7</td>
    </tr>
    <tr>
      <td>Euclidean twin</td>
      <td align="center">71.2</td><td align="center">24.0<sup>†</sup></td><td align="center">70.1</td>
      <td align="center">77.2</td><td align="center">31.9<sup>†</sup></td><td align="center">74.3</td>
      <td align="center">74.7</td><td align="center">40.7<sup>†</sup></td><td align="center">76.7</td>
      <td align="center">60.1</td>
    </tr>
    <tr>
      <td><b>BuresMomentum</b></td>
      <td align="center">70.3</td><td align="center"><b>68.2</b></td><td align="center"><b>71.4</b></td>
      <td align="center"><b>82.0</b></td><td align="center"><b>80.8</b></td><td align="center"><b>80.6</b></td>
      <td align="center"><b>77.7</b></td><td align="center"><b>77.5</b></td><td align="center"><b>77.8</b></td>
      <td align="center"><b>76.3</b></td>
    </tr>
  </tbody>
</table>

<p align="center"><b>(b)</b> Language modeling: test perplexity ↓ &emsp;&emsp; <b>(c)</b> ResNet classifier heads: test accuracy (%) ↑</p>

<table align="center">
  <thead>
    <tr>
      <th rowspan="3" align="left">Optimizer</th>
      <th colspan="4">(b) LSTM width</th>
      <th colspan="4">(c) ResNet depth</th>
    </tr>
    <tr>
      <th colspan="2">WikiText-2</th><th colspan="2">WikiText-103</th>
      <th colspan="2">CIFAR-10</th><th colspan="2">CIFAR-100</th>
    </tr>
    <tr>
      <th>64</th><th>128</th><th>64</th><th>128</th>
      <th>18</th><th>50</th><th>18</th><th>50</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>AdamW</td>
      <td align="center">244.8</td><td align="center">181.8</td><td align="center">248.1</td><td align="center">186.3</td>
      <td align="center">80.9</td><td align="center">83.9</td><td align="center">47.1</td><td align="center">50.1</td>
    </tr>
    <tr>
      <td>Euclidean twin</td>
      <td align="center">155.1</td><td align="center">133.7</td><td align="center">158.5</td><td align="center">136.3</td>
      <td align="center">81.0</td><td align="center">83.8</td><td align="center"><b>49.0</b></td><td align="center">51.5</td>
    </tr>
    <tr>
      <td><b>BuresMomentum</b></td>
      <td align="center"><b>153.8</b></td><td align="center"><b>129.6</b></td><td align="center"><b>155.8</b></td><td align="center"><b>131.4</b></td>
      <td align="center"><b>81.9</b></td><td align="center"><b>84.4</b></td><td align="center"><b>49.0</b></td><td align="center"><b>52.1</b></td>
    </tr>
  </tbody>
</table>

**Graphs: the rule decides whether deep networks train.** BuresMomentum is the best optimizer in eight of the nine graph configurations and has the highest mean accuracy, far ahead of its Euclidean twin. The one exception, CiteSeer/GAT, is 1.1 points behind. Figure 2a–c shows why. Both matrix methods start on a plateau whose length depends on how fast their states adapt. The Bures state loses its initial scale at the square of the Euclidean rate, so BuresMomentum leaves the plateau several hundred epochs earlier. Its twin differs by one line of code but never leaves the plateau on the eight-layer GCNII. AdamW rises first but levels off lower.

**Language models: an early lead that persists.** In all four LSTM configurations, BuresMomentum reaches the lowest test perplexity, and its lead over its twin grows with width and corpus size. The lead appears within the first thousand updates, while the twin is still on its plateau. It persists after both states have adapted, when the two differ only through the transport gap (Figure 2d–f).

**Vision heads: a gain on a shared backbone.** AdamW trains the backbone in every run, so only the optimizer of the head changes. BuresMomentum still beats AdamW everywhere, by about two points on CIFAR-100, and it matches or beats its twin.

<p align="center">
  <img src="assets/results/dynamics.png" width="100%" alt="Validation accuracy of three graph networks and validation perplexity of three LSTM language models for AdamW, the Euclidean twin, and BuresMomentum">
</p>
<p align="center">
  <i><b>Figure 2. Validation curves.</b> (a)–(c) Validation accuracy of graph networks over 1000 epochs, evaluated every five epochs (faint) and averaged over 20 epochs (bold). (d)–(f) Validation perplexity of LSTM language models over 5000 updates.</i>
</p>

> [!TIP]
> **Takeaway.** Changing only the averaging rule turns a preconditioner that can stall into the best or tied-best optimizer in 16 of the 17 configurations.

### Where does the gain come from?

<p align="center">
  <img src="assets/results/mechanism.png" width="100%" alt="Largest eigenvalue of the recorded left state against its prediction, and training loss for three matching floors">
</p>
<p align="center">
  <i><b>Figure 3. State adaptation and plateau length on Cora</b> (two-layer GCN, β<sub>2</sub>&nbsp;=&nbsp;0.99). (a) Largest eigenvalue of the left state, recorded (circles) and predicted by Proposition 4.5 with c<sub>0</sub>&nbsp;=&nbsp;1 and s&nbsp;=&nbsp;10<sup>−6</sup> (lines); t<sub>B</sub> and t<sub>E</sub> are the crossing times of the floor s<sub>−</sub>&nbsp;=&nbsp;0.1. (b)–(d) Training loss for three floors s<sub>−</sub>, per epoch (faint) and averaged over 15 epochs (bold).</i>
</p>

**The Bures state adapts twice as fast.** Proposition 4.5 predicts that, from an identity initialization, the Bures state contracts at the square of the Euclidean rate and reaches the matching floor $`s_-`$ in about half the steps. The states we recorded on Cora confirm both predictions (Figure 3a). The largest eigenvalue of the Bures state is the square of the Euclidean one, both follow the closed form over five orders of magnitude, and the crossing times $`t_{\mathrm B}\approx115`$ and $`t_{\mathrm E}\approx229`$ have the predicted ratio $`\tfrac12`$. Once a state is below the floor, the matching gain $`s_-/c_t`$ grows, so the floor determines when fast progress begins (Figure 3b–d). Lowering it delays both methods, and at $`s_-=10^{-3}`$ only BuresMomentum still leaves the plateau (Table 10). The same mechanism produces the plateaus of Figure 2.

<p align="center"><b>Table 3.</b> Ablations on Cora (two-layer GCN). Selected and Final: test accuracy (%) at the validation-selected and the final checkpoint when one component of BuresMomentum is changed.</p>

<div align="center">

| Variant | Selected | Final |
|:--|:--:|:--:|
| **BuresMomentum (full)** | 80.8 | 78.0 |
| *Kronecker factors* | | |
| &emsp;Left factor only ($`R=I`$) | 41.6 | 39.6 |
| &emsp;Right factor only ($`L=I`$) | 48.0 | 43.1 |
| &emsp;Neither factor ($`L=R=I`$) | 28.4 | 15.6 |
| *Eigenframe of the state* | | |
| &emsp;Diagonal of the state only | 80.5 | 77.1 |
| &emsp;Random rotation of the frame | 80.4 | 78.2 |
| &emsp;Permuted eigenvectors | 80.4 | 78.3 |
| *Step control* | | |
| &emsp;No norm matching | 81.1 | 42.1 |
| &emsp;No momentum ($`\beta_1=0`$) | 80.7 | 13.9 |
| &emsp;No eigenvalue clipping | 80.9 | 75.5 |

</div>

**The spectrum matters, the eigenframe does not.** Table 3 changes one component at a time. Removing either Kronecker factor costs over 30 points, and removing both reduces the method to momentum SGD. The eigenframe of the state, by contrast, hardly matters: keeping only its diagonal, rotating it, or permuting its eigenvectors changes the selected accuracy by less than half a point. The gain therefore comes from how the *spectrum* of the state evolves, as Lemma 4.2 and Proposition 4.5 describe. Norm matching and momentum keep the final iterate stable. The selected accuracy is insensitive to the root interval, the tile size, and $`\beta_2\in[0.9,0.995]`$; only $`\beta_2=0.999`$ fails, because its crossing time exceeds the budget (Table 11).

<details>
<summary><b>Tables 9–11.</b> Recorded states, matching floors, and all ablations</summary>
<br>

<p align="center"><b>Table 9.</b> Recorded states on Cora (two-layer GCN, rate 10<sup>−2</sup>). Largest eigenvalue of the left state and matching scale s<sub>t</sub> at five epochs, for the Euclidean twin (E), BuresMomentum (B), and a scale-only control (S) whose state follows the Bures trajectory of the overall scale.</p>

<table align="center">
  <thead>
    <tr><th rowspan="2">Epoch</th><th colspan="3">λ<sub>max</sub>(L)</th><th colspan="3">Matching scale s<sub>t</sub></th></tr>
    <tr><th>E</th><th>B</th><th>S</th><th>E</th><th>B</th><th>S</th></tr>
  </thead>
  <tbody>
    <tr><td align="right">1</td><td align="center">0.990</td><td align="center">0.980</td><td align="center">0.980</td><td align="center">0.990</td><td align="center">0.980</td><td align="center">0.980</td></tr>
    <tr><td align="right">100</td><td align="center">0.366</td><td align="center">0.135</td><td align="center">0.135</td><td align="center">0.366</td><td align="center">0.135</td><td align="center">0.135</td></tr>
    <tr><td align="right">200</td><td align="center">0.134</td><td align="center">1.83·10<sup>−2</sup></td><td align="center">1.83·10<sup>−2</sup></td><td align="center">0.134</td><td align="center">0.100</td><td align="center">0.100</td></tr>
    <tr><td align="right">500</td><td align="center">6.57·10<sup>−3</sup></td><td align="center">6.49·10<sup>−5</sup></td><td align="center">6.32·10<sup>−5</sup></td><td align="center">0.100</td><td align="center">0.100</td><td align="center">0.100</td></tr>
    <tr><td align="right">1000</td><td align="center">4.49·10<sup>−5</sup></td><td align="center">1.14·10<sup>−6</sup></td><td align="center">1.15·10<sup>−6</sup></td><td align="center">0.100</td><td align="center">0.100</td><td align="center">0.100</td></tr>
  </tbody>
</table>

<p align="center"><b>Table 10.</b> Matching floor on Cora: test accuracy (%) at the validation-selected and at the final checkpoint for three lower bounds s<sub>−</sub> of the matching scale. <sup>†</sup>: the run never leaves its initial plateau.</p>

<table align="center">
  <thead>
    <tr><th rowspan="2">Floor s<sub>−</sub></th><th colspan="2">Euclidean twin</th><th colspan="2">BuresMomentum</th></tr>
    <tr><th>Selected</th><th>Final</th><th>Selected</th><th>Final</th></tr>
  </thead>
  <tbody>
    <tr><td align="center">10<sup>−1</sup></td><td align="center"><b>81.2</b></td><td align="center"><b>81.0</b></td><td align="center">80.9</td><td align="center">79.1</td></tr>
    <tr><td align="center">10<sup>−3</sup></td><td align="center">25.7<sup>†</sup></td><td align="center">15.0<sup>†</sup></td><td align="center"><b>80.2</b></td><td align="center"><b>80.6</b></td></tr>
    <tr><td align="center">10<sup>−5</sup></td><td align="center">25.7<sup>†</sup></td><td align="center">15.0<sup>†</sup></td><td align="center">25.7<sup>†</sup></td><td align="center">14.9<sup>†</sup></td></tr>
  </tbody>
</table>

<p align="center"><b>Table 11.</b> The ablations of Table 3, extended by the averaging geometry and the schedule (two-layer GCN on Cora, rate 10<sup>−2</sup>). The full method uses τ<sub>root</sub>&nbsp;=&nbsp;10, tiles of size 256, and β<sub>2</sub>&nbsp;=&nbsp;0.99.</p>

<div align="center">

| Variant | Selected | Final |
|:--|:--:|:--:|
| **BuresMomentum (full)** | 80.8 | 78.0 |
| *Geometry of the state* | | |
| &emsp;Affine-invariant averaging | 81.9 | 75.5 |
| *Root refresh interval* | | |
| &emsp;$`\tau_{\mathrm{root}}=1`$ | 80.8 | 72.7 |
| &emsp;$`\tau_{\mathrm{root}}=50`$ | 81.3 | 77.4 |
| *Tile size* | | |
| &emsp;64 | 81.0 | 77.4 |
| &emsp;128 | 80.8 | 72.7 |
| *State coefficient* | | |
| &emsp;$`\beta_2=0.9`$ | 80.7 | 75.8 |
| &emsp;$`\beta_2=0.95`$ | 80.8 | 75.7 |
| &emsp;$`\beta_2=0.995`$ | 80.8 | 81.1 |
| &emsp;$`\beta_2=0.999`$ | 27.6 | 15.5 |

</div>

Affine-invariant averaging leaves the plateau earlier but degrades later, ending 2.5 points below the full method. A smaller $`\beta_2`$ shortens the plateau at a cost in final accuracy, and with $`\beta_2=0.999`$ the run never leaves it within the budget, as the crossing time of Proposition 4.5 predicts.

</details>

<p align="center">
  <img src="assets/results/barycenter.png" width="62%" alt="BW distance to the barycenter over 1000 updates for Euclidean, log-Euclidean, affine-invariant, and Bures averaging">
</p>
<p align="center">
  <i><b>Figure 4. Distance to the BW barycenter</b> of a static population of 8×8 noncommuting statistics, for four averaging rules with α&nbsp;=&nbsp;0.01 started at the identity.</i>
</p>

**Only the Bures state finds the barycenter.** For a static population of noncommuting statistics, only the Bures state settles at the BW barycenter, as Theorem 4.11 predicts. It ends about five times closer than any other rule (Table 13). The Euclidean state passes near the barycenter on its way to the arithmetic mean, where it settles, and log-Euclidean and affine-invariant averaging end up no closer.

<details>
<summary><b>Table 13.</b> Barycenter tracking with four averaging rules</summary>
<br>

<p align="center"><b>Table 13.</b> Barycenter tracking with four averaging rules (d&nbsp;=&nbsp;8, α&nbsp;=&nbsp;0.01, 1000 updates from the identity), in units of 10<sup>−2</sup>. Mean and final distance: BW distance to the barycenter, averaged over the run and at its end; root error: mean operator-norm distance between the inverse square roots of the state and of the barycenter.</p>

<div align="center">

| Averaging rule | Mean distance | Final distance | Root error |
|:--|:--:|:--:|:--:|
| Euclidean | 13.6 | 13.9 | 4.3 |
| **Bures (BuresMomentum)** | **8.8** | **2.8** | **3.0** |
| Log-Euclidean | 20.1 | 13.3 | 6.4 |
| Affine-invariant | 20.1 | 13.3 | 6.4 |

</div>

</details>

### Do the predicted constants hold?

<p align="center"><b>Table 4.</b> Predicted versus measured constants in simulations with known population quantities. Prediction: the formula and the result that gives it; Ratio: measured over predicted value.</p>

<div align="center">

| Quantity | Prediction | Ratio |
|:--|:--|:--:|
| Noise floor, $`\alpha\in[0.005,\,0.3]`$ | $`\alpha v/(2-\alpha)`$ (Prop.&nbsp;4.4) | 0.94–1.05 |
| Noise and drift lag, 9 settings | $`\alpha v/(2-\alpha)+\big[(1-\alpha)\delta/\alpha\big]^2`$ (Cor.&nbsp;C.20) | 0.97–1.02 |
| Excess risk, $`\alpha=0.002,\ 0.001`$ | $`\alpha D_\star/4`$ (Thm.&nbsp;4.11) | 0.98, 1.00 |
| Trace bias, $`\alpha=0.002,\ 0.001`$ | $`\alpha D_\star/2`$ (Thm.&nbsp;4.11) | 0.96, 1.00 |
| Stationarity measure | same-sample bound (Thm.&nbsp;4.7) | 0.14 |

</div>

Here $`v`$ is the variance of the square-root statistics, $`\delta`$ the drift per step, and $`D_\star`$ the Wasserstein variance of the statistics. The noise floor holds to within 6% over a 60-fold range of $`\alpha`$, the noise-plus-drift error to within 3%, and the excess risk and trace bias to within 4% at small gains. The stationarity bound is loose by a factor of about seven, as expected for a bound that covers every same-sample preconditioner.

<details>
<summary><b>Figure 11.</b> Simulation checks</summary>
<br>

<p align="center">
  <img src="assets/results/simulations.png" width="100%" alt="Simulation checks: noise floor, noise and drift, and the same-sample stationarity bound">
</p>
<p align="center">
  <i><b>Figure 11. Simulation checks.</b> (a) Stationary error of the scalar filter at five gains (dots, 400 filters each) and its exact value αv/(2−α) with v&nbsp;=&nbsp;0.04 (line). (b) Tracking error for three gains α and three drifts δ against its prediction, the noise term plus the squared lag; the dashed diagonal marks equality. (c) Observed stationarity measure of a same-sample quadratic (6000 paths, T&nbsp;=&nbsp;512) at two step sizes, the guaranteed bound, and a cruder bound that applies only at the smaller step size; labels give the margin of the bound.</i>
</p>

</details>

### Is the gain stable across runs?

<p align="center">
  <img src="assets/results/runs.png" width="62%" alt="Test accuracy of three independent runs per optimizer in three graph settings, drawn as range bars">
</p>
<p align="center">
  <i><b>Figure 7. Test accuracy in three independent runs</b> of three graph settings. Bars span the runs, dots mark single runs, and ticks mark their mean; panel (a) has a broken axis.</i>
</p>

We repeated three graph settings of Table 2a with two more independent runs at the same rate and budget; the settings were chosen after the first runs. BuresMomentum is the most accurate and the most predictable optimizer: it has the best mean in every setting, wins 17 of the 18 paired comparisons, and its runs span the narrowest range. On Cora/GCNII the Euclidean twin never leaves its plateau, while BuresMomentum stays near 80%.

<details>
<summary><b>Table 8.</b> All repeated runs</summary>
<br>

<p align="center"><b>Table 8.</b> Test accuracy (%) of each optimizer at the validation-selected and at the final checkpoint, for three settings and three independent runs each. <sup>†</sup>: the run never leaves its initial plateau.</p>

<table align="center">
  <thead>
    <tr>
      <th rowspan="2">Run</th>
      <th colspan="3">Validation-selected checkpoint</th>
      <th colspan="3">Final checkpoint</th>
    </tr>
    <tr>
      <th>AdamW</th><th>Euclidean twin</th><th>BuresMomentum</th>
      <th>AdamW</th><th>Euclidean twin</th><th>BuresMomentum</th>
    </tr>
  </thead>
  <tbody>
    <tr><td colspan="7"><i>Cora, GCNII</i></td></tr>
    <tr><td align="center">1</td><td align="center">73.2</td><td align="center">31.9<sup>†</sup></td><td align="center"><b>80.8</b></td><td align="center">72.5</td><td align="center">18.8<sup>†</sup></td><td align="center"><b>73.5</b></td></tr>
    <tr><td align="center">2</td><td align="center">77.6</td><td align="center">20.3<sup>†</sup></td><td align="center"><b>79.4</b></td><td align="center">72.9</td><td align="center">14.0<sup>†</sup></td><td align="center"><b>73.8</b></td></tr>
    <tr><td align="center">3</td><td align="center"><b>81.2</b></td><td align="center">23.5<sup>†</sup></td><td align="center">79.3</td><td align="center"><b>74.3</b></td><td align="center">19.7<sup>†</sup></td><td align="center">72.3</td></tr>
    <tr><td colspan="7"><i>Cora, GraphSAGE</i></td></tr>
    <tr><td align="center">1</td><td align="center">79.6</td><td align="center">74.3</td><td align="center"><b>80.6</b></td><td align="center">77.2</td><td align="center">74.3</td><td align="center"><b>79.7</b></td></tr>
    <tr><td align="center">2</td><td align="center">77.9</td><td align="center">75.2</td><td align="center"><b>80.9</b></td><td align="center">78.0</td><td align="center">75.2</td><td align="center"><b>78.2</b></td></tr>
    <tr><td align="center">3</td><td align="center">78.7</td><td align="center">75.6</td><td align="center"><b>81.4</b></td><td align="center">77.9</td><td align="center">75.6</td><td align="center"><b>79.6</b></td></tr>
    <tr><td colspan="7"><i>PubMed, GAT</i></td></tr>
    <tr><td align="center">1</td><td align="center">75.2</td><td align="center">74.7</td><td align="center"><b>77.7</b></td><td align="center">75.9</td><td align="center">74.7</td><td align="center"><b>78.5</b></td></tr>
    <tr><td align="center">2</td><td align="center">77.7</td><td align="center">75.1</td><td align="center"><b>78.3</b></td><td align="center"><b>77.9</b></td><td align="center">75.4</td><td align="center">77.6</td></tr>
    <tr><td align="center">3</td><td align="center">77.4</td><td align="center">73.5</td><td align="center"><b>78.3</b></td><td align="center"><b>77.7</b></td><td align="center">73.6</td><td align="center">76.7</td></tr>
  </tbody>
</table>

</details>

<details>
<summary><b>Figures 5, 6, and 12.</b> Complete training curves of the LSTMs, the ResNet heads, and all nine graph configurations</summary>
<br>

<p align="center">
  <img src="assets/results/lstm_curves.png" width="100%" alt="Training loss and validation perplexity of the four LSTM language models">
</p>
<p align="center">
  <i><b>Figure 5. LSTM language models.</b> (a)–(d) Training loss, per update (faint) and averaged over 100 updates (bold). (e)–(h) Validation perplexity, evaluated every 100 updates.</i>
</p>

<p align="center">
  <img src="assets/results/resnet_head_curves.png" width="100%" alt="Training loss and validation accuracy of the four ResNet classifier heads">
</p>
<p align="center">
  <i><b>Figure 6. ResNet classifier heads.</b> (a)–(d) Training loss, per epoch (faint) and averaged over 15 epochs (bold). (e)–(h) Validation accuracy, averaged over 20 epochs.</i>
</p>

<p align="center">
  <img src="assets/results/graph_validation_all.png" width="100%" alt="Validation accuracy of all nine graph configurations">
</p>
<p align="center">
  <i><b>Figure 12. Graph networks: validation accuracy</b> of the nine configurations of Table 2a, evaluated every five epochs (faint) and averaged over 20 epochs (bold).</i>
</p>

</details>

## Installation

BuresMomentum needs Python 3.10 or newer and PyTorch 2.1 or newer:

```bash
git clone https://github.com/Hik289/manifold-momentum-optimization.git
cd manifold-momentum-optimization
python -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

The experiments need a few more packages, and the graph experiments also need [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/) built for your PyTorch and CUDA versions:

```bash
python -m pip install -e ".[experiments]"
python -m pip install -e ".[graph]"
```

## Quick start

`MatrixOptimizer` is a drop-in `torch.optim.Optimizer`. Every two-dimensional parameter gets Kronecker states; all other parameters are updated by AdamW inside the same optimizer.

```python
import torch
from torch import nn
from bures.optimizer import MatrixOptimizer

model = nn.Sequential(nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, 4))
optimizer = MatrixOptimizer(model.parameters(), lr=3e-3,
                            covariance_rule="bures")  # "euclidean" gives the paired twin

x, y = torch.randn(256, 32), torch.randint(0, 4, (256,))
for step in range(200):
    optimizer.zero_grad(set_to_none=True)
    loss = nn.functional.cross_entropy(model(x), y)
    loss.backward()
    optimizer.step()
```

To keep some matrices on AdamW, such as embeddings or a convolutional backbone, pass only the chosen parameters to `MatrixOptimizer` and give the rest to `torch.optim.AdamW`, as in the language-model and vision experiments. A small CPU demo runs without downloading any data:

```bash
python examples/quickstart.py
```

<details>
<summary><b>Optimizer arguments</b> and their symbols in the paper</summary>
<br>

| Argument | Symbol | Default | Role |
|:--|:--:|:--:|:--|
| `lr` | $`\eta`$ | `1e-3` | step size |
| `betas` | $`(\beta_1,\beta_2)`$ | `(0.9, 0.99)` | momentum and state averaging, with $`\alpha=1-\beta_2`$ |
| `covariance_rule` | | `"bures"` | `"bures"` or `"euclidean"`; also `"ai"`, `"log_euclidean"`, and `"scale_only"` for comparison |
| `lam_min`, `lam_max` | $`[a,b]`$ | `1e-6`, `1e6` | eigenvalue interval of the states |
| `s_min`, `s_max` | $`[s_-,s_+]`$ | `0.1`, `10.0` | range of the norm-matching scale |
| `tau_root` | $`\tau_{\mathrm{root}}`$ | `10` | steps between inverse-root refreshes |
| `block_size` | | `256` | largest tile side; larger matrices are split into tiles |
| `eps_stat`, `eps_norm` | $`\varepsilon_{\mathrm{stat}},\ \varepsilon_{\mathrm{norm}}`$ | `1e-6`, `1e-12` | regularizers of the statistics and of the scale |
| `weight_decay` | $`\lambda_{\mathrm{wd}}`$ | `0.0` | decoupled weight decay |
| `adamw_eps` | | `1e-8` | epsilon of the AdamW update for non-matrix parameters |
| `state_dtype` | | `torch.float32` | precision of the matrix states |
| `ablation` | | `"full"` | component ablations of Table 3: `left_only`, `right_only`, `identity`, `diagonal`, `rotate`, `permute`, `no_norm`, `no_clip` |

</details>

**Check the transport gap yourself.** The geometric primitives live in `bures.core`. A few lines confirm the identity from the [Method](#method) section:

```python
import torch
from bures.core import bures_barycenter_2pt, bw_distance

def random_spd(d):
    X = torch.randn(d, 2 * d, dtype=torch.float64)
    return X @ X.T / (2 * d) + 0.1 * torch.eye(d, dtype=torch.float64)

A, S, alpha = random_spd(8), random_spd(8), 0.1
gap = (1 - alpha) * A + alpha * S - bures_barycenter_2pt(A, S, alpha)

print(torch.linalg.eigvalsh(gap).min() >= -1e-12)     # the gap is positive semidefinite
print(torch.trace(gap))                               # its trace ...
print(alpha * (1 - alpha) * bw_distance(A, S) ** 2)   # ... is the transport energy
```

## Reproducing the paper

**Settings.** Unless stated otherwise, the matrix optimizers use $`\beta_1=0.9`$, $`\beta_2=0.99`$, $`\tau_{\mathrm{root}}=10`$, $`[s_-,s_+]=[0.1,10]`$, $`[a,b]=[10^{-6},10^{6}]`$, and decoupled weight decay $`10^{-4}`$. The learning rate is $`10^{-3}`$ for graphs and $`3\cdot10^{-4}`$ for language and vision; the Cora diagnostics and ablations use a two-layer GCN at $`10^{-2}`$. The main comparison and the repeated runs cap tiles at 64 (`block` in their job files), and the Cora diagnostics and ablations use the default of 256. Each run writes a JSON record with its full history to `experiments/extension/results/`.

**Data.** PyTorch Geometric downloads Planetoid (Cora, CiteSeer, PubMed) and torchvision downloads CIFAR-10/100 on first use. WikiText-2 and WikiText-103 come from a pinned Hugging Face revision. The word vocabulary (the 8191 most frequent training tokens plus an unknown token) is built from the training split, so the perplexities are not comparable with published full-vocabulary results:

```bash
python experiments/expansion/prepare_data.py
```

Each result comes from one entry point:

```bash
# Table 2 and Figure 2: one job per ID in experiments/expansion/jobs.json, for example
python scripts/run_expansion_job.py exp2_graph_Cora_gcnii_bures_0.001 --device cuda:0

# Table 8 and Figure 7: the 18 repeated runs in multiseed_jobs.json, on four CPU workers
python experiments/expansion/dispatch_multiseed.py

# Figure 3a and Table 9: recorded states on Cora (repeat with --method euclidean and
# --method scale_only)
python experiments/extension/run_task.py --family graph --task Cora --method bures \
    --epochs 1000 --lr 0.01 --data data \
    --out experiments/extension/results/graph_Cora_bures_full.json

# Tables 3 and 11: the same command with one change, such as --ablation left_only,
# --method ai, --tau 1, --block 64, or --beta2 0.9 (each is an ablation_* job in
# experiments/extension/jobs.json)

# Figure 3b-d and Table 10: training with the matching floors 1e-1, 1e-3, and 1e-5
python experiments/extension/run_floor_probe.py

# Figure 4, Figure 11a-b, and Table 13: simulations with known population quantities
python experiments/extension/synthetic_complete.py

# Table 4, Figure 11c, and Tables 14-15: stationary law, same-sample bound, identities
python experiments/tests/test_deep_analysis.py
python experiments/tests/test_polished_theory.py
```

Table 2 uses the graph, LSTM, and ResNet-head jobs of `jobs.json` with AdamW, the Euclidean twin, and BuresMomentum. Its GRU, Transformer, MLP, tabular, and SGD-momentum entries are extra runs that the paper does not report.

<details>
<summary><b>Repository structure</b></summary>
<br>

```text
manifold-momentum-optimization/
├── experiments/
│   ├── bures/          # MatrixOptimizer (BuresMomentum and its twin) and BW primitives
│   ├── expansion/      # main comparison and repeated runs: jobs, runners, data
│   ├── extension/      # Cora diagnostics, matching floors, ablations, simulations
│   ├── pipeline/       # optimizer diagnostics and smoke tests
│   ├── tests/          # numerical checks of the geometry, the optimizer, and the theory
│   └── ...             # earlier exploratory studies, not used in the paper
├── data/synthetic/     # SPD sequence generators and a separate NumPy BW implementation
├── examples/           # quickstart.py: a CPU demo without downloads
├── scripts/            # run_expansion_job.py: one main-comparison job by its ID
└── assets/             # README figures and the script that draws Figure 1
```

</details>

## Tests

The numerical checks cover SPD matrices, BW transport, the covariance updates, split matrix tiles, cached inverse roots, and lower-precision states. GitHub Actions runs them, together with the CPU demo, on every push and pull request:

```bash
python -m pip install -e ".[test]"
python experiments/tests/test_numerical.py --out /tmp/bures-numerical.json
```

Further scripts check identities and inequalities of the theory in double precision:

```bash
python experiments/tests/test_formal_analysis.py
python experiments/tests/test_theory_links.py
```

Figure 1 is drawn from [`assets/method_layout.json`](assets/method_layout.json) with Matplotlib alone:

```bash
python assets/draw_method_update.py
```

## Limitations

- **Cost.** The transport map needs two symmetric eigendecompositions per factor and step, whereas the Euclidean twin decomposes only at root refreshes. Our implementation does not amortize or batch them, and a 1000-epoch GCN run with BuresMomentum took 3.6 to 6.5 times as long as the same run with the twin (on a shared machine, so the timings are descriptive, not a controlled benchmark).
- **Scale.** All experiments use small and medium models. Large Transformer language models, other recurrent cells, and full-network vision training remain to be evaluated.
- **Large learning rates.** In screening runs, BuresMomentum tolerated a narrower range of large learning rates than its twin. Gradient clipping, double-precision statistics, and a zero matching floor restored stable training.
- **Statistical scope.** Most comparisons use a single run, and the three settings of the repeated runs were chosen after the first runs. The theory does not predict which optimizer generalizes better on a given task.

## Citation

If you find this work useful, please cite:

```bibtex
@misc{buresmomentum2026,
  title        = {{BuresMomentum}: Optimal-Transport Averaging for Adaptive Optimization},
  author       = {{BuresMomentum contributors}},
  year         = {2026},
  howpublished = {\url{https://github.com/Hik289/manifold-momentum-optimization}}
}
```

## License

The code is released under the [MIT License](LICENSE); each dataset keeps its own license. The implementation builds on [PyTorch](https://pytorch.org/), [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/), and [torchvision](https://pytorch.org/vision/).
