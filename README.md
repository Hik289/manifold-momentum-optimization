<div align="center">

<h1 align="center">BuresMomentum: Optimal-Transport Averaging for Adaptive Optimization</h1>

<p align="center">
  <i>A one-line, hyperparameter-free change to Shampoo-type optimizers that averages the preconditioner's statistics along the Bures–Wasserstein geodesic.</i>
</p>

<p align="center">
  <a href="#installation"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="#installation"><img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.1+"></a>
  <a href="https://github.com/Hik289/manifold-momentum-optimization/actions/workflows/ci.yml"><img src="https://github.com/Hik289/manifold-momentum-optimization/actions/workflows/ci.yml/badge.svg" alt="Tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0D8479.svg" alt="MIT License"></a>
</p>

<p align="center">
  <a href="#-overview"><b>Overview</b></a> &nbsp;·&nbsp;
  <a href="#-method"><b>Method</b></a> &nbsp;·&nbsp;
  <a href="#-theory-at-a-glance"><b>Theory</b></a> &nbsp;·&nbsp;
  <a href="#-results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#-installation"><b>Installation</b></a> &nbsp;·&nbsp;
  <a href="#-quick-start"><b>Quick start</b></a> &nbsp;·&nbsp;
  <a href="#-reproducing-the-results"><b>Reproduce</b></a> &nbsp;·&nbsp;
  <a href="#-citation"><b>Citation</b></a>
</p>

</div>

<p align="center">
  <img src="assets/fig_buresmomentum_method.png" width="100%" alt="BuresMomentum at a glance: the gradient forms the momentum and two SPD statistics, each state is averaged with its statistic by Bures transport and spectrally clipped, its inverse root preconditions the momentum, and the weights are updated; the Euclidean moving average is the dashed alternative">
</p>

**BuresMomentum** is a matrix optimizer in the Shampoo family. Like Shampoo, it keeps a left and a right Kronecker factor for every weight matrix, and these factors are running averages of positive-definite gradient statistics. Nearly every such method forms the averages with a Euclidean moving average. BuresMomentum instead moves each factor along the **Bures–Wasserstein geodesic** toward its new statistic. This step is the optimal-transport average of the corresponding Gaussian covariances. Momentum, inverse roots, norm matching, and weight decay are unchanged and no hyperparameter is added, so any optimizer that averages SPD statistics, such as Shampoo, SOAP, or K-FAC, can adopt the change.

- **The Euclidean default is biased.** The Euclidean average exceeds the optimal-transport average by a positive semidefinite gap whose trace is $`\alpha(1-\alpha)`$ times the squared transport distance between state and statistic. A Euclidean preconditioner therefore treats gradient noise as signal and adapts slowly when gradients shrink.
- **A calibrated state that adapts twice as fast.** The Bures state settles around the Wasserstein barycenter of the statistics with a dimension-free excess risk, and it forgets a large initialization in half as many steps.
- **Guarantees for the update as implemented.** The angle between each preconditioned step and the gradient obeys a sharp, attained bound, and the update reaches stationarity at the order-optimal rate $`O(T^{-1/2})`$ even though its preconditioner depends on the current minibatch.
- **Better and more stable in practice.** With only the averaging rule changed, BuresMomentum outperforms its Euclidean twin and AdamW in 8 of 9 graph-network and all 4 language-modeling configurations, wins 17 of 18 paired comparisons over repeated runs, and has the smallest run-to-run variance.

## 📖 Overview

Adaptive optimizers precondition each update with running averages of gradient second moments. For a weight matrix $`W\in\mathbb R^{m\times n}`$ with stochastic gradient $`G_t`$, Shampoo-type methods form two symmetric positive-definite (SPD) statistics,

```math
S_{L,t}=\tfrac1n\,G_tG_t^\top+\varepsilon_{\mathrm{stat}}I_m,\qquad
S_{R,t}=\tfrac1m\,G_t^\top G_t+\varepsilon_{\mathrm{stat}}I_n,
```

average them into states $`L_t`$ and $`R_t`$, and precondition with $`L_t^{-1/2}(\,\cdot\,)R_t^{-1/2}`$. The averaging rule is almost always the Euclidean exponential moving average $`L_t=(1-\alpha)L_{t-1}+\alpha S_{L,t}`$ with $`\alpha=1-\beta_2`$, inherited from diagonal methods. The statistics, however, are covariance matrices. Identifying a statistic $`S`$ with the Gaussian $`\mathcal N(0,S)`$ turns averaging into interpolation between Gaussians, whose optimal-transport geometry is the **Bures–Wasserstein (BW)** geometry of SPD matrices.

**One dimension already shows the difference.** For scalar statistics $`S_t=y_t^2`$, the BW average is the square of an EMA of the standard deviations $`y_t`$ and settles near $`(\mathbb E\,y_t)^2`$. The Euclidean EMA settles at

```math
\mathbb E\,y_t^2=(\mathbb E\,y_t)^2+\mathrm{Var}\,y_t ,
```

so it adds the fluctuation of the statistics to their level, which inflates the state and shrinks every preconditioned step. Because the BW state averages square roots, it also forgets a large initial scale at the square of the Euclidean rate. Diagonal methods such as Adam average exactly such scalar statistics, one per coordinate.

**Both effects persist for noncommuting matrices.** For a state $`A`$ and a statistic $`S`$, the Euclidean excess is exactly the transport energy between them:

```math
D_\alpha=\big[(1-\alpha)A+\alpha S\big]-\Gamma_\alpha(A,S)=\alpha(1-\alpha)\,(T-I)\,A\,(T-I)\succeq 0,
\qquad
\mathrm{tr}\,D_\alpha=\alpha(1-\alpha)\,d_{\mathrm{BW}}^2(A,S),
```

where $`\Gamma_\alpha`$ is the BW geodesic step defined below, $`T=T(A,S)`$ is the optimal transport map from $`\mathcal N(0,A)`$ to $`\mathcal N(0,S)`$, and $`d_{\mathrm{BW}}`$ is the 2-Wasserstein distance between the two Gaussians.

## 🧩 Method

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

$`\Gamma_\alpha(A,S)`$ is the two-point Wasserstein barycenter of $`A`$ and $`S`$ with weights $`(1-\alpha,\alpha)`$, that is, McCann's displacement interpolation between $`\mathcal N(0,A)`$ and $`\mathcal N(0,S)`$. When the two matrices commute, with eigenvalues $`a_i`$ and $`b_i`$, it averages standard deviations, $`\lambda_i=\big((1-\alpha)\sqrt{a_i}+\alpha\sqrt{b_i}\big)^2`$. When they do not commute, it also rotates the eigenbasis of the state along the transport path. The weights stay unconstrained, and the geometry acts on the optimizer *state*, not on the parameters.

| | Euclidean twin | **BuresMomentum** |
|:--|:--|:--|
| State update | $`\Pi_{[a,b]}\big[(1-\alpha)L_{t-1}+\alpha S_{L,t}\big]`$ | $`\Pi_{[a,b]}\,\Gamma_\alpha\big(L_{t-1},S_{L,t}\big)`$ |
| Momentum, statistics, clipping, cached inverse roots, norm matching, weight decay, tiling | identical | identical |
| Cubic-cost work per factor | inverse root every $`\tau_{\mathrm{root}}`$ steps | the same, plus two symmetric eigendecompositions per step |

The two optimizers differ in this single line, so every comparison between them isolates the averaging geometry.

### One iteration in detail

<p align="center">
  <img src="assets/fig_buresmomentum_update_detailed.png" width="100%" alt="One BuresMomentum iteration on a matrix tile, from the gradient to the parameter update, with the optimal transport map, the Bures covariance average, and the cached inverse roots">
</p>
<p align="center">
  <i><b>Figure 1. One BuresMomentum iteration on a matrix tile.</b> Top: momentum, two-sided statistics, preconditioning with the cached inverse roots, norm matching, and the decoupled-decay update. Bottom: each state moves toward its statistic along the BW geodesic Γ<sub>α</sub>, is clipped by Π<sub>[a,b]</sub>, and refreshes its inverse root every τ<sub>root</sub> steps. The Euclidean twin replaces only the geodesic step (solid) by the arithmetic average (dashed).</i>
</p>

<details>
<summary><b>Algorithm 1.</b> One BuresMomentum step on a weight tile (click to expand)</summary>
<br>

```math
\begin{aligned}
&\textbf{Input: } \text{gradient } G_t\in\mathbb R^{m\times n};\ \text{states } M_{t-1},L_{t-1},R_{t-1};\ \text{cached roots};\ \eta_t,\ \lambda_{\mathrm{wd}},\ \beta_1;\ \alpha=1-\beta_2\\[4pt]
&M_t=\beta_1M_{t-1}+(1-\beta_1)G_t,\qquad \widehat M_t=M_t/(1-\beta_1^t)\\
&S_L=\tfrac1n\,G_tG_t^\top+\varepsilon_{\mathrm{stat}}I,\qquad S_R=\tfrac1m\,G_t^\top G_t+\varepsilon_{\mathrm{stat}}I\\
&\boxed{\;L_t=\Pi_{[a,b]}\,\Gamma_\alpha(L_{t-1},S_L),\qquad R_t=\Pi_{[a,b]}\,\Gamma_\alpha(R_{t-1},S_R)\;}\qquad\text{Euclidean twin: } L_t=\Pi_{[a,b]}\big[(1-\alpha)L_{t-1}+\alpha S_L\big]\\
&\text{if } t=1 \text{ or } t\bmod\tau_{\mathrm{root}}=0:\qquad \widetilde L_t^{-1/2}=L_t^{-1/2},\qquad \widetilde R_t^{-1/2}=R_t^{-1/2}\\
&D_t^0=\widetilde L_t^{-1/2}\,\widehat M_t\,\widetilde R_t^{-1/2},\qquad
s_t=\mathrm{clip}\Big(\frac{\lVert\widehat M_t\rVert_F}{\lVert D_t^0\rVert_F+\varepsilon_{\mathrm{norm}}},\,s_-,\,s_+\Big)\\
&W_{t+1}=(1-\eta_t\lambda_{\mathrm{wd}})\,W_t-\eta_t\,s_t\,D_t^0
\end{aligned}
```

The boxed line is the only one that differs from the Euclidean twin. Non-matrix parameters are updated by AdamW, and matrices with a dimension above the tile size (256 by default) are split into tiles, each with its own states and cached roots.

</details>

## 📐 Theory at a glance

The results are stated precisely and proved in the accompanying paper. The scripts in [`experiments/tests/`](experiments/tests) check the key identities numerically.

| Result | Statement (informal) and what it means for the optimizer |
|:--|:--|
| **Transport gap** | $`\Gamma_\alpha(A,S)`$ is the unique two-point BW barycenter, and $`(1-\alpha)A+\alpha S-\Gamma_\alpha(A,S)\succeq0`$ with trace $`\alpha(1-\alpha)\,d_{\mathrm{BW}}^2(A,S)`$.<br>*The BW state always has the larger inverse root, so every step of the Euclidean twin is smaller.* |
| **Calibrated state** | For i.i.d. commuting statistics $`S_t=O\,\mathrm{diag}(Y_t^2)\,O^\top`$, the Bures state is centered at the barycenter $`O\,\mathrm{diag}\big((\mathbb E Y_t)^2\big)O^\top`$, and the stationary error of its square root is $`\alpha v/(2-\alpha)`$ with $`v=\mathbb E\lVert Y_t-\mathbb E Y_t\rVert^2`$. The Euclidean state settles at $`\mathbb E S_t`$, which adds $`\mathrm{Var}\,Y_t`$.<br>*The preconditioner does not treat gradient noise as signal.* |
| **Fast adaptation** | From $`c_0I`$ toward a statistic $`sI`$ far below the matching floor $`s_-`$, the crossing times of the floor satisfy $`t_{\mathrm B}/t_{\mathrm E}\to 1/2`$ as $`s\to0`$.<br>*The optimizer leaves the matching floor in about half the steps, without a larger $`\alpha`$ and without a higher noise floor.* |
| **Sharp descent** | The norm-matched direction of tile $`j`$ satisfies $`\langle g_j,d_j\rangle\ge\gamma_j\lVert g_j\rVert^2`$, where $`\gamma_j=2\sqrt{\kappa_j}/(1+\kappa_j)`$ is attained.<br>*No analysis of this update can improve the angle, and eigenvalue clipping keeps it bounded away from zero.* |
| **Order-optimal rate** | With a preconditioner computed from the same minibatch as the gradient, and tuned $`\beta_1`$ and $`\eta`$, the update satisfies $`\tfrac1T\sum_{t}\mathbb E\lVert\nabla f(\theta_t)\rVert^2\le\sqrt{6\sqrt3}\,\kappa\sqrt{L_f\Delta_f\sigma^2/T}+O\big(\kappa\sigma^2\log T/T\big)`$.<br>*The guarantee covers the update as implemented and matches the $`T^{-1/2}`$ lower bound.* |
| **Stationary law** | The clipped chain has a unique invariant law, with Gaussian fluctuations of order $`\sqrt\alpha`$ around the BW barycenter $`C_\star`$ and excess risk $`\alpha D_\star/4+o(\alpha)`$, where $`D_\star=\mathbb E\,d_{\mathrm{BW}}^2(C_\star,S)`$.<br>*A constant $`\alpha`$ costs an amount that does not depend on the dimension.* |
| **PAC-Bayes posterior** | The extra cost of a Gaussian posterior shaped by the state has a closed form. It grows only logarithmically in the condition number of the mismatch between the state and the curvature-regularized precision, and it vanishes exactly when the two are proportional.<br>*A state that tracks curvature loses little by shaping the posterior.* |

## 📊 Results

We compare BuresMomentum with its Euclidean twin, which differs only in the averaging rule, and with AdamW. In each comparison, all optimizers share the architecture, initialization, data order, budget, and learning rate. Checkpoints are selected on validation data, and each test set is evaluated once after training.

### Main results

<p align="center"><b>Table 1.</b> Test performance at the best-validation checkpoint. Columns: dataset and architecture in (a), with their mean; corpus and LSTM width, and dataset and ResNet depth, in (b). Bold: best in the column.</p>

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
      <td align="center">71.2</td><td align="center">24.0</td><td align="center">70.1</td>
      <td align="center">77.2</td><td align="center">31.9</td><td align="center">74.3</td>
      <td align="center">74.7</td><td align="center">40.7</td><td align="center">76.7</td>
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

<p align="center"><b>(b)</b> Language modeling and image classification</p>

<table align="center">
  <thead>
    <tr>
      <th rowspan="3" align="left">Optimizer</th>
      <th colspan="4">LSTM, width 64 / 128: test perplexity ↓</th>
      <th colspan="4">ResNet-18 / 50 head: test accuracy (%) ↑</th>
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

**Graphs: the averaging rule decides whether deep networks train.** BuresMomentum is the best optimizer in eight of the nine graph configurations and has the highest mean accuracy, far ahead of its Euclidean twin. The one exception, CiteSeer/GAT, is within one point. **Language models: an early lead that persists.** It reaches the lowest perplexity in all four LSTM configurations, and its lead over the twin grows with both width and corpus size. **Vision heads: a gain on a shared backbone.** AdamW trains the backbone in every run, so only the optimizer of the head changes. BuresMomentum still beats AdamW everywhere, by about two points on CIFAR-100, and it matches or beats its twin.

> [!TIP]
> **Takeaway.** Changing only the averaging rule turns a preconditioner that can stall into the best or tied-best optimizer in 16 of the 17 configurations.

### Training dynamics

<p align="center">
  <img src="assets/results/dynamics.png" width="100%" alt="Validation accuracy of three graph networks and validation perplexity of three LSTM language models for AdamW, the Euclidean twin, and BuresMomentum">
</p>
<p align="center">
  <i><b>Figure 2. Validation curves.</b> (a)–(c) Validation accuracy of graph networks, evaluated every five epochs (faint) and averaged over 20 epochs (bold). (d)–(f) Validation perplexity of LSTM language models.</i>
</p>

Both matrix methods begin on a plateau whose length depends on how fast their states adapt. The Bures state loses its initial scale at the square of the Euclidean rate, so BuresMomentum leaves the plateau several hundred epochs before its Euclidean twin, which never leaves it on the eight-layer GCNII within the budget. AdamW rises first but levels off lower on GCNII. On the language models the lead of BuresMomentum appears within the first thousand updates, while its twin is still on the plateau, and lasts until the end of training.

### Is the gain stable across runs?

<p align="center">
  <img src="assets/results/runs.png" width="62%" alt="Test accuracy of three independent runs per optimizer in three graph settings, drawn as range bars">
</p>
<p align="center">
  <i><b>Figure 3. Test accuracy in three independent runs</b> of three graph settings. Bars span the runs, dots mark single runs, and ticks mark their mean; panel (a) has a broken axis.</i>
</p>

We repeated three graph settings with two more independent runs at the same learning rate and budget. The settings were chosen after the first runs. BuresMomentum is both the most accurate and the most predictable optimizer. It has the best mean in every setting, wins 17 of the 18 paired comparisons with the two references, and its runs span the narrowest range. On Cora/GCNII the Euclidean twin fails in every run, while BuresMomentum stays near 80%.

### Where does the gain come from?

<p align="center">
  <img src="assets/results/mechanism.png" width="100%" alt="Largest eigenvalue of the recorded left state against its prediction, and training loss for three matching floors">
</p>
<p align="center">
  <i><b>Figure 4. State adaptation and plateau length on Cora</b> (two-layer GCN, β<sub>2</sub>&nbsp;=&nbsp;0.99). (a) Largest eigenvalue of the left state, recorded (circles) and predicted (lines); t<sub>B</sub> and t<sub>E</sub> mark when each state crosses the floor s<sub>−</sub>&nbsp;=&nbsp;0.1. (b)–(d) Training loss for the floors s<sub>−</sub>&nbsp;=&nbsp;10<sup>−1</sup>, 10<sup>−3</sup>, and 10<sup>−5</sup>.</i>
</p>

**Adaptation speed.** Starting from the identity, the Bures state should contract at the square of the Euclidean rate and reach the matching floor $`s_-`$ in about half the steps. The recorded states in Figure 4a confirm both predictions. The largest eigenvalue of the Bures state is the square of the Euclidean one, both follow the closed-form prediction over five orders of magnitude, and the crossing times $`t_{\mathrm B}\approx115`$ and $`t_{\mathrm E}\approx229`$ have the predicted ratio $`\tfrac12`$. Once a state is below the floor, the matching gain grows, so the floor determines when fast progress begins (Figure 4b–d). At $`s_-=0.1`$, BuresMomentum leaves the plateau after about 450 epochs and its twin after about 800. At $`s_-=10^{-3}`$, only BuresMomentum leaves it within the budget, and at $`s_-=10^{-5}`$ neither does. The same mechanism produces the plateaus in Figure 2.

**Ablations.** Table 2 changes one component at a time. Removing either Kronecker factor costs over 30 points, and removing both reduces the method to momentum SGD. The eigenframe of the state, by contrast, hardly matters. Keeping only its diagonal, rotating it, or permuting its eigenvectors changes the selected accuracy by less than half a point. The gain therefore comes from how the *spectrum* of the state evolves. Norm matching and momentum keep the final iterate stable.

<p align="center"><b>Table 2.</b> Ablations on Cora (two-layer GCN). Selected and Final: test accuracy (%) at the validation-selected and at the final checkpoint when one component is changed.</p>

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

### Tracking the barycenter

<p align="center">
  <img src="assets/results/barycenter.png" width="62%" alt="BW distance to the barycenter over 1000 updates for Euclidean, log-Euclidean, affine-invariant, and Bures averaging">
</p>
<p align="center">
  <i><b>Figure 5. Distance to the BW barycenter</b> of a static population of 8×8 noncommuting statistics, for four averaging rules with α&nbsp;=&nbsp;0.01 started at the identity.</i>
</p>

Only the Bures state settles at the BW barycenter. The Euclidean state passes near the barycenter on its way to the arithmetic mean, where it settles, as the theory predicts, and log-Euclidean and affine-invariant averaging end up no closer. At the end of the run the Bures state is about five times closer than any other rule.

### Do the predicted constants hold?

<p align="center"><b>Table 3.</b> Predicted versus measured constants in simulations with known population quantities. Prediction: the formula that gives the constant; Ratio: measured over predicted value.</p>

<div align="center">

| Quantity | Prediction | Ratio |
|:--|:--|:--:|
| Noise floor, $`\alpha\in[0.005,\,0.3]`$ | $`\alpha v/(2-\alpha)`$ | 0.94–1.05 |
| Noise and drift lag, 9 settings | $`\beta_2^2\Delta^2/\alpha^2+\alpha\sigma^2/(2-\alpha)`$ | 0.97–1.02 |
| Excess risk, $`\alpha=0.002,\ 0.001`$ | $`\alpha D_\star/4`$ | 0.98, 1.00 |
| Trace bias, $`\alpha=0.002,\ 0.001`$ | $`\alpha D_\star/2`$ | 0.96, 1.00 |
| Stationarity measure | same-batch bound | 0.14 |

</div>

Here $`v`$ is the variance of the square-root statistics, $`\Delta`$ the drift per step, $`\sigma^2`$ the noise variance, and $`D_\star`$ the BW variance of the statistics around their barycenter.

The noise floor holds to within 6% over a 60-fold range of $`\alpha`$, noise and drift add as predicted to within 3%, the excess risk and the trace bias converge to their constants as $`\alpha\to0`$, and the observed stationarity measure stays a factor of seven below its bound.

<details>
<summary><b>More results</b>: simulation checks, all nine graph configurations, LSTM training curves, and ResNet heads (click to expand)</summary>
<br>

<p align="center">
  <img src="assets/results/simulations.png" width="100%" alt="Simulation checks: noise floor, noise and drift, and the same-sample stationarity bound">
</p>
<p align="center">
  <i><b>Simulation checks.</b> (a) Stationary error of the scalar filter at five gains (dots, 400 filters each) and its exact value αv/(2−α) (line). (b) Tracking error for three gains α and three drifts δ against its prediction, the noise term plus the squared lag; the dashed diagonal marks equality. (c) Observed stationarity measure of a same-sample quadratic at two step sizes, the guaranteed bound, and a cruder bound that applies only at the smaller step size; labels give the margin of the bound.</i>
</p>

<p align="center">
  <img src="assets/results/graph_validation_all.png" width="100%" alt="Validation accuracy of all nine graph configurations">
</p>
<p align="center">
  <i><b>Graph networks: validation accuracy</b> of the nine configurations of Table 1a, evaluated every five epochs (faint) and averaged over 20 epochs (bold).</i>
</p>

<p align="center">
  <img src="assets/results/lstm_curves.png" width="100%" alt="Training loss and validation perplexity of the four LSTM language models">
</p>
<p align="center">
  <i><b>LSTM language models.</b> (a)–(d) Training loss, per update (faint) and averaged over 100 updates (bold). (e)–(h) Validation perplexity, evaluated every 100 updates.</i>
</p>

<p align="center">
  <img src="assets/results/resnet_head_curves.png" width="100%" alt="Training loss and validation accuracy of the four ResNet classifier heads">
</p>
<p align="center">
  <i><b>ResNet classifier heads.</b> (a)–(d) Training loss, per epoch (faint) and averaged over 15 epochs (bold). (e)–(h) Validation accuracy, averaged over 20 epochs.</i>
</p>

</details>

<a name="installation"></a>

## 💻 Installation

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

## 🚀 Quick start

`MatrixOptimizer` is a drop-in `torch.optim.Optimizer`. Every two-dimensional parameter receives Kronecker states; all other parameters are updated by AdamW inside the same optimizer.

```python
import torch
from bures.optimizer import MatrixOptimizer

model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.Tanh(), torch.nn.Linear(64, 4))
optimizer = MatrixOptimizer(model.parameters(), lr=3e-3,
                            covariance_rule="bures")  # "euclidean" gives the paired twin

x, y = torch.randn(256, 32), torch.randint(0, 4, (256,))
for step in range(200):
    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(model(x), y)
    loss.backward()
    optimizer.step()
```

To keep some matrices on AdamW, such as embeddings or a convolutional backbone, pass only the chosen parameters to `MatrixOptimizer` and give the rest to `torch.optim.AdamW`, as in the language-model and vision experiments above. A small CPU demo runs without downloading any data:

```bash
python examples/quickstart.py
```

<details>
<summary><b>Optimizer arguments</b> and their mathematical symbols (click to expand)</summary>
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
| `state_dtype` | | `torch.float32` | precision of the matrix states |
| `ablation` | | `"full"` | component ablations of Table 2: `left_only`, `right_only`, `identity`, `diagonal`, `rotate`, `permute`, `no_norm`, `no_clip` |

</details>

**Check the transport gap yourself.** The geometric primitives live in `bures.core`. A few lines confirm the identity from the [Overview](#-overview):

```python
import torch
from bures.core import bures_barycenter_2pt, bw_distance

def random_spd(d):
    X = torch.randn(d, 2 * d, dtype=torch.float64)
    return X @ X.T / (2 * d) + 0.1 * torch.eye(d, dtype=torch.float64)

A, S, alpha = random_spd(8), random_spd(8), 0.1
gap = (1 - alpha) * A + alpha * S - bures_barycenter_2pt(A, S, alpha)

print(torch.linalg.eigvalsh(gap).min() >= -1e-12)                    # the gap is positive semidefinite
print(torch.trace(gap), alpha * (1 - alpha) * bw_distance(A, S) ** 2)  # its trace is the transport energy
```

## 🧪 Reproducing the results

**Settings.** Unless stated otherwise, the matrix optimizers use $`\beta_1=0.9`$, $`\beta_2=0.99`$, $`\tau_{\mathrm{root}}=10`$, $`[s_-,s_+]=[0.1,10]`$, and decoupled weight decay $`10^{-4}`$. The learning rate is $`10^{-3}`$ for graphs and $`3\cdot10^{-4}`$ for language and vision; the Cora diagnostics and ablations use a two-layer GCN at $`10^{-2}`$. The main comparison and the repeated runs cap tiles at 64 (`block` in their job files), and the Cora diagnostics and ablations use the default of 256. Each run writes a JSON record with its full history to `experiments/extension/results/`.

**Data.** PyTorch Geometric downloads Planetoid (Cora, CiteSeer, PubMed) and torchvision downloads CIFAR-10/100 on first use. WikiText-2 and WikiText-103 are fetched from a pinned Hugging Face revision, and the word vocabulary is built from the training split:

```bash
python experiments/expansion/prepare_data.py
```

Each result above comes from one entry point:

```bash
# Table 1 and Figure 2: one run per job ID in experiments/expansion/jobs.json, for example
python scripts/run_expansion_job.py exp2_graph_Cora_gcnii_bures_0.001 --device cuda:0

# Figure 3: the 18 repeated runs listed in experiments/expansion/multiseed_jobs.json (four CPU workers)
python experiments/expansion/dispatch_multiseed.py

# Figure 4a: recorded states on Cora (repeat with --method euclidean)
python experiments/extension/run_task.py --family graph --task Cora --method bures --epochs 1000 --lr 0.01 \
    --data data --out experiments/extension/results/graph_Cora_bures_full.json

# Table 2: the same command with one change, such as --ablation left_only, --tau 1, --block 64, or --beta2 0.9
# (every variant is an ablation_* job in experiments/extension/jobs.json)

# Figure 4b-d: training with the matching floors 1e-1, 1e-3, and 1e-5
python experiments/extension/run_floor_probe.py

# Figure 5 and Table 3: simulations with known population quantities
python experiments/extension/synthetic_complete.py
python experiments/tests/test_deep_analysis.py
```

<details>
<summary><b>Repository structure</b> (click to expand)</summary>
<br>

```text
manifold-momentum-optimization/
├── experiments/
│   ├── bures/          # MatrixOptimizer (BuresMomentum and its Euclidean twin), BW primitives
│   ├── expansion/      # main comparison and repeated runs: job lists, runners, data preparation
│   ├── extension/      # Cora diagnostics, matching floors, ablations, simulations
│   ├── pipeline/       # optimizer diagnostics and smoke tests
│   ├── tests/          # numerical checks of the geometry, the optimizer, and the theory
│   └── ...             # earlier exploratory studies, not used in the results above
├── data/synthetic/     # SPD sequence generators and an independent NumPy BW implementation
├── examples/           # quickstart.py: a CPU demo without downloads
├── scripts/            # run_expansion_job.py: one main-comparison job by its ID
└── assets/             # README figures and the script that draws Figure 1
```

</details>

## ✅ Tests

The numerical checks cover SPD matrices, BW transport, the covariance updates, split matrix tiles, cached inverse roots, and lower-precision states. GitHub Actions runs them, together with the CPU demo, on every push and pull request:

```bash
python -m pip install -e ".[test]"
python experiments/tests/test_numerical.py --out /tmp/bures-numerical.json
```

Figure 1 is drawn from [`assets/method_layout.json`](assets/method_layout.json) with Matplotlib alone:

```bash
python assets/draw_method_update.py
```

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@misc{buresmomentum2026,
  title        = {{BuresMomentum}: Optimal-Transport Averaging for Adaptive Optimization},
  author       = {{BuresMomentum contributors}},
  year         = {2026},
  howpublished = {\url{https://github.com/Hik289/manifold-momentum-optimization}}
}
```

## 📜 License

The code is released under the [MIT License](LICENSE). Each dataset keeps its own license.
