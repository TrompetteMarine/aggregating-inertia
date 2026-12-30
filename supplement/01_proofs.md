# S1. Proofs

The construction and notation of Appendix A.1 are used throughout; in particular $`\sigma W_t=U_t+\lambda I_t`$ on a cycle that starts at the origin, with $`f\equiv0`$, which is (A.1). Theorems 1–4 and Propositions 5, 7 and 8 are proved in the paper.

## S1.1. Preliminary lemmas

*Proof of Lemma 2.* The first claim holds because $`H\ge\nu`$. By the reflection principle, $`\mathbb E[\exp\big\{2c\sup_{s\le T}|W_s|\big\}]\le4\exp(2c^2T)`$. Hence, by the Cauchy–Schwarz inequality,

```math
\mathbb E\big[\exp\big\{c\sup_{t\le\tau}|W_t|\big\}\big]\le\sum_{n\ge0}\mathbb E\big[\exp\big\{c\sup_{s\le n+1}|W_s|\big\};\ \tau>n\big]\le\sum_{n\ge0}2\exp\{c^2(n+1)\}\exp(-\nu n/2),
```

which is finite when $`c^2<\nu/2`$. Solving (1) with $`f\equiv0`$ and $`U_0=0`$ gives $`U_t=\sigma W_t-\lambda\sigma\int_0^t\exp\{-\lambda(t-s)\}W_s\,\mathrm ds`$, so $`\sup_{t\le\tau}|U_t|\le2\sigma\sup_{t\le\tau}|W_t|`$ and $`|I_\tau|\le\tau\sup_{t\le\tau}|U_t|`$. Under $`\pi`$, $`\mathbb E_\pi|U|^p=\mathbb E\int_0^\tau|U_t|^p\,\mathrm dt/\mathbb E\tau`$ by renewal–reward. $`\square`$

*Proof of Lemma 3.* $`L^f`$ is a $`\mathbb G`$-martingale. On $`\mathcal G_T`$ let $`\mathbb Q`$ have density $`L^f_T`$. Under $`\mathbb Q`$, $`W^f_t=W_t-ft/\sigma`$ is a $`\mathbb G`$-Brownian motion on $`[0,T]`$, and the variables $`E_n`$, being $`\mathcal G_0`$-measurable, keep their law and remain independent of $`W^f`$. Since $`\,\mathrm dU=-\lambda U\,\mathrm dt+\sigma\,\mathrm dW=(-\lambda U+f)\,\mathrm dt+\sigma\,\mathrm dW^f`$, and the reset times are the same functional of $`U`$ and the $`E_n`$ under both measures, the cycle has under $`\mathbb Q`$ the law it has under the force $`f`$. For bounded $`G`$ this gives $`\mathbb E^f[G;\tau\le T]=\mathbb E[G\mathbf 1\{\tau\le T\}L^f_T]=\mathbb E[G\mathbf 1\{\tau\le T\}L^f_\tau]`$, by optional stopping. Let $`T\to\infty`$. Because $`(L^f_\tau)^2\le \exp(2|f||W_\tau|/\sigma)`$, Lemma 2 makes $`L^f_\tau`$ square integrable when $`8f^2/\sigma^2<\nu`$, which gives the claim for bounded $`G`$, and for square-integrable $`G`$ by truncation. $`\square`$

*Proof of Lemma 4.* Analyticity follows from dominated convergence. For $`x\ge-\beta/2`$, $`\exp(-xt)k(t)`$ is dominated by the integrable function $`\exp(\beta t/2)|k(t)|`$. Hence, by the lemma of Riemann and Lebesgue, $`\hat k(x+iy)\to0`$ as $`|y|\to\infty`$, uniformly for $`x`$ in compact sets, because $`x\mapsto \exp(-xt)k`$ is continuous into $`L^1`$. For $`x\to\infty`$, $`|\hat k(x+iy)|\le\int \exp(-xt)|k|\to0`$. Thus $`|g\hat k|<1`$ outside a compact set, the zeros of the analytic function $`1-g\hat k`$ in $`\Re z\ge-\beta/2`$ lie in that compact set and are isolated, hence finite in number, and by Rouché’s theorem they move continuously with $`g`$. $`\square`$

Lemma 4 uses that $`k`$ is a function, without atoms. That is automatic here, because what is fed back is the mean state, which responds continuously to a force. When the fed-back quantity reacts instantly to a disturbance, as an event rate does, its kernel contains an atom, and with a transmission delay roots of the characteristic equation can accumulate at infinity [[1]](README.md#references).

## S1.2. Proof of Lemma 1

Start the population from $`\pi`$. Under the force protocol $`\varepsilon f`$, by the argument of Lemma 3 on the fixed interval $`[0,T]`$, the law of an agent’s process has density $`L_t=\exp(\varepsilon X_t-\varepsilon^2V_t)`$ on $`\mathcal G_t`$ with respect to its law under $`f\equiv0`$, where $`X_t=\sigma^{-1}\int_0^tf_s\,\mathrm dW_s`$ and $`V_t=(2\sigma^2)^{-1}\int_0^tf_s^2\,\mathrm ds`$. The initial law is $`\pi`$ under both measures. Hence $`m^{\varepsilon f}_t=\mathbb E_\pi[U_tL_t]`$. For $`|\varepsilon|\le1`$, Taylor’s theorem gives $`|L_t-1-\varepsilon X_t|\le\varepsilon^2\big[(|X_t|+V_t)^2\exp(|X_t|+V_t)+V_t\big]`$. Since $`X_t`$ is Gaussian with variance at most $`T\sup|f|^2/\sigma^2`$, and $`U_t`$ has the law $`\pi`$, the Cauchy–Schwarz inequality yields

```math
m^{\varepsilon f}_t=\bar m+\varepsilon\,\sigma^{-1}\mathbb E_\pi\Big[U_t\int_0^tf_s\,\mathrm dW_s\Big]+O(\varepsilon^2)\quad\text{uniformly on }[0,T].
```

Let $`K(t)=\mathbb E_\pi[U_tW_t]`$. Itô’s product rule, with $`\,\mathrm dU=-\lambda U\,\mathrm dt+\sigma\,\mathrm dW+(R(U_{t-})-U_{t-})\,\mathrm dN_t`$ and the $`\mathbb F`$-compensator $`H_t\,\mathrm dt`$ of $`N`$, gives

```math
K(t)=\sigma t-\lambda\int_0^tK(s)\,\mathrm ds+\int_0^t\mathbb E_\pi\big[W_s\big(R(U_s)-U_s\big)H_s\big]\,\mathrm ds,
```

so $`K`$ is locally Lipschitz and $`k=\sigma^{-1}K'`$ exists almost everywhere and is locally bounded. Because the process started from $`\pi`$ is stationary, the pair formed by $`(U_{s+r})_{r\ge0}`$ and the increments $`(W_{s+r}-W_s)_{r\ge0}`$ has the same law for every $`s`$. Hence $`\mathbb E_\pi[U_t(W_t-W_s)]=K(t-s)`$ for $`s\le t`$. For a step function $`f=\sum_jc_j\mathbf 1_{(s_{j-1},s_j]}`$ on $`[0,t]`$ this gives

```math
\mathbb E_\pi\Big[U_t\int_0^tf_s\,\mathrm dW_s\Big]=\sum_jc_j\big[K(t-s_{j-1})-K(t-s_j)\big]=\int_0^tf_s\,K'(t-s)\,\mathrm ds .
```

Both sides are continuous in $`f`$ for the norm of $`L^2(0,t)`$, so the identity extends to bounded measurable $`f`$. This proves (4).

## S1.3. Proof of Proposition 1

*Proof of Proposition 1.* (a) On $`[0,\infty)`$, $`\hat k`$ is real and continuous, $`\hat k(0)=S`$, and $`\hat k(x)\to0`$ as $`x\to\infty`$. If $`gS>1`$, the intermediate value theorem gives $`x_*>0`$ with $`g\hat k(x_*)=1`$. If $`gS=1`$, $`z=0`$ is a root. (b) Linear stability excludes roots with $`\Re z\ge0`$, so $`gS<1`$ by (a). Let $`\Phi`$ be the integrable resolvent. With $`r\equiv0`$ and a constant field $`e`$, the solution of (6) is $`m=a+\Phi*a`$ with $`a(t)=e\int_0^tk`$. As $`t\to\infty`$, $`a(t)\to eS`$, and by dominated convergence $`(\Phi*a)(t)\to eS\int\Phi=eS\cdot gS/(1-gS)`$, because $`\hat\Phi(0)=gS/(1-gS)`$. Hence $`m_t\to eS/(1-gS)`$. $`\square`$

## S1.4. Proof of Proposition 2

Because $`\mathscr H(a,x)=h(a)`$, the reset times are a functional of the initial age and the variables $`E_n`$ alone. Couple the system under the force $`\varepsilon f`$ with the system under no force: same initial state drawn from $`\pi`$, same Brownian motion, same reset times. The difference $`D=U^{\varepsilon f}-U`$ satisfies $`\,\mathrm dD=(-\lambda D+\varepsilon f)\,\mathrm dt`$ between resets and $`D_s=R(U_{s-}+D_{s-})-R(U_{s-})`$ at a reset. Let $`\bar D=D/\varepsilon`$. Since $`R`$ is $`1`$-Lipschitz, $`|\bar D_t|\le\int_0^t|f_s|\exp\{-\lambda(t-s)\}\,\mathrm ds`$. There are finitely many resets in $`[0,t]`$. Given the reset times, which are independent of $`W`$, each $`U_{s-}`$ at a reset has a density, because it contains an independent Gaussian increment; and the nondecreasing function $`R`$ is differentiable outside a Lebesgue-null set. So, almost surely, $`R`$ is differentiable at every $`U_{s-}`$, and induction over the intervals between resets gives

```math
\bar D_t\ \to\ \int_0^tf_s\,\exp\{-\lambda(t-s)\}\prod_{s<r\le t:\ \text{reset at }r}R'(U_{r-})\,\mathrm ds\qquad(\varepsilon\to0).
```

By dominated convergence and stationarity, $`(m^{\varepsilon f}_t-\bar m)/\varepsilon=\mathbb E_\pi[\bar D_t]\to\int_0^tf_s\,\kappa(t-s)\,\mathrm ds`$ with $`\kappa(r)=\mathbb E_\pi\big[ \exp(-\lambda r)\prod_{0<s\le r}R'(U_{s-})\big]`$, the product over resets in $`(0,r]`$. By Lemma 1, $`\kappa=k`$ almost everywhere. The same coupling, started from $`(U_0,U_0+\delta)`$ with $`f\equiv0`$, shows that $`\kappa`$ is the response to a unit displacement. Since $`0\le R'\le1`$, the product lies in $`[0,1]`$, which gives the upper bound in (8); it equals one when no reset occurs in $`(0,t]`$, which has probability at least $`\exp(-\bar Ht)`$, which gives the lower bound. Under full resets $`R'\equiv0`$, so the product is the indicator that no reset occurs.

*When a transition is possible.* The upper bound in (8) also says when a transition is possible at all under such rules. In the two examples of Section 2.2 the restoring rate includes the relaxation rate towards the mean, $`\lambda=\lambda_0+\kappa`$, so $`S\le1/(\lambda_0+\kappa)`$ and $`gS\le\kappa\phi/(\lambda_0+\kappa)\le\phi`$: relaxation towards the mean alone, $`\phi=1`$, cannot destabilize the symmetric state, and a transition requires amplification, $`\phi>1`$.

## S1.5. Proof of Proposition 3

*Proof of Proposition 3.* *Reduction.* A stationary state with feedback faces a constant force $`f=\Gamma(m)`$, so by Lemma 5 it is $`\pi_f`$, and its mean solves (11). By symmetry the law of a cycle under $`-f`$ is the mirror image of its law under $`f`$, so $`M`$ is odd; it is real-analytic, and $`M'(0)=S`$ by Proposition 4. Hence $`\mathcal T=M\circ\Gamma`$ is odd and real-analytic near zero, with $`\mathcal T'(0)=gS`$, $`\mathcal T''(0)=0`$ and, by the chain rule and $`M''(0)=\Gamma''(0)=0`$, $`\mathcal T'''(0)=M'''(0)g^3+S\Gamma'''(0)=6c_3`$.

*Branches.* For $`m\ne0`$, $`\mathcal T(m)=m`$ if and only if $`\mathcal T(m)/m-1=0`$. Since $`\mathcal T`$ is odd and analytic, $`\mathcal T(m)/m-1=\tilde Q(m^2,g)`$ with $`\tilde Q`$ analytic near $`(0,1/S)`$, $`\tilde Q(0,g)=gS-1`$ and $`\partial_s\tilde Q(0,1/S)=c_3\ne0`$. By the implicit function theorem, near $`(0,1/S)`$ the zeros of $`\tilde Q`$ form the graph of an analytic function $`s(g)`$ with $`s(1/S)=0`$ and $`s'(1/S)=-\partial_g\tilde Q/\partial_s\tilde Q=-S/c_3`$, so $`s(g)=(1-gS)/c_3+O((gS-1)^2)`$. Nonzero stationary states near the symmetric state exist exactly when $`s(g)>0`$, and they are $`\pm m_*=\pm s(g)^{1/2}`$. Differentiating $`\mathcal T(m)=m+m\tilde Q(m^2,g)`$ gives $`\mathcal T'(m_*)=1+2s\,\partial_s\tilde Q(s,g)=1+2(1-gS)+O((gS-1)^2)`$, which is (13).

*Stability.* Let $`m`$ be any stationary state with feedback, with $`f=\Gamma(m)`$ and $`\Gamma'(m)>0`$. By Lemma 5, to first order a disturbance to the population mean around it solves (6) with kernel $`k_f`$ and coupling $`\Gamma'(m)`$; the kernel has an exponential moment, and $`\Gamma'(m)\int k_f=\Gamma'(m)M'(\Gamma(m))=\mathcal T'(m)`$. If $`\mathcal T'(m)>1`$, Proposition 1(a) gives a real root $`x_*>0`$, so the state is linearly unstable; if $`\mathcal T'(m)<1`$ and $`k_f\ge0`$, Theorem 1(a) gives linear stability. This is (c). Near the bifurcation $`\Gamma'(\pm m_*)`$ is close to $`g>0`$, and by (13) $`\mathcal T'(m_*)>1`$ in case (b) and $`\mathcal T'(m_*)<1`$ in case (a), which gives the stability claims there. If resetting does not depend on the path, $`k_{f_*}=k_0\ge0`$ and $`M(f)=Sf`$ by Lemma 5, so $`M'''(0)=0`$ and $`c_3=S\Gamma'''(0)/6`$. $`\square`$

## S1.6. Proof of Proposition 4

*Step 1: differentiability.* By renewal–reward, the stationary mean under the force $`f`$ is $`M(f)=\mathbb E^f[I_\tau]/\mathbb E^f[\tau]`$. By Lemma 3, $`M(f)=\mathbb E[I_\tau L^f_\tau]/\mathbb E[\tau L^f_\tau]`$. Since $`\partial_fL^f_\tau=(W_\tau/\sigma-f\tau/\sigma^2)L^f_\tau`$, Lemma 2 and dominated convergence allow differentiation at $`f=0`$:

```math
M'(0)=\frac{\mathbb E[I_\tau W_\tau]\,\mathbb E\tau-\mathbb E[I_\tau]\,\mathbb E[\tau W_\tau]}{\sigma\,(\mathbb E\tau)^2}.
```

Symmetry makes the law of a cycle invariant under $`U\mapsto-U`$, so $`\mathbb E[I_\tau]=0`$ and $`M'(0)=\mathbb E[I_\tau W_\tau]/(\sigma\mathbb E\tau)`$. By (A.1), $`\sigma W_\tau=U_{\tau-}+\lambda I_\tau`$, which gives the first form of (14) for $`M'(0)`$.

*Step 2: the second form.* Itô’s formula for $`UI`$, $`I^2`$ and $`U^2`$ on $`[0,\tau)`$, optional stopping, and Lemma 2, which makes the stochastic integrals true martingales, give

```math
\begin{gathered}
\mathbb E[U_{\tau-}I_\tau]=\mathbb E\int_0^\tau(U_t^2-\lambda U_tI_t)\,\mathrm dt,\qquad
\mathbb E[I_\tau^2]=2\mathbb E\int_0^\tau U_tI_t\,\mathrm dt,\\
\mathbb E[U_{\tau-}^2]=\sigma^2\mathbb E\tau-2\lambda\mathbb E\int_0^\tau U_t^2\,\mathrm dt .
\end{gathered}
```

By renewal–reward, $`\mathbb E\int_0^\tau\phi(U_t,I_t)\,\mathrm dt=\mathbb E\tau\cdot\mathbb E_\pi[\phi(U,I)]`$, and $`\mathbb E_\pi U=\mathbb E_\pi I=0`$ by symmetry. The first two identities give the second form of (14) and $`\mathop{\mathrm{Cov}}_\pi(U,I)=\mathbb E[I_\tau^2]/(2\mathbb E\tau)`$; the third gives the formula for $`\mathop{\mathrm{Var}}_\pi U`$.

*Step 3: the kernel and $`S`$.* Start the population from $`\pi`$, let $`W`$ drive an agent from time zero, and let $`\bar W_t=\sigma^{-1}(U_t+\lambda I_t)`$, where $`I_t`$ is the area of the current cycle up to $`t`$; by (A.1), $`\bar W_t`$ is the Brownian increment accumulated since the current cycle began. Let $`T_1`$ be the first reset after zero and $`\ell_t`$ the last reset in $`(0,t]`$. On $`\{T_1>t\}`$, $`W_t=\bar W_t-\bar W_0`$; on $`\{T_1\le t\}`$, $`W_t=\bar W_t+W_{\ell_t}`$. Hence

```math
\mathbb E_\pi[U_tW_t]=\mathbb E_\pi[U_t\bar W_t]-\mathbb E_\pi[U_t\bar W_0;\ T_1>t]+\mathbb E_\pi[U_tW_{\ell_t};\ T_1\le t].
```

By stationarity, $`\mathbb E_\pi[U_t\bar W_t]=\sigma^{-1}\mathbb E_\pi[U(U+\lambda I)]=\sigma M'(0)`$, by Step 2. The last term vanishes. Write it as a sum over the reset times $`T_n\le t`$ of $`\mathbb E_\pi[W_{T_n}\mathbf 1\{T_{n+1}>t\}U_t]`$. At $`T_n`$ the state is reset to the origin and the past is forgotten, so $`\mathbb E[U_t\mathbf 1\{T_{n+1}>t\}\mid\mathcal F_{T_n}]=\mathbb E[U_{t-T_n};\ \tau>t-T_n]`$ for a fresh cycle, which is zero by symmetry. The number of resets in $`[0,t]`$ is dominated by a Poisson variable, so the sum may be taken term by term. Therefore

```math
\int_0^tk(s)\,\mathrm ds=\frac{\mathbb E_\pi[U_tW_t]}{\sigma}=M'(0)-\frac{\varrho(t)}{\sigma},\qquad \varrho(t)=\mathbb E_\pi[U_t\bar W_0;\ T_1>t].
```

By Lemma 2 and Hölder’s inequality, $`|\varrho(t)|\le\|U_t\|_4\|\bar W_0\|_4\mathbb P(T_1>t)^{1/2}\le C\exp(-\nu t/2)`$, so $`S=\int_0^\infty k=M'(0)`$. Finally, Itô’s formula for $`U_t\mathbf 1\{T_1>t\}`$ gives $`\varrho(t)=\varrho(0)-\int_0^t\mathbb E_\pi[\bar W_0(\lambda+H_s)U_s;\ T_1>s]\,\mathrm ds`$, so $`|k(t)|=|\varrho'(t)|/\sigma\le(\lambda+\bar H)\|\bar W_0\|_4\|U_t\|_4\exp(-\nu t/2)/\sigma`$ for almost every $`t`$.

*Step 4: the first moment.* By Step 3 and Fubini’s theorem, $`\int_0^\infty tk(t)\,\mathrm dt=\int_0^\infty\big(S-\int_0^tk\big)\,\mathrm dt=\sigma^{-1}\int_0^\infty\varrho(t)\,\mathrm dt=\sigma^{-1}\mathbb E_\pi\big[\bar W_0\int_0^{T_1} U_t\,\mathrm dt\big]`$, the last integral being the area of the remainder of the cycle in progress at time zero. Under $`\pi`$ that cycle, split at time zero, is a cycle split at a uniform time, so by renewal–reward

```math
\sigma^2\int_0^\infty tk(t)\,\mathrm dt=\frac{\mathbb E\int_0^\tau(U_s+\lambda I_s)(I_\tau-I_s)\,\mathrm ds}{\mathbb E\tau}.
```

Exchanging the order of integration on the triangle $`0\le s\le r\le\tau`$ gives $`\int_0^\tau U_s(I_\tau-I_s)\,\mathrm ds=\int_0^\tau U_rI_r\,\mathrm dr`$ and $`\int_0^\tau I_s(I_\tau-I_s)\,\mathrm ds=\int_0^\tau U_rJ_r\,\mathrm dr`$, with $`J_r=\int_0^rI_s\,\mathrm ds`$. Renewal–reward and symmetry then give (15).

The pattern continues to all moments of the kernel.

**Lemma S1 (Moments of the kernel).** Let Assumption 1 hold with full resets, and let $`I^{(0)}=U`$ and $`I^{(j+1)}_t=\int_0^tI^{(j)}_s\,\mathrm ds`$ over the current cycle. For every $`n\ge0`$,

```math
\frac{1}{n!}\int_0^\infty t^nk(t)\,\mathrm dt=\sigma^{-2}\Big[\mathop{\mathrm{Cov}}_\pi\big(U,I^{(n)}\big)+\lambda\mathop{\mathrm{Cov}}_\pi\big(U,I^{(n+1)}\big)\Big].
```

*Proof.* For $`n=0`$ this is (14). For $`n\ge1`$, Step 3 and Fubini’s theorem give $`\int_0^\infty t^nk=n\int_0^\infty t^{n-1}(S-\int_0^tk)\,\mathrm dt=n\sigma^{-1}\mathbb E_\pi[\bar W_0\int_0^{T_1} t^{n-1}U_t\,\mathrm dt]`$, and renewal–reward turns this into $`n\sigma^{-2}\mathbb E\int_0^\tau(U_s+\lambda I_s)\int_s^\tau(r-s)^{n-1}U_r\,\mathrm dr\,\mathrm ds/\mathbb E\tau`$. Exchanging the order of integration and using Cauchy’s formula $`\int_0^r(r-s)^{n-1}g(s)\,\mathrm ds=(n-1)!\,g^{(n)}(r)`$ for the $`n`$-fold integral $`g^{(n)}`$ of $`g`$ gives $`n!\,\sigma^{-2}\mathbb E\int_0^\tau U_r(I^{(n)}_r+\lambda I^{(n+1)}_r)\,\mathrm dr/\mathbb E\tau`$, and renewal–reward and symmetry give the claim. $`\square`$

## S1.7. Proof of Lemma 6

*Proof of Lemma 6.* Oddness follows from symmetry. Let $`u>0`$, start a cycle in progress at age $`s`$ with state $`u`$, and let $`\bar T`$ be the first time after $`s`$ at which $`U=0`$. On $`[s,\tau\wedge\bar T)`$ the state is positive, and $`\tau\wedge\bar T>s`$ almost surely. On $`\{\bar T<\tau\}`$, the strong Markov property of $`(a,U)`$ and the symmetry of $`h_0`$ make the conditional law of the rest of the cycle invariant under $`U\mapsto-U`$, so $`\mathbb E[\int_{\bar T}^\tau U_t\,\mathrm dt\mid\mathcal F_{\bar T}]=0`$. Hence $`q(s,u)=\mathbb E[\int_s^{\tau\wedge\bar T}U_t\,\mathrm dt]>0`$. $`\square`$

## S1.8. Proof of Lemma 5

*Proof of Lemma 5.* *Background resets.* Build the agent from $`W`$, a Poisson process $`N^\nu`$ of rate $`\nu`$ and an independent Poisson random measure $`Q`$ on $`[[0,\infty)^2`$ with Lebesgue intensity, all independent of each other and of the initial state. Resets are the events of $`N^\nu`$ (*background* resets) together with the times $`t`$ at which $`Q`$ has an atom $`(t,h)`$ with $`h\le H_{t-}-\nu`$; the intensity $`H`$ is evaluated on the current cycle, which restarts at a reset of either type. Given $`W`$, the conditional resetting rate of a reset is $`\nu+(H_t-\nu)=H_t`$, and under full resets the type of a reset is irrelevant to the state after it, so this construction has the law of Appendix A.1. After a background reset the state is a fresh start. The process therefore regenerates at the events of $`N^\nu`$: conditional on $`N^\nu`$, the blocks between its events are independent fresh copies of the residual dynamics (intensity $`H-\nu`$) driven by the increments of $`W`$ and of $`Q`$ over the block, and a block’s length $`\tau^\nu`$ is exponential with mean $`1/\nu`$ and independent of the evolution within the block.

*Stationary state and analyticity.* By regenerative-process theory [2]](README.md#references), there is a unique stationary law $`\pi_f`$, and $`\mathbb E_{\pi_f}[G]=\nu\,\mathbb E^f\big[\int_0^{\tau^\nu} G_t\,\mathrm dt\big]`$ for functionals $`G`$ of the current state, the expectation being over one block; two copies started anywhere coincide after the first event of $`N^\nu`$. In particular $`M(f)=\nu\mathbb E^f[I^c_{\tau^\nu}]`$, $`I^c_{\tau^\nu}=\int_0^{\tau^\nu} U_t\,\mathrm dt`$. For real $`\delta`$, Girsanov’s theorem conditional on $`\tau^\nu`$ gives $`M(f+\delta)=\nu\mathbb E^f[I^c_{\tau^\nu} L^\delta_{\tau^\nu}]`$ with $`L^\delta_{\tau^\nu}=\exp(\delta W_{\tau^\nu}/\sigma-\delta^2\tau^\nu/(2\sigma^2))`$, $`W`$ being the Brownian motion under $`f`$. The power series of $`L^\delta_{\tau^\nu}`$ in $`\delta`$ is dominated by $`\exp\big(|\delta||W_{\tau^\nu}|/\sigma+\delta^2\tau^\nu/(2\sigma^2)\big)`$, whose expectation is at most $`2\mathbb E[\exp(\delta^2\tau^\nu/\sigma^2)]`$, finite for $`|\delta|<\sigma\sqrt\nu`$; with Hölder’s inequality and the moments of $`I^c_{\tau^\nu}`$, the series for $`M(f+\delta)`$ converges for $`|\delta|<\sigma\sqrt\nu`$, so $`M`$ is real-analytic on $`\mathbb R`$.

*The kernel.* The proof of Lemma 1 uses only stationarity and the Girsanov density of an additional force, so it applies around $`\pi_f`$, with $`W`$ the Brownian motion under $`f`$: $`\int_0^tk_f=\sigma^{-1}K(t)`$ with $`K(t)=\mathbb E_{\pi_f}[U_tW_t]`$. On the event $`\{N^\nu_t\ge1\}`$ that $`N^\nu`$ has an event in $`(0,t]`$, let $`\zeta_t`$ be the last one. Then

```math
K(t)=\mathbb E[U_tW_t;\ N^\nu_t=0]+\mathbb E[U_tW_{\zeta_t};\ N^\nu_t\ge1]+\mathbb E[U_t(W_t-W_{\zeta_t});\ N^\nu_t\ge1].
```

Given $`N^\nu`$, $`\zeta_t`$ is a fixed time, and the process after it is a fresh block with no event of $`N^\nu`$ before $`t`$, driven by the increments of $`W`$ and $`Q`$ after $`\zeta_t`$, which are independent of the history up to $`\zeta_t`$, while $`W_{\zeta_t}`$ is independent of $`N^\nu`$ with mean zero. So the second term is zero, and the third is $`\int_0^t\nu \exp(-\nu r)\tilde K(r)\,\mathrm dr`$, where $`\tilde K(r)=\tilde{\mathbb E}[U_rW_r]`$ is computed from a fresh start under the residual intensity $`H-\nu`$ alone. Under the residual dynamics $`U_t`$ and $`W_t`$ have second moments of order $`(1+t)^2`$, so the first term is $`O((1+t)^2\exp(-\nu t))`$ and $`|\tilde K(r)|\le C(1+r)^2`$. Hence

```math
\int_0^\infty k_f=\lim_{t\to\infty}\frac{K(t)}{\sigma}=\frac{\nu}{\sigma}\int_0^\infty \exp(-\nu r)\tilde K(r)\,\mathrm dr=\frac{\nu}{\sigma}\,\mathbb E^f\int_0^{\tau^\nu} U_rW_r\,\mathrm dr .
```

Differentiating $`M(f+\delta)`$ at $`\delta=0`$ gives $`M'(f)=\nu\sigma^{-1}\mathbb E^f[I^c_{\tau^\nu} W_{\tau^\nu}]`$, and the product rule $`\,\mathrm d(I^cW)=UW\,\mathrm dt+I^c\,\mathrm dW`$, with $`\tau^\nu`$ independent of the block’s evolution, gives $`\mathbb E^f[I^c_{\tau^\nu} W_{\tau^\nu}]=\mathbb E^f\int_0^{\tau^\nu} U_rW_r\,\mathrm dr`$. So $`\int_0^\infty k_f=M'(f)`$. For the pointwise bound, $`K`$ is locally Lipschitz with $`K'=\sigma k_f`$ almost everywhere. The third term has derivative $`\nu \exp(-\nu t)\tilde K(t)`$; the first equals $`\exp(-\nu t)\tilde{\mathbb E}_{\pi_f}[U_tW_t]`$, and Itô’s formula gives $`\tfrac{\,\mathrm d}{\,\mathrm dt}\tilde{\mathbb E}_{\pi_f}[U_tW_t]=\sigma-\lambda\tilde{\mathbb E}_{\pi_f}[U_tW_t]-\tilde{\mathbb E}_{\pi_f}[W_tU_t(H_t-\nu)]`$, which is $`O((1+t)^2)`$. Hence $`|k_f(t)|\le C(1+t)^2\exp(-\nu t)`$.

*Path-independent rules.* If $`\mathscr H(a,x)=h(a)`$, reset times are independent of $`W`$, so the coupling of Proposition 2 applies around $`\pi_f`$ and gives $`k_f(t)=\exp(-\lambda t)\mathbb P_{\pi_f}(\text{no reset in }(0,t])`$. The law of reset times, hence of age, does not depend on $`f`$, so $`k_f=k_0\ge0`$. Given the reset times, a fresh cycle has $`\mathbb E^f[U_t]=f(1-\exp(-\lambda t))/\lambda`$ before its reset, so $`M(f)=f\,\mathbb E\int_0^\tau(1-\exp(-\lambda t))/\lambda\,\mathrm dt/\mathbb E\tau=fS`$ by Proposition 6(c). $`\square`$

## S1.9. Proof of Proposition 6

\(a\) By the proof of Theorem 3, the record determines

```math
c(\,\mathrm dt,\,\mathrm du)=\mathbb P(\tau\in\,\mathrm dt,\ U_{\tau-}\in\,\mathrm du)=\bar h(t,u)\,p(t,\,\mathrm du)\,\mathrm dt,
```

and (A.2) with $`\psi(s,u)=Q_{t-s}\varphi(u)`$ gives Duhamel’s formula

```math
\langle p(t),\varphi\rangle=Q_t\varphi(0)-\iint_{[0,t]\times\mathbb R}Q_{t-s}\varphi(u)\,c(\,\mathrm ds,\,\mathrm du),
```

which determines $`p(t,\cdot)`$ from $`c`$, $`\sigma`$ and $`\lambda`$. For $`t>0`$, $`p(t,\,\mathrm du)\ge \exp(-\bar Ht)\,\mathbb P(U^{\mathrm{OU}}_t\in\,\mathrm du)`$ has a positive density, so $`\bar h=\,\mathrm dc/(p\,\mathrm dt)`$ is determined almost everywhere on $`(0,\infty)\times\mathbb R`$. The projected rule is then known, and with it every feature of the projected system. (b) If $`\mathscr H(a,x)=h(a,x_a)`$, then $`\bar h=h`$ almost everywhere, so $`P`$ and $`B`$ coincide. (c) If $`\mathscr H=h(a)`$, the reset time is independent of the path, so given $`\tau=t`$ the state $`U_{t-}`$ is normal with mean zero and variance $`v(t)=\sigma^2(1-\exp(-2\lambda t))/(2\lambda)`$. Since $`\tau`$ has a positive density on $`(0,\infty)`$, $`v`$ is known there, and $`v'(t)=\sigma^2\exp(-2\lambda t)`$ determines $`\sigma`$ and $`\lambda`$. By Proposition 2, $`k(t)=\exp(-\lambda t)\mathbb P_\pi(\text{no reset in }(0,t])`$. Under $`\pi`$, age has density $`\mathbb P(\tau>a)/\mathbb E\tau`$, and the probability of no reset in $`(0,t]`$ from age $`a`$ is $`\mathbb P(\tau>a+t)/\mathbb P(\tau>a)`$. Hence

```math
\begin{aligned}
S&=\frac{1}{\mathbb E\tau}\int_0^\infty\!\!\int_0^\infty \exp(-\lambda t)\mathbb P(\tau>a+t)\,\mathrm da\,\mathrm dt\\
&=\frac{1}{\mathbb E\tau}\int_0^\infty\mathbb P(\tau>b)\int_0^b\exp(-\lambda t)\,\mathrm dt\,\mathrm db=\mathbb E_\pi\Big[\frac{1-\exp(-\lambda a)}{\lambda}\Big].
\end{aligned}
```

(d) Let $`\zeta_2(t)=\mathbb E[U_t^2H_t;\ \tau>t]`$ and $`\zeta_0(t)=\mathbb E[H_t;\ \tau>t]`$, so that $`\mathbb E[\Delta^2\mid\tau=t]=\zeta_2(t)/\zeta_0(t)`$. Since $`|H_t-h_\circ|\le\omega(t)`$, $`\mathbb P(\tau\le t)\le\bar Ht`$ and $`\mathbb EU_t^4=O(t^2)`$, we have $`\zeta_0(t)=h_\circ+O(\omega(t)+t)`$ and $`\zeta_2(t)=h_\circ\sigma^2t+O(t\,\omega(t)+t^{3/2})`$. Hence $`\zeta_2(t)/(t\,\zeta_0(t))\to\sigma^2`$. The formula for $`\lambda`$ is that for $`\mathop{\mathrm{Var}}_\pi U`$ in Proposition 4.
