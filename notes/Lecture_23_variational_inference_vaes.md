# Lecture 23 — Variational Inference: From Bayesian Neural Networks to Variational Autoencoders

**ENM 5310 — Data-driven Modeling and Probabilistic Scientific Computing**

**Builds on:** Lecture 2 (conditioning a joint Gaussian), Lecture 3 (KL divergence, entropy), Lecture 4 (MLE as minimizing a KL divergence; the SVD), Lecture 7 (Bayesian linear regression; linear Gaussian systems), Lecture 13 (backpropagation, dropout), Lecture 22 §§1–6 and §8 (the Bayesian model average; Bayesian last layer; MC dropout; deep ensembles; SWAG; randomized priors; Langevin dynamics and SGLD).

**Reading:** Blei, Kucukelbir & McAuliffe (2017), *Variational Inference: A Review for Statisticians*, JASA, §§1–4. Murphy I §20.1–20.3 (PCA, probabilistic PCA, autoencoders and VAEs). Kingma & Welling (2019), *An Introduction to Variational Autoencoders*, Foundations and Trends in ML, Ch. 1–2. Optional: Murphy II Ch. 10 (variational inference) and Ch. 21 (VAEs); Tipping & Bishop (1999), *Probabilistic Principal Component Analysis*.

**Where we are.** Lecture 22 covered the practical routes to epistemic uncertainty in deep learning — a Bayesian last layer, MC dropout, deep ensembles, SWAG, randomized priors — and one principled route, sampling with Langevin dynamics. Every one of them produces a set of plausible networks. None of them says *which distribution* it is approximating, or how far it is from the posterior.

**The point of this lecture.** Variational inference turns Bayesian inference into optimization: choose a family of tractable distributions and find the member closest to the posterior. It applies to any model with unknown quantities, and it comes with a single objective, the **evidence lower bound (ELBO)**, and a single gradient tool, the **reparameterization trick**. We develop it once, in general, and then apply it twice:

1. **Unknown parameters:** the posterior over a neural network's weights (Bayes by Backprop). This completes Lecture 22 and explains MC dropout.
2. **Unknown latent variables:** one per data point. Starting from probabilistic PCA, where everything is exact, we arrive at the **variational autoencoder**, the first deep generative model of this section — a model of the full distribution of the data, and so of its aleatoric uncertainty.

---

### Notation

| Symbol | Meaning |
|---|---|
| $x\in\mathbb{R}^D$ | an observed data point; $\{x_n\}_{n=1}^N$ the dataset |
| $\hat p(x)=\frac1N\sum_{n=1}^N\delta(x-x_n)$ | empirical distribution of the data (written $q(x)$ elsewhere in the course; here $q$ is reserved for variational distributions) |
| $z$ | unknown quantity: weights $\theta$ in §2, a latent variable in §§3–5 |
| $p(z)$, $p(x\mid z)$, $p(z\mid x)$ | prior, likelihood, posterior |
| $p(x)=\int p(x\mid z)p(z)\,dz$ | evidence (marginal likelihood) |
| $q_\phi(z)$, $q_\phi(z\mid x)$ | variational distribution with variational parameters $\phi$; in §§4–5, the encoder |
| $p_\theta(x\mid z)$ | decoder with parameters $\theta$ (§§4–5) |
| $\mathcal L(\phi)$, $\mathcal L(\theta,\phi;x)$ | evidence lower bound |
| $d$ | latent dimension |
| $\varepsilon\sim\mathcal N(0,I)$ | auxiliary noise for reparameterization |

In Lecture 22 the variational parameters were written $\psi$, because $\phi$ denoted features. From now on $\phi$ is the standard name for variational (encoder) parameters.


**Learning objectives.** After this lecture you should be able to:

1. Derive the ELBO in two ways, decompose the log evidence into ELBO plus a KL gap, and interpret the ELBO's terms.
2. Explain why VI minimizes the reverse KL $\mathrm{KL}(q\,\|\,p)$, and compute the mean-field approximation of a correlated Gaussian to show what this does to the variance.
3. Derive the score-function and reparameterization gradient estimators, and say when each applies and which has lower variance.
4. Write Bayes by Backprop, including its minibatch estimator and the local reparameterization trick, and state its failure modes.
5. Write probabilistic PCA, derive its marginal and posterior, and show that it reduces to PCA as the noise vanishes.
6. Write the VAE model and its per-example ELBO, derive the closed-form KL term, and train a VAE with the reparameterization trick.
7. Explain amortization, the approximation and amortization gaps, posterior collapse and the role of the decoder variance, and evaluate a VAE with an importance-weighted bound.
8. Explain how a conditional VAE represents multimodal aleatoric uncertainty, and why a diffusion model can be viewed as a deep hierarchical VAE.

---

## 0. Two inference problems (3 min)

Bayes' rule gives the posterior over any unknown $z$:

$$
p(z\mid x)=\frac{p(x\mid z)\,p(z)}{p(x)},\qquad p(x)=\int p(x\mid z)\,p(z)\,dz .
$$

The numerator is easy to evaluate. The evidence $p(x)$ is an integral over all values of $z$, and is intractable as soon as the model is nonlinear and $z$ is high-dimensional. Two such problems come up today.

| | Unknown $z$ | How many | Example |
|---|---|---|---|
| **Parameter inference** | weights $\theta$ | one, shared by all data ("global") | Bayesian neural networks (§2) |
| **Latent variable inference** | a hidden cause $z_n$ for each data point | one per data point ("local") | probabilistic PCA, VAEs (§§3–4) |

Lecture 22 attacked the first by sampling (§8 there). Today we attack both with optimization.

---

## 1. Variational inference as a general tool (22 min)

### 1.1 Inference as optimization

Choose a family $\mathcal Q=\{q_\phi(z)\}$ of distributions that are easy to sample and to evaluate, and find the member closest to the posterior:

$$
q_{\phi^\star}=\arg\min_{q_\phi\in\mathcal Q}\ \mathrm{KL}\big(q_\phi(z)\,\big\|\,p(z\mid x)\big).
$$

If the posterior happens to be in $\mathcal Q$, the minimum is zero and VI is exact. Otherwise it returns the best approximation the family allows, in the sense of this particular divergence. Sampling methods (Lecture 22 §8) are asymptotically exact but slow and hard to diagnose; VI is approximate but fast, and it is an ordinary optimization problem — one we already know how to solve with SGD.

### 1.2 The evidence lower bound

The KL above contains the unknown $p(x)$, so it cannot be evaluated directly. It can be rewritten.

**Derivation 1 (the KL identity).**

1. Use $p(z\mid x)=p(x,z)/p(x)$ inside the KL:
$$
\mathrm{KL}\big(q_\phi\,\|\,p(\cdot\mid x)\big)=\mathbb E_{q_\phi}\big[\log q_\phi(z)-\log p(x,z)\big]+\log p(x).
$$
2. Rearrange:
$$
\boxed{\;\log p(x)=\underbrace{\mathbb E_{q_\phi}\big[\log p(x,z)-\log q_\phi(z)\big]}_{\mathcal L(\phi)\ =\ \text{ELBO}}+\mathrm{KL}\big(q_\phi(z)\,\|\,p(z\mid x)\big).\;}
$$
3. The KL is non-negative, so $\mathcal L(\phi)\le\log p(x)$: a lower bound on the log evidence. And because $\log p(x)$ does not depend on $\phi$, **maximizing the ELBO over $\phi$ is the same as minimizing the KL to the posterior.** The gap between the bound and the log evidence is exactly that KL.

**Derivation 2 (Jensen's inequality).** Multiply and divide by $q_\phi$, then use the concavity of $\log$:

$$
\log p(x)=\log\int q_\phi(z)\frac{p(x,z)}{q_\phi(z)}\,dz=\log\mathbb E_{q_\phi}\Big[\frac{p(x,z)}{q_\phi(z)}\Big]\ \ge\ \mathbb E_{q_\phi}\Big[\log\frac{p(x,z)}{q_\phi(z)}\Big]=\mathcal L(\phi).
$$

The first derivation tells you what the gap is; the second is often the quickest way to obtain a bound.

**Three ways to read the ELBO.** Each is a line of algebra from the definition.

| Form | Expression | Reading |
|---|---|---|
| Energy + entropy | $\mathbb E_q[\log p(x,z)]+\mathbb H[q]$ | concentrate $q$ where the joint is large, but keep it spread out |
| Fit − complexity | $\mathbb E_q[\log p(x\mid z)]-\mathrm{KL}\big(q(z)\,\|\,p(z)\big)$ | explain the data, but stay close to the prior |
| Evidence − gap | $\log p(x)-\mathrm{KL}\big(q(z)\,\|\,p(z\mid x)\big)$ | tight exactly when $q$ is the posterior |

If $q$ is restricted to a very narrow Gaussian of fixed width centred at $z^\star$, the entropy is a constant, the energy term is approximately $\log p(x,z^\star)$, and maximizing the ELBO over $z^\star$ gives the MAP estimate. **VI is MAP with a distribution in place of a point.**

The ELBO also matters on its own. Since $\mathcal L\le\log p(x)$, it can stand in for the evidence in model comparison and hyperparameter selection — the variational analogue of maximizing the GP marginal likelihood (Lecture 9). In §4 it becomes the training objective of a generative model.

### 1.3 Why the reverse KL, and what it does

We minimize $\mathrm{KL}(q\,\|\,p)$, not $\mathrm{KL}(p\,\|\,q)$, for one reason: the reverse KL needs only expectations under $q$, which we can sample, and the unnormalized joint $p(x,z)$, which we can evaluate. The forward KL needs expectations under the posterior, which is what we cannot compute.

The choice has consequences. $\mathrm{KL}(q\,\|\,p)=\mathbb E_q[\log q-\log p]$ is huge wherever $q$ puts mass and $p$ does not, and indifferent to regions where $p$ has mass and $q$ does not. So the optimal $q$ hides inside the posterior: it is **mode-seeking and variance-underestimating**. With a multimodal posterior it picks one mode.

**Worked example: mean-field approximation of a correlated Gaussian.** Let the target be $p(z)=\mathcal N(m,\Lambda^{-1})$ in $\mathbb R^2$, with precision matrix $\Lambda$, and approximate it with a factorized Gaussian $q(z)=\mathcal N(z_1\mid\mu_1,s_1^2)\,\mathcal N(z_2\mid\mu_2,s_2^2)$.

1. Up to constants, $-\log p(z)=\tfrac12(z-m)^\top\Lambda(z-m)$. Its expectation under $q$ is
$$
\mathbb E_q\big[-\log p\big]=\tfrac12(\mu-m)^\top\Lambda(\mu-m)+\tfrac12\big(\Lambda_{11}s_1^2+\Lambda_{22}s_2^2\big)+\text{const},
$$
using $\mathbb E_q[(z-\mu)(z-\mu)^\top]=\operatorname{diag}(s_1^2,s_2^2)$.
2. The entropy of $q$ is $\tfrac12\log s_1^2+\tfrac12\log s_2^2+\text{const}$.
3. So $\mathrm{KL}(q\,\|\,p)=\tfrac12(\mu-m)^\top\Lambda(\mu-m)+\sum_i\big(\tfrac12\Lambda_{ii}s_i^2-\tfrac12\log s_i^2\big)+\text{const}$.
4. Setting derivatives to zero: $\mu=m$, and $\Lambda_{ii}-1/s_i^2=0$, so
$$
s_i^2=\frac{1}{\Lambda_{ii}} .
$$

For unit variances and correlation $\rho$, $\Lambda_{ii}=1/(1-\rho^2)$, so $s_i^2=1-\rho^2$. At $\rho=0.9$ the true marginal variance is 1 and the mean-field estimate is $0.19$: the approximation fits inside the narrow diagonal ridge of the posterior. Minimizing the forward KL over the same family would instead match the marginals, $s_i^2=\Sigma_{ii}=1$ — mass-covering rather than mode-seeking. **The mean is right; the uncertainty is badly underestimated.** Strongly correlated posteriors — which is what the weights of a neural network have — are exactly where this bites.

### 1.4 Choosing the family

| Family | Parameters | Captures | Cost |
|---|---|---|---|
| Mean-field Gaussian $\prod_i\mathcal N(z_i\mid\mu_i,\sigma_i^2)$ | $2\dim z$ | marginal location and scale | linear in $\dim z$ |
| Full-covariance Gaussian $\mathcal N(\mu,LL^\top)$, $L$ lower triangular | $\dim z+\tfrac12(\dim z)^2$ | all pairwise correlations | quadratic in $\dim z$ |
| Low-rank plus diagonal | $(r+2)\dim z$ | the leading correlation directions | linear in $\dim z$ |
| Normalizing flows (Rezende & Mohamed, 2015) | a neural network | non-Gaussian, skewed or curved posteriors | a network evaluation per sample |

For millions of weights only the first and third are affordable. For a latent variable with tens of dimensions (§4), any of them is.

### 1.5 Optimizing the ELBO: two gradient estimators

The ELBO is an expectation under $q_\phi$, and the distribution itself depends on $\phi$. We need $\nabla_\phi\mathbb E_{q_\phi}[f(z)]$, with $f(z)=\log p(x,z)-\log q_\phi(z)$ or one of its parts. There are two general estimators.

**The score-function estimator** (REINFORCE; Williams, 1992). Use $\nabla_\phi q_\phi=q_\phi\nabla_\phi\log q_\phi$:

$$
\nabla_\phi\,\mathbb E_{q_\phi}[f(z)]=\int f(z)\,\nabla_\phi q_\phi(z)\,dz=\mathbb E_{q_\phi}\big[f(z)\,\nabla_\phi\log q_\phi(z)\big]\approx\frac1S\sum_{s=1}^{S}f(z_s)\nabla_\phi\log q_\phi(z_s).
$$

It needs only samples from $q$ and evaluations of $f$, so it works for **discrete** $z$ and for **non-differentiable** $f$. Its variance is usually large. Since $\mathbb E_q[\nabla_\phi\log q_\phi]=0$, any constant $b$ can be subtracted from $f$ without bias (a baseline), which helps.

**The reparameterization estimator** (Kingma & Welling, 2014; Rezende et al., 2014). Write the sample as a differentiable function of $\phi$ and parameter-free noise, $z=g_\phi(\varepsilon)$ with $\varepsilon\sim p(\varepsilon)$. For a Gaussian, $z=\mu+\sigma\odot\varepsilon$. Then

$$
\mathbb E_{q_\phi}[f(z)]=\mathbb E_{\varepsilon}\big[f(g_\phi(\varepsilon))\big]\quad\Longrightarrow\quad\nabla_\phi\,\mathbb E_{q_\phi}[f(z)]=\mathbb E_\varepsilon\big[\nabla_zf(z)\,\partial_\phi g_\phi(\varepsilon)\big],
$$

since the distribution of $\varepsilon$ no longer depends on $\phi$. One sample of $\varepsilon$ gives an unbiased gradient, computed by ordinary backpropagation through $f\circ g_\phi$ (Lecture 13 §1). It requires $f$ to be differentiable in $z$ and $z$ to be continuous.

**Why reparameterization usually wins.** It uses the gradient of $f$, not just its value. A one-line comparison: $q=\mathcal N(\mu,1)$, $f(z)=z^2$, at $\mu=0$, where the true gradient $\partial_\mu\mathbb E[z^2]=2\mu=0$.

- Reparameterization: $z=\varepsilon$, estimate $2\varepsilon$, variance $4$.
- Score function: estimate $f(z)\,(z-\mu)=\varepsilon^3$, variance $\mathbb E[\varepsilon^6]=15$.

Both are unbiased; the score-function estimate is almost four times noisier here, and the ratio typically grows with dimension.

### 1.6 The general algorithm

Stochastic-gradient VI (Ranganath et al., 2014; Kingma & Welling, 2014):

1. Sample $\varepsilon_s\sim\mathcal N(0,I)$ and set $z_s=g_\phi(\varepsilon_s)$, for $s=1,\dots,S$ (often $S=1$).
2. Form $\hat{\mathcal L}(\phi)=\frac1S\sum_s\big[\log p(x,z_s)-\log q_\phi(z_s)\big]$, or the fit-minus-complexity form with the KL computed in closed form when it is available (lower variance).
3. Take a gradient step on $-\hat{\mathcal L}$ with Adam (Lecture 13).

That is the entire method. The rest of the lecture is about the choice of model $p(x,z)$ and family $q_\phi$.

> **Remember.** $\log p(x)=\mathcal L(\phi)+\mathrm{KL}(q_\phi\,\|\,p(z\mid x))$, so maximizing the ELBO fits $q$ to the posterior and tightens a lower bound on the evidence. The reverse KL is computable but mode-seeking: for a correlated Gaussian, mean-field gets the mean right and the variance $1/\Lambda_{ii}$ instead of $\Sigma_{ii}$. Gradients come from the score-function estimator (general, noisy) or the reparameterization trick $z=\mu+\sigma\odot\varepsilon$ (continuous, differentiable, low variance).

---

## 2. Example (i): Bayesian neural networks (13 min)

### 2.1 Bayes by Backprop

Set $z=\theta$, the weights. The model is the prior $p(\theta)=\mathcal N(0,\alpha^2I)$ and the likelihood $p(\mathcal D\mid\theta)=\prod_np(y_n\mid x_n,\theta)$. Use a mean-field Gaussian $q_\phi(\theta)=\prod_i\mathcal N(\theta_i\mid\mu_i,\sigma_i^2)$, with $\phi=(\mu,\rho)$ and $\sigma=\log(1+e^\rho)>0$. The ELBO, in fit-minus-complexity form, is

$$
\mathcal L(\phi)=\sum_{n=1}^N\mathbb E_{q_\phi}\big[\log p(y_n\mid x_n,\theta)\big]-\mathrm{KL}\big(q_\phi(\theta)\,\|\,p(\theta)\big).
$$

- **The KL term is closed form.** For each weight, $\mathrm{KL}\big(\mathcal N(\mu_i,\sigma_i^2)\,\|\,\mathcal N(0,\alpha^2)\big)=\log\frac{\alpha}{\sigma_i}+\frac{\sigma_i^2+\mu_i^2}{2\alpha^2}-\frac12$, summed over weights.
- **The likelihood term is estimated** with a minibatch $\mathcal B$ of size $B$ and one reparameterized sample $\theta=\mu+\sigma\odot\varepsilon$:
$$
\hat{\mathcal L}(\phi)=\frac NB\sum_{n\in\mathcal B}\log p\big(y_n\mid x_n,\ \mu+\sigma\odot\varepsilon\big)-\mathrm{KL}\big(q_\phi\,\|\,p\big).
$$

Dividing by $N$, the per-example loss is the usual negative log-likelihood (on a noisy network) plus $\tfrac1N\mathrm{KL}$. The KL weight falls as $1/N$: with more data the prior matters less, as it should. This is Bayes by Backprop (Blundell et al., 2015). It doubles the parameter count and, at test time, approximates the predictive by averaging $M$ sampled networks, as in Lecture 22 §1.

### 2.2 The local reparameterization trick

Sampling one weight vector per minibatch makes every example in the batch share the same noise, which correlates their gradients and inflates the variance. Sampling a separate weight matrix per example is too expensive. Kingma, Salimans & Welling (2015) observed that for a dense layer you can sample the **pre-activations** instead.

For one example with input $h$ and independent Gaussian weights $W_{ij}\sim\mathcal N(M_{ij},S_{ij})$, the pre-activation $a_j=\sum_ih_iW_{ij}$ is a sum of independent Gaussians, so

$$
a_j\sim\mathcal N\Big(\sum_ih_iM_{ij},\ \sum_ih_i^2S_{ij}\Big)\qquad\Longrightarrow\qquad a=hM+\sqrt{(h\odot h)S}\odot\varepsilon,\quad\varepsilon\sim\mathcal N(0,I).
$$

This gives each example its own independent noise, at the cost of two matrix products instead of one, and lowers the gradient variance substantially. It is the same trick as §1.5, applied at the level where the randomness enters the computation.

### 2.3 MC dropout, explained

Lecture 22 §3 introduced MC dropout as a heuristic. Multiplying the rows of a weight matrix by Bernoulli masks is a sample from a distribution over weights: each row is either its learned value or zero. Gal & Ghahramani (2016) showed that training with dropout and weight decay approximately maximizes an ELBO for this two-point family, with dropout rate and weight decay jointly determining the implied prior. MC dropout is therefore VI with a fixed, very restrictive family whose spread is set by the dropout rate, not learned. That explains both its appeal — any dropout network already is one — and its limits.

### 2.4 What goes wrong, and the verdict

- **Mode-seeking and variance underestimation** (§1.3): $q$ sits in one mode, and mean-field ignores the strong posterior correlations between weights.
- **No in-between uncertainty.** For single-hidden-layer networks, mean-field Gaussian VI and MC dropout provably cannot increase their uncertainty in the gap between two data clusters (Foong et al., 2020) — the running example of Lecture 22.
- **Underfitting.** For large networks the KL term often dominates, so practitioners down-weight it or "temper" the posterior. That improves accuracy but departs from Bayesian inference (Wenzel et al., 2020).
- **Cost.** Twice the parameters, noisy gradients, and $M$ forward passes at test time.

In practice, mean-field VI over all weights rarely beats a deep ensemble (Lecture 22 §4; Ovadia et al., 2019). Its lasting contribution is not Bayesian neural networks; it is the machinery of §1, which works far better when the unknown is a low-dimensional latent variable rather than millions of weights. That is the rest of the lecture.

> **Remember.** Bayes by Backprop: mean-field Gaussian over weights, closed-form KL to a Gaussian prior, minibatch likelihood scaled by $N/B$, one reparameterized sample per step; per-example loss = NLL $+\,\mathrm{KL}/N$. Local reparameterization samples pre-activations, giving per-example noise. MC dropout is VI with a Bernoulli family. Mean-field VI for whole networks underestimates uncertainty and rarely beats an ensemble.

---

## 3. Latent variable models: from PCA to probabilistic PCA (15 min)

### 3.1 Why latent variables

High-dimensional data in science are usually governed by far fewer degrees of freedom. Snapshots of a flow at $10^5$ grid points are controlled by a handful of coherent structures; images of a material sample vary with a few processing parameters; molecular conformations live near a low-dimensional manifold. A **latent variable model** makes this explicit: an unobserved low-dimensional cause $z\in\mathbb R^d$, $d\ll D$, generates each observation,

$$
z\sim p(z),\qquad x\mid z\sim p(x\mid z),\qquad p(x)=\int p(x\mid z)\,p(z)\,dz .
$$

Two tasks follow: **generation** (sample new $x$ by sampling $z$) and **inference** (given $x$, what $z$ produced it? — the posterior $p(z\mid x)$).

### 3.2 PCA, recalled

Principal component analysis finds the $d$-dimensional linear subspace that best approximates centered data. With the data covariance $S=\frac1N\sum_n(x_n-\bar x)(x_n-\bar x)^\top=U\Lambda U^\top$ (eigenvalues $\lambda_1\ge\lambda_2\ge\cdots$), the optimal subspace is spanned by the top-$d$ eigenvectors $U_d$, the code of a point is $z=U_d^\top(x-\bar x)$, the reconstruction is $\bar x+U_dz$, and the mean squared reconstruction error is $\sum_{j>d}\lambda_j$ (Lecture 4's SVD; Lecture 20 §1.2).

PCA is a deterministic **encoder–decoder**: a linear map down, a linear map back. It is not a probability model. It cannot generate data, it says nothing about how certain the code is, and it has no likelihood with which to compare models or choose $d$.

### 3.3 Probabilistic PCA

Tipping & Bishop (1999) made PCA a generative model:

$$
z\sim\mathcal N(0,I_d),\qquad x\mid z\sim\mathcal N\big(Wz+\mu,\ \sigma^2I_D\big),\qquad W\in\mathbb R^{D\times d}.
$$

Everything about this model is computable, because it is a linear Gaussian system (Lecture 7).

1. **Marginal.** $x=Wz+\mu+\epsilon$ is a linear function of independent Gaussians, so
$$
p(x)=\mathcal N\big(\mu,\ C\big),\qquad C=WW^\top+\sigma^2I_D .
$$
The covariance is low-rank plus isotropic noise: $d$ directions of signal, the rest noise.
2. **Posterior.** Conditioning the joint Gaussian of $(z,x)$ on $x$ (Lecture 2),
$$
p(z\mid x)=\mathcal N\big(M^{-1}W^\top(x-\mu),\ \sigma^2M^{-1}\big),\qquad M=W^\top W+\sigma^2I_d\in\mathbb R^{d\times d}.
$$
The posterior mean is a linear **encoder**; the posterior covariance is the same for every $x$.
3. **Maximum likelihood.** Maximizing $\sum_n\log\mathcal N(x_n\mid\mu,C)$ has a closed-form solution (Tipping & Bishop, 1999): $\mu=\bar x$,
$$
\sigma^2_{\text{ML}}=\frac{1}{D-d}\sum_{j>d}\lambda_j,\qquad W_{\text{ML}}=U_d\big(\Lambda_d-\sigma^2_{\text{ML}}I\big)^{1/2}R,
$$
for any $d\times d$ rotation $R$. The noise variance is the average variance in the discarded directions, and the columns of $W$ span the principal subspace.
4. **The PCA limit.** As $\sigma^2\to0$, the posterior mean becomes $(W^\top W)^{-1}W^\top(x-\mu)$, the least-squares projection onto the column space of $W$ — PCA — and the posterior covariance shrinks to zero.

Three features of this model carry over to VAEs.

- **Rotational non-identifiability.** $p(x)$ depends on $W$ only through $WW^\top$, and an isotropic prior is invariant to rotations, so $W$ and $WR$ define the same model. Individual latent coordinates are not meaningful by themselves.
- **Unused latent dimensions.** If $\lambda_j\le\sigma^2$, the corresponding column of $W_{\text{ML}}$ is zero: that latent direction does not explain any variance beyond the noise, and the model switches it off. This is "posterior collapse" in its simplest form, and it is a property of the likelihood, not of approximate inference (Lucas et al., 2019).
- **Encoder and decoder from one model.** The decoder is $p(x\mid z)$; the encoder is the posterior $p(z\mid x)$. Here both are linear and exact.

### 3.4 The obstacle

Replace the linear map by a neural network, $x\mid z\sim\mathcal N\big(g_\theta(z),\sigma^2I\big)$, so the model can represent a curved manifold of data. Then $p(x)=\int\mathcal N(x\mid g_\theta(z),\sigma^2I)\,\mathcal N(z\mid0,I)\,dz$ has no closed form, the posterior $p(z\mid x)$ is no longer Gaussian, and neither maximum likelihood nor inference is tractable. This is precisely the situation VI was built for.

> **Remember.** PPCA: $z\sim\mathcal N(0,I)$, $x=Wz+\mu+\epsilon$. Marginal $\mathcal N(\mu,WW^\top+\sigma^2I)$; posterior $\mathcal N(M^{-1}W^\top(x-\mu),\sigma^2M^{-1})$; closed-form MLE whose columns span the PCA subspace; PCA as $\sigma^2\to0$. Directions with eigenvalue below the noise variance are switched off. With a nonlinear decoder, nothing is tractable.

---

## 4. Example (ii): variational autoencoders (25 min)

### 4.1 The model

A **variational autoencoder** (Kingma & Welling, 2014; Rezende, Mohamed & Wierstra, 2014) is PPCA with neural networks in place of linear maps:

- **Prior:** $p(z)=\mathcal N(0,I_d)$.
- **Decoder (generative model):** $p_\theta(x\mid z)$, a likelihood whose parameters are computed by a neural network $g_\theta(z)$. For real-valued data, $\mathcal N\big(x\mid g_\theta(z),\sigma_x^2I\big)$; for binary data, $\prod_j\operatorname{Ber}\big(x_j\mid g_\theta(z)_j\big)$.
- **Encoder (inference model):** $q_\phi(z\mid x)=\mathcal N\big(z\mid\mu_\phi(x),\operatorname{diag}\sigma^2_\phi(x)\big)$, a neural network that maps each data point to the parameters of its approximate posterior.

### 4.2 Amortized inference

Applying §1 directly would give each data point its own variational parameters $(\mu_n,\sigma_n)$, optimized separately: $2dN$ parameters, and a new optimization for every new data point. The VAE instead **amortizes** inference: one network $q_\phi(z\mid x)$ predicts the variational parameters for any $x$ in a single forward pass. The cost is a constraint — the encoder may not be able to output the optimal $q$ for every $x$ — which §4.6 quantifies. In PPCA the exact posterior mean is a linear function of $x$; the VAE encoder generalizes that linear map to a network.

### 4.3 The ELBO for one data point

Apply §1.2 with $p(x,z)=p_\theta(x\mid z)p(z)$ and $q=q_\phi(z\mid x)$:

$$
\log p_\theta(x)=\underbrace{\mathbb E_{q_\phi(z\mid x)}\big[\log p_\theta(x\mid z)\big]-\mathrm{KL}\big(q_\phi(z\mid x)\,\|\,p(z)\big)}_{\mathcal L(\theta,\phi;\,x)}+\mathrm{KL}\big(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\big).
$$

The two terms of the ELBO are the autoencoder's two pressures:

- **Reconstruction:** encode $x$ to a distribution over codes, sample a code, decode, and score how well the decoder explains $x$.
- **Regularization:** keep each data point's code distribution close to the prior, so that codes do not collapse to isolated points and the prior can be sampled to generate data.

**Training objective.** Average over the data:

$$
\frac1N\sum_{n=1}^N\mathcal L(\theta,\phi;x_n)\ \le\ \frac1N\sum_{n=1}^N\log p_\theta(x_n)=\mathbb E_{\hat p}\big[\log p_\theta(x)\big].
$$

By Lecture 4, maximizing the right-hand side is maximum likelihood, i.e. minimizing $\mathrm{KL}(\hat p\,\|\,p_\theta)$. So training a VAE does two things at once: it approximately fits the generative model by maximum likelihood (over $\theta$), and it performs variational inference for every data point (over $\phi$). The gap between the two sides is $\mathbb E_{\hat p}\,\mathrm{KL}\big(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\big)$.

### 4.4 Computing the two terms

**The KL term, in closed form.** For $q=\mathcal N(\mu,\operatorname{diag}\sigma^2)$ and $p=\mathcal N(0,I)$ in $d$ dimensions:

1. $\mathbb E_q[\log q(z)]=-\tfrac12\sum_j\big(\log2\pi\sigma_j^2+1\big)$, the negative entropy.
2. $\mathbb E_q[\log p(z)]=-\tfrac12\sum_j\big(\log2\pi+\mu_j^2+\sigma_j^2\big)$, using $\mathbb E_q[z_j^2]=\mu_j^2+\sigma_j^2$.
3. Subtracting,
$$
\mathrm{KL}\big(q\,\|\,p\big)=\frac12\sum_{j=1}^{d}\big(\mu_j^2+\sigma_j^2-1-\log\sigma_j^2\big).
$$

Each term is zero exactly when $\mu_j=0$ and $\sigma_j=1$.

**The reconstruction term, by reparameterization.** Sample $z=\mu_\phi(x)+\sigma_\phi(x)\odot\varepsilon$ with $\varepsilon\sim\mathcal N(0,I)$; one sample per data point per step is standard. For a Gaussian decoder,

$$
\log p_\theta(x\mid z)=-\frac{1}{2\sigma_x^2}\big\lVert x-g_\theta(z)\big\rVert^2-\frac D2\log2\pi\sigma_x^2,
$$

a squared reconstruction error. For a Bernoulli decoder it is a binary cross-entropy. Gradients with respect to $\theta$ pass through the decoder; gradients with respect to $\phi$ pass through the sample $z$ to the encoder, which the reparameterization makes possible.

### 4.5 The algorithm

```python
def elbo(params, x, key):                        # x: (B, D)
    mu, log_var = encoder(params.enc, x)          # (B, d) each
    eps = jax.random.normal(key, mu.shape)
    z = mu + jnp.exp(0.5 * log_var) * eps         # reparameterization
    x_hat = decoder(params.dec, z)                # (B, D) decoder mean
    rec = -0.5 * jnp.sum((x - x_hat)**2, axis=1) / params.sigma_x**2 \
          - 0.5 * x.shape[1] * jnp.log(2 * jnp.pi * params.sigma_x**2)
    kl = 0.5 * jnp.sum(mu**2 + jnp.exp(log_var) - 1.0 - log_var, axis=1)
    return jnp.mean(rec - kl)                     # maximize

loss = lambda p, x, k: -elbo(p, x, k)             # Adam on loss, as in Lecture 13

def sample(params, key, n):                       # generation: prior, then decoder
    z = jax.random.normal(key, (n, d))
    return decoder(params.dec, z)
```

The encoder outputs $\log\sigma^2$ rather than $\sigma$ so that it is unconstrained. Generation uses only the prior and the decoder; inference for a new point uses only the encoder.

### 4.6 What can go wrong

**Two gaps.** The difference between $\log p_\theta(x)$ and the ELBO splits into two parts (Cremer, Li & Duvenaud, 2018):

$$
\log p_\theta(x)-\mathcal L(\theta,\phi;x)=\underbrace{\mathrm{KL}\big(q^\star_x\,\|\,p_\theta(z\mid x)\big)}_{\text{approximation gap: the family}}+\underbrace{\mathrm{KL}\big(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\big)-\mathrm{KL}\big(q^\star_x\,\|\,p_\theta(z\mid x)\big)}_{\text{amortization gap: the encoder}},
$$

where $q^\star_x$ is the best member of the Gaussian family for that $x$. Richer families (flows) shrink the first; larger encoders or a few steps of per-example refinement shrink the second.

**Posterior collapse.** Sometimes training settles where $q_\phi(z\mid x)\approx p(z)$ for every $x$: the KL term is zero, and the decoder ignores $z$ and models the data on its own. This happens with decoders powerful enough to model $x$ without help (autoregressive decoders are the classic case), and — as PPCA showed — in any latent direction whose signal is below the decoder noise. Remedies include annealing the KL weight from 0 to 1 early in training (Bowman et al., 2016), a minimum KL per latent dimension ("free bits"; Kingma et al., 2016), and weaker decoders. To diagnose it, count **active units** (Burda et al., 2016): latent dimension $j$ is active if $\operatorname{Var}_{x}\big(\mathbb E_{q_\phi(z\mid x)}[z_j]\big)$ exceeds a small threshold such as $0.01$.

**The decoder variance is a trade-off knob.** Multiplying the Gaussian-decoder ELBO by $2\sigma_x^2$ gives, up to constants,

$$
-\big\lVert x-g_\theta(z)\big\rVert^2-2\sigma_x^2\,\mathrm{KL}\big(q_\phi(z\mid x)\,\|\,p(z)\big).
$$

So $\sigma_x^2$ sets the relative weight of reconstruction and regularization. A large $\sigma_x^2$ (for instance, fixing $\sigma_x=1$ on data scaled to $[0,1]$) declares most of the image to be noise; the model then uses few latent dimensions and reconstructs blurry averages. Learn $\sigma_x$, or choose it deliberately. The **$\beta$-VAE** (Higgins et al., 2017) weights the KL by an explicit $\beta$; $\beta>1$ pushes toward a more factorized, often more interpretable latent space at the cost of reconstruction quality.

**Blurry samples.** Even with a well-chosen $\sigma_x$, a Gaussian decoder with independent pixel noise must explain all variation it cannot attribute to $z$ as independent noise, so its mean is an average over plausible details. Combined with the mass-covering nature of maximum likelihood ($\mathrm{KL}(\hat p\,\|\,p_\theta)$ penalizes missing any data), VAE samples tend to be smoother than real data. Diffusion models (Lecture 24) remove this limitation.

### 4.7 Evaluating a VAE

Report the test ELBO, and separately its reconstruction and KL terms; a KL near zero signals collapse. Because the ELBO is only a bound, estimate the log-likelihood itself by importance sampling with the encoder as proposal:

$$
\log p_\theta(x)\ \ge\ \mathcal L_K(x)=\mathbb E\Big[\log\frac1K\sum_{k=1}^{K}\frac{p_\theta(x\mid z_k)\,p(z_k)}{q_\phi(z_k\mid x)}\Big],\qquad z_k\sim q_\phi(z\mid x).
$$

$\mathcal L_1$ is the ELBO, $\mathcal L_K$ increases with $K$, and it converges to $\log p_\theta(x)$ as $K\to\infty$ (Burda et al., 2016). The difference between $\mathcal L_{1000}$ and $\mathcal L_1$ estimates the inference gap. Compare against a baseline — PPCA, whose exact log-likelihood is available — and report mean ± std over seeds (Lecture 13 §8).

### 4.8 VAEs in science and engineering

- **Learned coordinates for high-dimensional states.** $\beta$-VAEs have been used to extract a few nearly independent nonlinear modes from turbulent flow snapshots — a nonlinear counterpart of the POD/PCA modes of reduced-order modelling (Eivazi et al., 2022).
- **Design in a continuous latent space.** Encoding molecules into a continuous latent space allows gradient-based or Bayesian optimization of properties there, decoding the result back to a molecule (Gómez-Bombarelli et al., 2018) — Lecture 11's BO, run in a learned space.
- **Compression for larger generative models.** Latent diffusion models train a diffusion model on the latent codes of an autoencoder rather than on raw pixels (Rombach et al., 2022). The VAE is often the first stage of a state-of-the-art system rather than the system itself.

> **Remember.** VAE = PPCA with networks: prior $\mathcal N(0,I)$, decoder $p_\theta(x\mid z)$, amortized encoder $q_\phi(z\mid x)$. Per-example ELBO = reconstruction − $\frac12\sum_j(\mu_j^2+\sigma_j^2-1-\log\sigma_j^2)$, trained by reparameterization. Training is approximate MLE for $\theta$ plus VI for $\phi$. Watch for the approximation and amortization gaps, posterior collapse (count active units), and the decoder variance acting as a hidden $\beta$. Evaluate with the importance-weighted bound.

---

## 5. Conditional VAEs, aleatoric uncertainty, and the road to diffusion (10 min)

### 5.1 Aleatoric uncertainty is a distribution, not an error bar

Lecture 22 modeled aleatoric uncertainty with a Gaussian output, $y\mid x\sim\mathcal N(\mu(x),\sigma^2(x))$. That is adequate for a scalar with unimodal noise. It fails when the conditional distribution is:

- **multimodal** — an inverse problem with several parameter fields consistent with the measurements, or a bifurcating flow that may settle into one of two states;
- **high-dimensional and correlated** — a turbulent velocity field given coarse-scale information, where pixel-wise variances say nothing about which fine-scale fields are actually possible.

What is needed is a model that can **sample** whole, coherent outputs from $p(y\mid x)$ — joint predictions, in the sense of Lecture 22 §6, but for aleatoric rather than epistemic uncertainty.

### 5.2 The conditional VAE

Condition every part of a VAE on the input $x$ (Sohn, Lee & Yan, 2015):

$$
p_\theta(y\mid x)=\int p_\theta(y\mid x,z)\,p_\theta(z\mid x)\,dz,\qquad
\log p_\theta(y\mid x)\ \ge\ \mathbb E_{q_\phi(z\mid x,y)}\big[\log p_\theta(y\mid x,z)\big]-\mathrm{KL}\big(q_\phi(z\mid x,y)\,\|\,p_\theta(z\mid x)\big).
$$

During training the encoder sees both $x$ and the target $y$; at test time, draw $z\sim p_\theta(z\mid x)$ (or simply $\mathcal N(0,I)$) and decode. Each $z$ yields a different, coherent sample $y$. Even with a Gaussian decoder, the mixture over $z$ makes $p_\theta(y\mid x)$ non-Gaussian and possibly multimodal. A surrogate trained this way can return an ensemble of plausible outputs for one input, each internally consistent, rather than a mean with error bars.

Both kinds of uncertainty can now be combined: a conditional generative model for aleatoric uncertainty, and an ensemble of such models (Lecture 22) for epistemic uncertainty about the model itself.

### 5.3 The road to diffusion

A single Gaussian latent layer limits how complex $p(x)$ can be. Stack latent layers, $x\leftarrow z_1\leftarrow z_2\leftarrow\cdots\leftarrow z_T$, and you get a hierarchical VAE, whose ELBO has one KL term per layer. Now make two unusual choices:

1. **Fix the encoder** instead of learning it: each layer adds a little Gaussian noise to the previous one, $q(z_t\mid z_{t-1})=\mathcal N\big(\sqrt{1-\beta_t}\,z_{t-1},\beta_tI\big)$, so after many steps $z_T$ is pure noise.
2. **Learn only the decoder:** a network that removes the noise one step at a time, $p_\theta(z_{t-1}\mid z_t)$.

That is a **diffusion model** (Sohl-Dickstein et al., 2015; Ho et al., 2020), trained by maximizing this ELBO (Kingma et al., 2021). There is no encoder to learn, so there is no amortization gap and no posterior collapse, and each decoding step only has to undo a small amount of noise, which a Gaussian does well. Generation runs the learned denoiser backwards from noise — a discretized stochastic differential equation of the Langevin type seen in Lecture 22 §8. That is the subject of Lecture 24.

---

## 6. Summary (2 min)

Variational inference replaces an intractable posterior by the closest member of a tractable family, measured by the reverse KL. The identity $\log p(x)=\mathrm{ELBO}+\mathrm{KL}(q\,\|\,p(z\mid x))$ makes this an optimization problem with a computable objective, and the reparameterization trick makes its gradients ordinary backpropagation. The reverse KL is mode-seeking and underestimates variance — dramatically so for strongly correlated posteriors. Applied to neural network weights, VI gives Bayes by Backprop, explains MC dropout, and in practice rarely beats ensembles. Applied to per-example latent variables, it turns probabilistic PCA — where everything is exact — into the variational autoencoder, whose amortized encoder and neural decoder are trained by one objective that is both approximate maximum likelihood and approximate inference. Conditioned on inputs, the VAE represents multimodal aleatoric uncertainty by sampling; stacked with a fixed noising encoder, it becomes a diffusion model.

---

## Code Checkpoint 23

JAX permitted for gradients; models, losses and optimizers are yours. Everything runs on a free Colab GPU or a laptop CPU.

**A. Variational inference by hand.**
1. Target $p(z)=\mathcal N(0,\Sigma)$ in 2D with unit variances and correlation $\rho\in\{0,0.5,0.9,0.99\}$. Fit a mean-field Gaussian by stochastic-gradient ELBO maximization (§1.6). **Report the fitted variances** and compare with $1-\rho^2$ (§1.3).
2. Repeat with a full-covariance Gaussian $\mathcal N(\mu,LL^\top)$. **Report** $\lVert LL^\top-\Sigma\rVert_F$.
3. For the mean-field fit at $\rho=0.9$, estimate the variance of the gradient with respect to $\mu$ using (i) the reparameterization estimator and (ii) the score-function estimator, with one sample each, over 1000 draws at the optimum. **Report the variance ratio.**

**B. PPCA and the linear VAE.** Generate $N=2000$ points in $D=20$ from a PPCA model with $d_{\text{true}}=4$, column norms of $W$ giving signal variances $\{9,4,1,0.25\}$, and $\sigma^2=0.5$.
1. Compute the closed-form MLE (§3.3) with $d=6$. **Report** $\sigma^2_{\text{ML}}$ and the number of nonzero columns of $W_{\text{ML}}$, and explain both with the eigenvalues of the sample covariance.
2. Train a VAE with a linear encoder, a linear decoder and a learned $\sigma_x^2$, with $d=6$. **Report** the largest principal angle between its decoder column space (restricted to active units) and that of $W_{\text{ML}}$, and the number of active units.

**C. A VAE that works, and one that does not.** On MNIST (binarized, Bernoulli decoder) or another dataset of your choice, train an MLP VAE with $d=16$.
1. **Report** test ELBO, its reconstruction and KL terms, and $\mathcal L_{100}$ (§4.7), as mean ± std over 3 seeds.
2. Repeat with KL weight $\beta\in\{0.25,1,4\}$. **Report** the same quantities and the number of active units for each, and show 16 samples from the prior for each. In three sentences, explain the trends.
3. Optional: induce posterior collapse by replacing the decoder with a much more powerful one and removing KL annealing; show it with the active-unit count.

---

## Quiz-eligible facts

1. $\log p(x)=\mathcal L(\phi)+\mathrm{KL}(q_\phi(z)\,\|\,p(z\mid x))$, with $\mathcal L=\mathbb E_q[\log p(x,z)-\log q(z)]$; the ELBO is a lower bound on the log evidence, and maximizing it minimizes the KL to the posterior.
2. Equivalent forms: $\mathbb E_q[\log p(x,z)]+\mathbb H[q]$, and $\mathbb E_q[\log p(x\mid z)]-\mathrm{KL}(q(z)\,\|\,p(z))$.
3. VI uses the reverse KL because it needs only samples from $q$ and the unnormalized joint; it is mode-seeking and underestimates variance.
4. Mean-field approximation of $\mathcal N(m,\Lambda^{-1})$: $\mu=m$, $s_i^2=1/\Lambda_{ii}$; for unit variances and correlation $\rho$, $s_i^2=1-\rho^2$.
5. Score-function estimator: $\nabla_\phi\mathbb E_q[f]=\mathbb E_q[f\,\nabla_\phi\log q_\phi]$ — works for discrete $z$, high variance. Reparameterization: $z=\mu+\sigma\odot\varepsilon$ — needs continuous $z$ and differentiable $f$, low variance.
6. Bayes by Backprop: mean-field Gaussian over weights; per-example loss = NLL $+\,\mathrm{KL}/N$; local reparameterization samples pre-activations $a\sim\mathcal N(hM,(h\odot h)S)$.
7. MC dropout is approximately VI with a Bernoulli variational family.
8. PPCA: $p(x)=\mathcal N(\mu,WW^\top+\sigma^2I)$; $p(z\mid x)=\mathcal N(M^{-1}W^\top(x-\mu),\sigma^2M^{-1})$ with $M=W^\top W+\sigma^2I$; reduces to PCA as $\sigma^2\to0$; latent directions with eigenvalue below $\sigma^2$ are switched off.
9. VAE ELBO: $\mathbb E_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]-\mathrm{KL}(q_\phi(z\mid x)\,\|\,p(z))$; for a diagonal Gaussian encoder and standard normal prior the KL is $\frac12\sum_j(\mu_j^2+\sigma_j^2-1-\log\sigma_j^2)$.
10. Training a VAE maximizes a lower bound on the average log-likelihood (approximate MLE for $\theta$) and performs amortized VI (for $\phi$).
11. Inference gap = approximation gap (variational family) + amortization gap (encoder).
12. Posterior collapse: $q_\phi(z\mid x)\approx p(z)$ for all $x$; diagnosed by active units; remedies include KL annealing and free bits.
13. With a Gaussian decoder, the decoder variance $\sigma_x^2$ weights the KL term like $\beta$.
14. The importance-weighted bound $\mathcal L_K$ increases with $K$ and converges to $\log p_\theta(x)$.
15. A conditional VAE represents a multimodal $p(y\mid x)$ by sampling $z$; a diffusion model is a hierarchical VAE with a fixed noising encoder.

---

## Practice problems

**P1.** An encoder outputs $\mu=(1,0)$ and $\sigma=(1,e^{-1})$ for some $x$. Compute $\mathrm{KL}\big(q(z\mid x)\,\|\,\mathcal N(0,I)\big)$.

*Answer.* Dimension 1: $\tfrac12(1+1-1-0)=\tfrac12$. Dimension 2: $\sigma^2=e^{-2}$, $\log\sigma^2=-2$, so $\tfrac12(0+e^{-2}-1+2)=\tfrac12(1+e^{-2})\approx0.568$. Total $\approx1.068$ nats.

**P2.** For a test image, $\mathcal L_1=-104.2$ and $\mathcal L_{1000}=-99.8$ nats. What is the smallest the inference gap $\mathrm{KL}(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x))$ can be? What would you change to reduce it?

*Answer.* $\log p_\theta(x)\ge\mathcal L_{1000}$, so the gap $\log p_\theta(x)-\mathcal L_1$ is at least $4.4$ nats. Reduce the approximation gap with a richer encoder family (e.g. a flow), or the amortization gap with a larger encoder or a few steps of per-example refinement of $(\mu,\sigma)$.

**P3.** You need gradients of $\mathbb E_{q_\phi(z)}[f(z)]$ where $z$ is a categorical variable over 10 classes. Can you use the reparameterization trick? What estimator would you use, and how would you reduce its variance?

*Answer.* No: a categorical sample is not a differentiable function of $\phi$. Use the score-function estimator $\mathbb E_q[f(z)\nabla_\phi\log q_\phi(z)]$, with a baseline $b$ subtracted from $f$ (unbiased because $\mathbb E_q[\nabla_\phi\log q_\phi]=0$), and more samples. (Continuous relaxations such as Gumbel-softmax are an alternative.)

**P4.** In PPCA, show that the posterior mean tends to the PCA projection as $\sigma^2\to0$, and say what happens to the posterior covariance.

*Answer.* $M=W^\top W+\sigma^2I\to W^\top W$, so the mean $M^{-1}W^\top(x-\mu)\to(W^\top W)^{-1}W^\top(x-\mu)$, the least-squares coefficients of $x-\mu$ in the column space of $W$ — PCA's projection. The covariance $\sigma^2M^{-1}\to0$: the code becomes deterministic.

**P5.** A VAE trained with an autoregressive decoder reaches a good ELBO, but its KL term is $0.01$ nats for every test example and samples from the prior all look alike in structure regardless of $z$. Diagnose and propose two fixes.

*Answer.* Posterior collapse: the decoder models the data without using $z$, so the encoder matches the prior and the KL vanishes; $z$ carries no information. Fixes: anneal the KL weight from 0 to 1 early in training, enforce a minimum KL per dimension (free bits), or weaken the decoder (e.g. limit its receptive field) so it must rely on $z$.

---

## References

- Blei, D. M., Kucukelbir, A., & McAuliffe, J. D. (2017). Variational inference: A review for statisticians. *J. American Statistical Association*, 112(518), 859–877.
- Blundell, C., Cornebise, J., Kavukcuoglu, K., & Wierstra, D. (2015). Weight uncertainty in neural networks. *ICML*.
- Bowman, S. R., Vilnis, L., Vinyals, O., Dai, A. M., Jozefowicz, R., & Bengio, S. (2016). Generating sentences from a continuous space. *CoNLL*.
- Burda, Y., Grosse, R., & Salakhutdinov, R. (2016). Importance weighted autoencoders. *ICLR*.
- Cremer, C., Li, X., & Duvenaud, D. (2018). Inference suboptimality in variational autoencoders. *ICML*.
- Eivazi, H., Le Clainche, S., Hoyas, S., & Vinuesa, R. (2022). Towards extraction of orthogonal and parsimonious non-linear modes from turbulent flows. *Expert Systems with Applications*, 202, 117038.
- Foong, A. Y. K., Burt, D. R., Li, Y., & Turner, R. E. (2020). On the expressiveness of approximate inference in Bayesian neural networks. *NeurIPS*.
- Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian approximation: Representing model uncertainty in deep learning. *ICML*.
- Gómez-Bombarelli, R., et al. (2018). Automatic chemical design using a data-driven continuous representation of molecules. *ACS Central Science*, 4(2), 268–276.
- Higgins, I., et al. (2017). β-VAE: Learning basic visual concepts with a constrained variational framework. *ICLR*.
- Ho, J., Jain, A., & Abbeel, P. (2020). Denoising diffusion probabilistic models. *NeurIPS*.
- Kingma, D. P., & Welling, M. (2014). Auto-encoding variational Bayes. *ICLR*.
- Kingma, D. P., & Welling, M. (2019). An introduction to variational autoencoders. *Foundations and Trends in Machine Learning*, 12(4), 307–392.
- Kingma, D. P., Salimans, T., & Welling, M. (2015). Variational dropout and the local reparameterization trick. *NeurIPS*.
- Kingma, D. P., Salimans, T., Jozefowicz, R., Chen, X., Sutskever, I., & Welling, M. (2016). Improved variational inference with inverse autoregressive flow. *NeurIPS*.
- Kingma, D. P., Salimans, T., Poole, B., & Ho, J. (2021). Variational diffusion models. *NeurIPS*.
- Lucas, J., Tucker, G., Grosse, R., & Norouzi, M. (2019). Don't blame the ELBO! A linear VAE perspective on posterior collapse. *NeurIPS*.
- Murphy, K. P. (2022). *Probabilistic Machine Learning: An Introduction*. MIT Press. Ch. 20.
- Murphy, K. P. (2023). *Probabilistic Machine Learning: Advanced Topics*. MIT Press. Ch. 10 and 21.
- Ovadia, Y., et al. (2019). Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift. *NeurIPS*.
- Ranganath, R., Gerrish, S., & Blei, D. M. (2014). Black box variational inference. *AISTATS*.
- Rezende, D. J., & Mohamed, S. (2015). Variational inference with normalizing flows. *ICML*.
- Rezende, D. J., Mohamed, S., & Wierstra, D. (2014). Stochastic backpropagation and approximate inference in deep generative models. *ICML*.
- Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022). High-resolution image synthesis with latent diffusion models. *CVPR*.
- Sohl-Dickstein, J., Weiss, E., Maheswaranathan, N., & Ganguli, S. (2015). Deep unsupervised learning using nonequilibrium thermodynamics. *ICML*.
- Sohn, K., Lee, H., & Yan, X. (2015). Learning structured output representation using deep conditional generative models. *NeurIPS*.
- Tipping, M. E., & Bishop, C. M. (1999). Probabilistic principal component analysis. *J. Royal Statistical Society B*, 61(3), 611–622.
- Wenzel, F., et al. (2020). How good is the Bayes posterior in deep neural networks really? *ICML*.
- Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8, 229–256.
