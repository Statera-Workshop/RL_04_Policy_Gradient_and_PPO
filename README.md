# WG-RL-04 Policy_Gradient_and_PPO

> Reinforcement-learning working group (Statera-Workshop) · Book: Vol30 Ch02 · Environments: CartPole, FrozenLake, HalfCheetah, InvertedPendulum, MountainCar, MountainCarContinuous

REINFORCE to A2C/A3C, TRPO and PPO, ICM and RND.

Model information in this README is generated from the working-group model list (Excel); each pseudocode block is copied from the header of its code file.

## Models

| ID | Algorithm | Parent → change | Code (one file per environment) | Status | WikiDocs | Book |
|---|---|---|---|---|---|---|
| F01 | REINFORCE | Policy Gradient → Monte-Carlo returns with a value baseline | [CartPole](CartPole/F01_REINFORCE.py)<br>[FrozenLake](FrozenLake/F01_REINFORCE.py)<br>[MountainCar](MountainCar/F01_REINFORCE.py)<br>[MountainCarContinuous](MountainCarContinuous/F01_REINFORCE.py) | Done | F-42, F(PG)-01 | V30 02_01 |
| F02 | Actor-Critic | F01 → one-step TD advantage | [CartPole](CartPole/F02_Actor_Critic.py)<br>[FrozenLake](FrozenLake/F02_Actor_Critic.py)<br>[MountainCar](MountainCar/F02_Actor_Critic.py)<br>[MountainCarContinuous](MountainCarContinuous/F02_Actor_Critic.py) | Done | F-44, F(PG)-02 | V30 02_02 |
| F03 | A2C | F02 → n-step advantage over rollouts | [CartPole](CartPole/F03_A2C.py)<br>[FrozenLake](FrozenLake/F03_A2C.py)<br>[MountainCar](MountainCar/F03_A2C.py)<br>[MountainCarContinuous](MountainCarContinuous/F03_A2C.py) | Done | F-43, F(Gym)-01, F(PG)-03 | V30 02_03 |
| F04 | A3C | F03 → asynchronous workers | [CartPole](CartPole/F04_A3C.py)<br>[MountainCar](MountainCar/F04_A3C.py)<br>[MountainCarContinuous](MountainCarContinuous/F04_A3C.py) | Planned | F-45 | V30 02_04 |
| F05 | GAE | F03 → generalized advantage estimation | [CartPole](CartPole/F05_GAE.py)<br>[FrozenLake](FrozenLake/F05_GAE.py)<br>[HalfCheetah](HalfCheetah/F05_GAE.py)<br>[InvertedPendulum](InvertedPendulum/F05_GAE.py)<br>[MountainCarContinuous](MountainCarContinuous/F05_GAE.py) | Done | F-46.1, F(PG)-04 | V30 02_06 |
| F06 | TNPG | F05 → natural policy gradient | [CartPole](CartPole/F06_TNPG.py)<br>[FrozenLake](FrozenLake/F06_TNPG.py)<br>[HalfCheetah](HalfCheetah/F06_TNPG.py)<br>[InvertedPendulum](InvertedPendulum/F06_TNPG.py)<br>[MountainCarContinuous](MountainCarContinuous/F06_TNPG.py) | Done | F(PG)-05 | V30 02_05 |
| F07 | TRPO | F06 → KL trust region + line search | [CartPole](CartPole/F07_TRPO.py)<br>[FrozenLake](FrozenLake/F07_TRPO.py)<br>[HalfCheetah](HalfCheetah/F07_TRPO.py)<br>[InvertedPendulum](InvertedPendulum/F07_TRPO.py)<br>[MountainCarContinuous](MountainCarContinuous/F07_TRPO.py) | Done | F-47, F(PG)-06 | V30 02_05 |
| F08 | PPO | F07 (F03) → clipped surrogate + GAE | [CartPole](CartPole/F08_PPO.py)<br>[FrozenLake](FrozenLake/F08_PPO.py)<br>[HalfCheetah](HalfCheetah/F08_PPO.py)<br>[InvertedPendulum](InvertedPendulum/F08_PPO.py)<br>[MountainCar](MountainCar/F08_PPO.py)<br>[MountainCarContinuous](MountainCarContinuous/F08_PPO.py) | Done | F-46, F(Gym)-02, F(PG)-07 | V30 02_06 |
| G01 | ICM-PPO | F08 → curiosity bonus from forward/inverse model error | [MountainCar](MountainCar/G01_ICM_PPO.py)<br>[MountainCarContinuous](MountainCarContinuous/G01_ICM_PPO.py) | Done | G-01 | V30 02_07 |
| G02 | PPO-RND | F08 → random network distillation bonus | [MountainCar](MountainCar/G02_PPO_RND.py)<br>[MountainCarContinuous](MountainCarContinuous/G02_PPO_RND.py) | Done | G-02 | V30 02_07 |
| F16 | ACKTR | F03 → K-FAC natural gradient with a trust-region step size | planned: MountainCarCont, CartPole | Planned |  | V30 02_05 |
| F17 | ACER | F03 → off-policy actor-critic with Retrace, truncated importance sampling and bias correction | planned: CartPole | Planned |  | V30 02_03 |
| F18 | PPG (Phasic Policy Gradient) | F08 → PPO policy phase + auxiliary value-distillation phase | planned: MountainCarCont, CartPole | Planned |  | V30 02_06 |
| T01 | RLHF (reward model + PPO) | F08 → Bradley-Terry reward model from preferences + KL-regularized PPO | planned: CartPole | Planned |  | - |
| T02 | DPO | T01 → direct preference optimization without a reward model | planned: CartPole | Planned |  | - |
| T03 | GRPO | F08 → group-relative advantages, critic-free PPO | planned: CartPole | Planned |  | - |
| U01 | CPO | F07 → constrained policy optimization (trust region with a linearized cost limit) | [CartPole](CartPole/U01_CPO.py)<br>[HalfCheetah](HalfCheetah/U01_CPO.py) | Planned |  | V30 02_05 |
| U02 | Lagrangian PPO | F08 → PPO with a Lagrange multiplier on the expected cost | [CartPole](CartPole/U02_Lagrangian_PPO.py)<br>[HalfCheetah](HalfCheetah/U02_Lagrangian_PPO.py) | Planned |  | V30 02_06 |
| V01 | REPS | - → relative entropy policy search | [InvertedPendulum](InvertedPendulum/V01_REPS.py)<br>[MountainCarContinuous](MountainCarContinuous/V01_REPS.py) | Planned |  | V30 02_05 |
| V02 | PoWER | - → policy learning by weighting exploration with returns | [InvertedPendulum](InvertedPendulum/V02_PoWER.py)<br>[MountainCarContinuous](MountainCarContinuous/V02_PoWER.py) | Planned |  | V30 02_05 |
| V03 | PI2 (Policy Improvement with Path Integrals) | - → path-integral policy improvement | [InvertedPendulum](InvertedPendulum/V03_PI2.py)<br>[MountainCarContinuous](MountainCarContinuous/V03_PI2.py) | Planned |  | V30 02_05 |
| V04 | GP Bayesian Optimization | - → Gaussian-process Bayesian optimization of policy parameters | [InvertedPendulum](InvertedPendulum/V04_GP_BO.py)<br>[MountainCarContinuous](MountainCarContinuous/V04_GP_BO.py) | Planned |  | V30 02_05 |

16 of 22 models have code.

## Results (report seeds 10-14)

| Run | Seeds | Solved | Mean solved episode | Final 100-episode mean | Other metrics (mean) |
|---|---|---|---|---|---|
| A2C_CartPole | 5 | 4/5 | 450 | 426.690 | - |
| A2C_FrozenLake | 5 | 5/5 | 472 | 0.988 | - |
| A2C_MountainCar | 5 | 0/5 | - | -200.000 | - |
| A2C_MountainCarContinuous | 5 | 0/5 | - | -4.978 | - |
| A3C_CartPole | 5 | 2/5 | 760 | 326.220 | - |
| A3C_MountainCar | 5 | 0/5 | - | -200.000 | - |
| A3C_MountainCarContinuous | 5 | 0/5 | - | -0.099 | - |
| Actor_Critic_CartPole | 5 | 0/5 | - | 97.420 | - |
| Actor_Critic_FrozenLake | 5 | 5/5 | 268 | 0.968 | - |
| Actor_Critic_MountainCar | 5 | 0/5 | - | -200.000 | - |
| Actor_Critic_MountainCarContinuous | 5 | 0/5 | - | -5.378 | - |
| CPO_CartPole | 5 | 5/5 | 623 | 500.000 | - |
| CPO_HalfCheetah | 5 | 0/5 | - | 2350.526 | - |
| GAE_CartPole | 5 | 5/5 | 720 | 486.600 | - |
| GAE_FrozenLake | 5 | 5/5 | 1666 | 0.990 | - |
| GAE_HalfCheetah | 5 | 0/5 | - | 684.091 | - |
| GAE_InvertedPendulum | 5 | 5/5 | 2027 | 905.602 | - |
| GAE_MountainCarContinuous | 5 | 5/5 | 501 | 92.068 | - |
| GP_BO_InvertedPendulum | 5 | 5/5 | 494 | 994.352 | - |
| GP_BO_MountainCarContinuous | 5 | 5/5 | 492 | 93.219 | - |
| ICM_PPO_MountainCar | 5 | 5/5 | 1328 | -102.690 | - |
| ICM_PPO_MountainCarContinuous | 5 | 3/5 | 137 | 56.380 | - |
| Lagrangian_PPO_CartPole | 5 | 5/5 | 349 | 500.000 | - |
| Lagrangian_PPO_HalfCheetah | 5 | 0/5 | - | 2682.545 | - |
| PI2_InvertedPendulum | 5 | 0/5 | - | 776.659 | - |
| PI2_MountainCarContinuous | 5 | 0/5 | - | 95.300 | - |
| PPO_CartPole | 5 | 5/5 | 382 | 500.000 | - |
| PPO_FrozenLake | 5 | 5/5 | 603 | 0.912 | - |
| PPO_HalfCheetah | 5 | 0/5 | - | 1672.101 | - |
| PPO_InvertedPendulum | 5 | 5/5 | 922 | 1000.000 | - |
| PPO_MountainCar | 5 | 5/5 | 2120 | -107.458 | - |
| PPO_MountainCarContinuous | 5 | 3/5 | 140 | 55.734 | - |
| PPO_RND_MountainCar | 5 | 5/5 | 1829 | -110.702 | - |
| PPO_RND_MountainCarContinuous | 5 | 3/5 | 148 | 50.616 | - |
| PoWER_InvertedPendulum | 5 | 0/5 | - | 729.231 | - |
| PoWER_MountainCarContinuous | 5 | 0/5 | - | 90.786 | - |
| REINFORCE_CartPole | 5 | 5/5 | 560 | 488.324 | - |
| REINFORCE_FrozenLake | 5 | 5/5 | 415 | 0.992 | - |
| REINFORCE_MountainCar | 5 | 0/5 | - | -200.000 | - |
| REINFORCE_MountainCarContinuous | 5 | 4/5 | 982 | 90.404 | - |
| REPS_InvertedPendulum | 5 | 0/5 | - | 687.280 | - |
| REPS_MountainCarContinuous | 5 | 0/5 | - | 83.979 | - |
| TNPG_CartPole | 5 | 5/5 | 413 | 500.000 | - |
| TNPG_FrozenLake | 5 | 5/5 | 1377 | 1.000 | - |
| TNPG_HalfCheetah | 5 | 0/5 | - | 990.118 | - |
| TNPG_InvertedPendulum | 5 | 5/5 | 1310 | 1000.000 | - |
| TNPG_MountainCarContinuous | 5 | 2/5 | 161 | 37.557 | - |
| TRPO_CartPole | 5 | 5/5 | 413 | 500.000 | - |
| TRPO_FrozenLake | 5 | 5/5 | 1377 | 1.000 | - |
| TRPO_HalfCheetah | 5 | 0/5 | - | 994.442 | - |
| TRPO_InvertedPendulum | 5 | 5/5 | 1756 | 1000.000 | - |
| TRPO_MountainCarContinuous | 5 | 3/5 | 146 | 56.405 | - |

Source: results/summary.csv; curves: results/curves/

## Learning check (1 seed, about 25% of the full budget)

A quick check that each model learns at all; not a benchmark result. Full tuning (seeds 0-2) and report runs (seeds 10-14) are planned for 2027.

| Run | Seed | First 10% mean | Final mean | Verdict | Basis |
|---|---|---|---|---|---|
| A3C_CartPole | 1 | 12.969 | 222.41 | learns | gain +209.44 |
| A3C_MountainCar | 1 | -200.0 | -200.0 | needs tuning (2027) | gain +0.00 |
| A3C_MountainCarContinuous | 1 | 28.976 | 5.87 | needs tuning (2027) | gain -23.11 |
| CPO_CartPole | 1 | 24.575 | 309.53 | learns | gain +284.95, cost 0.0 -> 0.075 (limit 10) |
| CPO_HalfCheetah | 1 | -145.569 | 874.519 | learns | gain +1020.09, cost 0.0 -> 6.2 (limit 25) |
| GP_BO_InvertedPendulum | 1 | 45.152 | 391.67 | learns | gain +346.52 |
| GP_BO_MountainCarContinuous | 1 | -3.201 | 51.377 | learns | gain +54.58 |
| Lagrangian_PPO_CartPole | 1 | 25.577 | 436.64 | learns | gain +411.06, cost 0.0 -> 0.0 (limit 10) |
| Lagrangian_PPO_HalfCheetah | 1 | -116.854 | 1045.586 | learns | gain +1162.44, cost 0.0 -> 9.16 (limit 25) |
| PI2_InvertedPendulum | 1 | 800.5 | 800.5 | needs tuning (2027) | gain +0.00 |
| PI2_MountainCarContinuous | 1 | 95.497 | 95.497 | needs tuning (2027) | gain +0.00 |
| PoWER_InvertedPendulum | 1 | 333.8 | 683.438 | learns | gain +349.64 |
| PoWER_MountainCarContinuous | 1 | 94.386 | 95.966 | needs tuning (2027) | gain +1.58 |
| REPS_InvertedPendulum | 1 | 730.0 | 730.0 | needs tuning (2027) | gain +0.00 |
| REPS_MountainCarContinuous | 1 | 95.337 | 95.337 | needs tuning (2027) | gain +0.00 |

8 of 15 runs learn. Source: results/learning_check.csv

## How to run (Windows 10, Anaconda Prompt)

```
conda activate rl
cd WG-RL-04_Policy_Gradient_and_PPO
python <Environment>\<ID>_<Algorithm>.py --seed 10
```

Each run writes `runs/<Algorithm>_<Environment>/seed<k>/` (`summary.json`, a CSV log, `curve.png`). A finished run is skipped when started again.

## Code conventions

- One file per algorithm and environment; no imports from other project modules.
- `# [PC] ...` comments inside `train()` are the matching pseudocode lines, in pseudocode order.
- Only `terminated` ends the bootstrap target; time-limit truncation (`truncated`) bootstraps. The seed is given at the first reset only.
- Judgment: 100-episode moving average of training returns >= the Gymnasium `reward_threshold` (FrozenLake uses `is_slippery=False`).
- The files are generated from shared blocks by `tools/build_single.py` in WG-RL-13; edit the generator, not the files.
- Safe RL (track U): the cost is 1 per step when the HalfCheetah forward velocity exceeds 3.2096 m/s (the Safety-Gymnasium HalfCheetahVelocity limit; cost limit 25 per 1,000-step episode) or, on CartPole, when |cart position| > 0.5 (limit 10 per episode). summary.json adds final_cost (mean episode cost of the last 10% of episodes) and cost_limit; the learning check also requires final_cost ≤ 1.2 × the limit. CPO (U01) solves the linearized constrained trust-region step (recovery step when infeasible) with a backtracking line search; Lagrangian PPO (U02) uses the advantage (Â_r − λÂ_c)/(1 + λ) with λ updated by Adam once per rollout. Both use observation normalization and run on the CPU.
- Policy search with few trials (track V: REPS, PoWER, PI², GP-BO) searches the parameters θ of a small policy (InvertedPendulum a = clip(θᵀs, ±3), MountainCarContinuous a = tanh(θᵀ[x, 10v, 1])) with numpy on the CPU. REPS, PoWER and PI² sample θ from a Gaussian search distribution and record one evaluation episode of the mean θ per iteration; GP-BO records every evaluated θ. PoWER explores in parameter space (the original perturbs actions per step) and PI² is the episodic black-box form with covariance adaptation (PI²-CMA).

## Pseudocode

One indentation level = 4 spaces; ◀ marks a line changed relative to the parent algorithm.

### F01 REINFORCE

Parent: Policy Gradient · Change: Monte-Carlo returns with a value baseline

```text
Input  : actor π(a | s; θ) (Categorical or Gaussian), critic V(s; φ)
Parameters : α_θ, α_φ (baseline), γ, β_H
total_step ← 0
trial_step ← T
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1
    for t = 1, T do   (or while not done)
        Sample a_t ~ π(· | s_t; θ)
        Execute a_t in the environment
        Observe r_t, s_{t+1}, d_t and store (s_t, a_t, r_t)
        s_t ← s_{t+1}
    end for
    G_t ← Σ_{k≥t} γ^(k−t) r_k,   A_t ← G_t − V(s_t; φ)   (Monte-Carlo return)
    Update the actor on − (1/T) Σ_t [A_t log π(a_t | s_t; θ) + β_H H_t]
    Update the baseline on (1/T) Σ_t Huber(V(s_t; φ) − G_t)
end for
```

### F02 Actor-Critic

Parent: F01 · Change: one-step TD advantage

```text
Input  : actor π(a | s; θ) (Categorical or Gaussian), critic V(s; φ)
Parameters : actor learning rate α_θ, critic learning rate α_φ, γ, entropy weight β_H   ◀
total_step ← 0
trial_step ← T
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1
    for t = 1, T do   (or while not done)
        Sample a_t ~ π(· | s_t; θ)
        Execute a_t in the environment
        Observe r_t, s_{t+1} and the terminal signal d_t   ◀
        y_t ← r_t + γ (1 − d_t) V(s_{t+1}; φ),   A_t ← y_t − V(s_t; φ)   ◀
        Update the critic by a gradient step on Huber(V(s_t; φ) − y_t)   ◀
        Update the actor by a gradient step on − A_t log π(a_t | s_t; θ) − β_H H(π(· | s_t; θ))   ◀
        s_t ← s_{t+1}
    end for
end for
```

### F03 A2C

Parent: F02 · Change: n-step advantage over rollouts

```text
Input  : actor π(a | s; θ) (Categorical or Gaussian), critic V(s; φ)
Parameters : α_θ, α_φ, γ, β_H, rollout length L   ◀
total_step ← 0
trial_step ← T
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1
    for t = 1, T do   (or while not done)
        Sample a_t ~ π(· | s_t; θ)
        Execute a_t in the environment
        Observe r_t, s_{t+1}, d_t and store them in the rollout   ◀
        if L steps are collected then   ◀
            R_t ← r_t + γ (1 − d_t) [R_{t+1}, or V(s_{t+1}; φ) at the rollout end / truncation],   A_t ← R_t − V(s_t; φ)
            Update the critic on (1/L) Σ_t Huber(V(s_t; φ) − R_t)   ◀
            Update the actor on − (1/L) Σ_t [A_t log π(a_t | s_t; θ) + β_H H_t];  clear the rollout   ◀
        s_t ← s_{t+1}
    end for
end for
```

### F04 A3C

Parent: F03 · Change: asynchronous workers

```text
Input  : global actor-critic π(a | s; θ), V(s; θ); K workers, each with its own environment and local copy θ'   ◀
    (one process: the K actors are stepped in turn, each with its own environment and its own, possibly stale, copy of θ)
Parameters : t_max steps per worker update, γ, entropy weight β, learning rate (shared RMSProp)
for iteration = 1, … until the step budget is used do
    for each worker k (asynchronously in the original; in turn here) do: θ' ← θ   ◀
        Run π(·; θ') for up to t_max steps (or until the episode ends)
        R ← 0 if terminated else V(s_last; θ');  for i = t − 1 … t_start: R ← r_i + γ R
        Accumulate gradients on θ': ∇ log π(a_i | s_i) (R − V(s_i)) + β ∇H, and ∇ (R − V(s_i))²   ◀
        Apply the worker's gradients to the global θ (θ' may be stale by now)   ◀
end for
```

### F05 GAE

Parent: F03 · Change: generalized advantage estimation

```text
Input  : actor π(a | s; θ) (Categorical or Gaussian), critic V(s; φ)
Parameters : α_θ, α_φ, γ, GAE λ, β_H, rollout length L   ◀
total_step ← 0
trial_step ← T
for episode = 1, M do
    done ← False
    Reset the environment and observe s_1
    for t = 1, T do   (or while not done)
        Sample a_t ~ π(· | s_t; θ)
        Execute a_t in the environment
        Observe r_t, s_{t+1}, d_t and store them in the rollout
        if L steps are collected then   ◀
            δ_t ← r_t + γ (1 − d_t) V(s_{t+1}) − V(s_t),   Â_t ← Σ_l (γλ)^l δ_{t+l} (cut at episode ends),   R̂_t ← Â_t + V(s_t)
            Update the critic on (1/L) Σ_t Huber(V(s_t; φ) − R̂_t)   ◀
            Update the actor on − (1/L) Σ_t [Â_t log π(a_t | s_t; θ) + β_H H_t];  clear the rollout   ◀
        s_t ← s_{t+1}
    end for
end for
```

### F06 TNPG

Parent: F05 · Change: natural policy gradient

```text
Input  : actor π(a | s; θ), critic V(s; φ)
Parameters : α_φ, γ, GAE λ, KL step size δ, conjugate-gradient iterations, damping, rollout length L   ◀
Initialize the rollout storage (s, a, r, s', d)
total_step ← 0
while total_step < num_steps do
    for t = 1, L do   (collect a rollout; reset the environment whenever an episode ends)
        Sample a_t ~ π(· | s_t; θ)
        Execute a_t, observe r_t, s_{t+1}, d_t and store them
        if the episode ended then reset the environment
    end for
    GAE: Â_t, R̂_t (as in PPO);  π_old ← π_θ   ◀
    g ← ∇_θ L(θ),  L(θ) = mean_t [π_θ(a_t | s_t) / π_old(a_t | s_t) Â_t]   ◀
    Solve F x = g by conjugate gradient (F = Hessian of mean KL(π_old ‖ π_θ)),  θ ← θ + √(2δ / xᵀF x) · x   ◀
    Update the critic for several epochs on (R̂_t − V(s_t; φ))²   ◀
    clear the rollout storage   ◀
end while
```

### F07 TRPO

Parent: F06 · Change: KL trust region + line search

```text
Input  : actor π(a | s; θ), critic V(s; φ)
Parameters : α_φ, γ, GAE λ, KL limit δ, CG iterations, damping, backtracking ratio, line-search steps, L   ◀
Initialize the rollout storage (s, a, r, s', d)
total_step ← 0
while total_step < num_steps do
    for t = 1, L do   (collect a rollout; reset the environment whenever an episode ends)
        Sample a_t ~ π(· | s_t; θ)
        Execute a_t, observe r_t, s_{t+1}, d_t and store them
        if the episode ended then reset the environment
    end for
    GAE: Â_t, R̂_t (as in PPO);  π_old ← π_θ   ◀
    g ← ∇_θ L(θ),  L(θ) = mean_t [π_θ(a_t | s_t) / π_old(a_t | s_t) Â_t]   ◀
    Solve F x = g by conjugate gradient,  full step Δ = √(2δ / xᵀF x) · x   ◀
        Backtracking line search: θ ← θ + b^k Δ for the smallest k with mean KL ≤ δ and L(θ) improved
    Update the critic for several epochs on (R̂_t − V(s_t; φ))²   ◀
    clear the rollout storage   ◀
end while
```

### F08 PPO

Parent: F07 (F03) · Change: clipped surrogate + GAE

```text
Input  : actor π(a | s; θ), critic V(s; φ)
Parameters : α_θ, α_φ, γ, GAE λ, clip ε, epochs K, minibatch size |B|, rollout length L, β_H   ◀
Initialize the rollout storage (s, a, r, s', d)   ◀
total_step ← 0
while total_step < num_steps do   ◀
    for t = 1, L do   (collect a rollout; reset the environment whenever an episode ends)   ◀
        Sample a_t ~ π(· | s_t; θ)
        Execute a_t, observe r_t, s_{t+1}, d_t and store them
        if the episode ended then reset the environment
    end for
    δ_t ← r_t + γ (1 − d_t) V(s_{t+1}) − V(s_t),   Â_t ← Σ_l (γλ)^l δ_{t+l},   R̂_t ← Â_t + V(s_t);   π_old ← π_θ   ◀
    for epoch = 1, K do, for each random minibatch B of the rollout   ◀
        Update the actor on − mean[min(r_t Â_t, clip(r_t, 1 − ε, 1 + ε) Â_t)] − β_H mean[H],  r_t = π_θ(a_t | s_t) / π_old(a_t | s_t)   ◀
        Update the critic on mean (R̂_t − V(s_t; φ))²
    end for;  clear the rollout storage
end while
```

### G01 ICM-PPO

Parent: F08 · Change: curiosity bonus from forward/inverse model error

```text
Input  : actor π(a | s; θ), critic V(s; φ)
Parameters : PPO parameters + feature encoder φ, forward model f, inverse model g, scale η, weight β   ◀
Initialize the rollout storage (s, a, r, s', d)
total_step ← 0
while total_step < num_steps do
    for t = 1, L do   (collect a rollout; reset the environment whenever an episode ends)
        Sample a_t ~ π(· | s_t; θ)
        Execute a_t, observe r_t, s_{t+1}, d_t and store them
        if the episode ended then reset the environment
    end for
    r_t ← r_t + η · ½ ‖f(φ(s_t), a_t) − φ(s_{t+1})‖²   (forward-model error in the ICM feature space)   ◀
    δ_t ← r_t + γ (1 − d_t) V(s_{t+1}) − V(s_t),   Â_t ← Σ_l (γλ)^l δ_{t+l},   R̂_t ← Â_t + V(s_t);   π_old ← π_θ
    for epoch = 1, K do, for each random minibatch B of the rollout
        Update the actor on − mean[min(r_t Â_t, clip(r_t, 1 − ε, 1 + ε) Â_t)] − β_H mean[H],  r_t = π_θ(a_t | s_t) / π_old(a_t | s_t)
        Update the critic on mean (R̂_t − V(s_t; φ))²
        Update the ICM on (1 − β) L_inverse(g(φ(s), φ(s')), a) + β L_forward   ◀
    end for;  clear the rollout storage
end while
```

### G02 PPO-RND

Parent: F08 · Change: random network distillation bonus

```text
Input  : actor π(a | s; θ), critic V(s; φ)
Parameters : PPO parameters + fixed random target network f, predictor f̂, scale c, running observation normalization   ◀
Initialize the rollout storage (s, a, r, s', d)
total_step ← 0
while total_step < num_steps do
    for t = 1, L do   (collect a rollout; reset the environment whenever an episode ends)
        Sample a_t ~ π(· | s_t; θ)
        Execute a_t, observe r_t, s_{t+1}, d_t and store them
        if the episode ended then reset the environment
    end for
    r_t ← r_t + c · ‖f̂(s_{t+1}) − f(s_{t+1})‖² / σ_int   (prediction error, normalized by its running std)   ◀
    δ_t ← r_t + γ (1 − d_t) V(s_{t+1}) − V(s_t),   Â_t ← Σ_l (γλ)^l δ_{t+l},   R̂_t ← Â_t + V(s_t);   π_old ← π_θ
    for epoch = 1, K do, for each random minibatch B of the rollout
        Update the actor on − mean[min(r_t Â_t, clip(r_t, 1 − ε, 1 + ε) Â_t)] − β_H mean[H],  r_t = π_θ(a_t | s_t) / π_old(a_t | s_t)
        Update the critic on mean (R̂_t − V(s_t; φ))²
        Update the predictor f̂ on ‖f̂(s') − f(s')‖²   ◀
    end for;  clear the rollout storage
end while
```

### U01 CPO

Parent: F07 · Change: constrained policy optimization (trust region with a linearized cost limit)

```text
Input  : policy π_θ(a | s), reward value V_r(s), cost value V_c(s); cost c_t per step, cost limit d per episode   ◀
Parameters : rollout length L, trust region δ, CG iterations, damping, line-search steps, γ, GAE λ   ◀
for each iteration do
    Collect L steps with π_θ: (s, a, r, c, s'); J_c ← mean episode cost   ◀
    GAE advantages Â_r, Â_c and value targets   ◀
    g ← ∇ E[ρ Â_r],  b ← ∇ (1 − γ) E[ρ Â_c],  c ← (J_c − d) / T,  H = Fisher (Hessian of the KL)   ◀
    x ← argmax gᵀx  s.t.  c + bᵀx ≤ 0,  ½ xᵀHx ≤ δ  (dual solution with H⁻¹g, H⁻¹b by CG);   ◀
        if infeasible: recovery step x ← −√(2δ / bᵀH⁻¹b) H⁻¹b
    Backtrack θ + βᵏ x until KL ≤ δ, surrogate cost within the limit and the reward surrogate does not drop   ◀
    Fit V_r and V_c to their targets
end for
```

### U02 Lagrangian PPO

Parent: F08 · Change: PPO with a Lagrange multiplier on the expected cost

```text
Input  : policy π_θ(a | s), reward value V_r(s), cost value V_c(s); cost c_t per step, cost limit d per episode   ◀
Parameters : rollout length L, epochs, minibatch, clip ε, γ, GAE λ, multiplier λ ≥ 0 and its step α_λ   ◀
for each iteration do
    Collect L steps with π_θ: (s, a, r, c, s'); J_c ← mean episode cost   ◀
    GAE advantages Â_r, Â_c and value targets   ◀
    λ ← max(0, λ + α_λ (J_c − d))   ◀
    PPO clipped update on the advantage (Â_r − λ Â_c) / (1 + λ)   ◀
    Fit V_r and V_c to their targets
end for
```

### V01 REPS

Parent: - · Change: relative entropy policy search

```text
Input  : parametric policy π_θ (IP: a = clip(θᵀs), MCC: a = tanh(θᵀφ(s))), search distribution N(μ, Σ) over θ   ◀
Parameters : samples N per iteration, KL bound ε, initial σ
for each iteration do
    Sample θ_i ~ N(μ, Σ), i = 1 … N; run one episode each → returns R_i
    η ← argmin_η ηε + η log (1/N) Σ exp(R_i / η);  w_i ∝ exp(R_i / η)   ◀
    μ ← Σ w_i θ_i,  Σ ← Σ w_i (θ_i − μ)(θ_i − μ)ᵀ   (weighted maximum likelihood)   ◀
    Run one evaluation episode with θ = μ (recorded)
end for
```

### V02 PoWER

Parent: - · Change: policy learning by weighting exploration with returns

```text
Input  : parametric policy π_θ (IP: a = clip(θᵀs), MCC: a = tanh(θᵀφ(s))), search distribution N(μ, Σ) over θ   ◀
Parameters : samples N per iteration, kept rollouts k, σ decay, return transform β
for each iteration do
    Sample θ_i ~ N(μ, Σ), i = 1 … N; run one episode each → returns R_i
    Keep the k best (θ, R) seen so far (importance sampling over past rollouts)   ◀
    μ ← μ + Σ_j (θ_j − μ) Q_j / Σ_j Q_j,  Q_j = exp(β (R_j − max R) / std R)   ◀
    σ ← max(σ · decay, σ_min)   ◀
    Run one evaluation episode with θ = μ (recorded)
end for
```

### V03 PI2 (Policy Improvement with Path Integrals)

Parent: - · Change: path-integral policy improvement

```text
Input  : parametric policy π_θ (IP: a = clip(θᵀs), MCC: a = tanh(θᵀφ(s))), search distribution N(μ, Σ) over θ   ◀
Parameters : samples N per iteration, temperature h, covariance learning rate
for each iteration do
    Sample θ_i ~ N(μ, Σ), i = 1 … N; run one episode each → returns R_i
    S_i = −R_i;  P_i ∝ exp(−h (S_i − min S) / (max S − min S))   ◀
    μ ← Σ P_i θ_i;  Σ ← (1 − c) Σ + c Σ P_i (θ_i − μ_old)(θ_i − μ_old)ᵀ   (PI²-CMA)   ◀
    Run one evaluation episode with θ = μ (recorded)
end for
```

### V04 GP Bayesian Optimization

Parent: - · Change: Gaussian-process Bayesian optimization of policy parameters

```text
Input  : parametric policy π_θ, Gaussian process R(θ) ~ GP(m, k_SE) over episode returns   ◀
Parameters : initial random evaluations, candidates per step, box |θ| ≤ B
for each evaluation do
    θ ← argmax EI(θ) over random candidates and perturbations of the best θ (random θ at first; after 400 evaluations the best θ)   ◀
    Run one episode with θ (recorded), add (θ, R) to the data and refit the GP (at most 200 points: 100 best + 100 most recent)   ◀
end for
```

## Sources

- Table of contents: WikiDocs 7888 (Deep Learning Bible, reinforcement learning)
- Model list: RL_Model_List.xlsx

## License

MIT (see LICENSE).
