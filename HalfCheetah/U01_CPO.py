# -*- coding: utf-8 -*-
"""U01. CPO  ·  HalfCheetah   (단일 파일: 다른 모듈을 import하지 않음)

계보     : TRPO  →  CPO
바뀐 것   : 신뢰 영역 + 비용 제약 선형화 (실행 불가면 비용 회복 step)
게임     : HalfCheetah-v5 
실행     : python HalfCheetah/U01_CPO.py --seed 10          (예산 --steps = 환경 step 수, 결과: runs/CPO_HalfCheetah/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
비용     : c_t = 1 if 전진 속도 > 3.2096 m/s (Safety-Gymnasium HalfCheetahVelocity 한계), 한도 d = 25 / episode
           summary.json: final_cost (마지막 10% episode 평균 비용), cost_limit. 판정 = 반환 향상 + final_cost <= 1.2 d
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — CPO   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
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
"""

import argparse
import copy
import csv
import itertools
import json
import os
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


NAME = "CPO_HalfCheetah"
ENV_ID = "HalfCheetah-v5"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    hidden=64, gamma=0.99, gae_lambda=0.95, lr_value=0.001,
    epochs=10, minibatch=64, max_kl=0.01, damping=0.1,
    cg_iters=10, ls_steps=10, ls_ratio=0.8, total_steps=1000000,
    rollout=4000, cost_limit=25.0, episode_len=1000,
)

# ======================================================================
# 공통 도구 (의사코드 밖): 환경, 시드, 장치, 성공 판정, 관측 인코더, 기록·판정
# ======================================================================
def make_env():
    return gym.make(ENV_ID, **ENV_KWARGS)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(prefer):
    """cuda를 요청했는데 없으면 조용히 CPU로 바꾸지 않고 멈춘다."""
    if prefer == "auto":
        prefer = "cuda" if torch.cuda.is_available() else "cpu"
    if prefer.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("device=cuda was requested but CUDA is not available")
    return torch.device(prefer)


def is_success(terminated, reward):
    """Pendulum·HalfCheetah: 종료 상태가 없어 성공 개념 없음 (판정은 반환 기준값으로만)."""
    return False


def to_t(x, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


class Recorder:
    """train.csv / eval.csv / summary.json / curve.png. 판정은 학습 episode 이동 평균."""

    def __init__(self, out_dir, name, seed, window=100):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.name, self.seed, self.window = out_dir, name, seed, window
        self.threshold = gym.spec(ENV_ID).reward_threshold
        self.returns, self.evals = [], []
        self.solved_episode = self.solved_step = self.first_success_step = None
        self.t0 = time.time()
        self.f_train = open(os.path.join(out_dir, "train.csv"), "w", newline="", encoding="utf-8")
        self.w_train = csv.writer(self.f_train)
        self.w_train.writerow(["step", "episode", "return", "length", "success", "ma"])
        print(f"[run] {name} env={ENV_ID} {ENV_KWARGS} seed={seed} threshold={self.threshold} out={out_dir}", flush=True)

    def episode(self, step, ret, length, success):
        self.returns.append(ret)
        ep = len(self.returns) - 1
        if success and self.first_success_step is None:
            self.first_success_step = step
        ma = float(np.mean(self.returns[-self.window:])) if len(self.returns) >= self.window else None
        if ma is not None and self.threshold is not None and self.solved_episode is None and ma >= self.threshold:
            self.solved_episode, self.solved_step = ep, step
        self.w_train.writerow([step, ep, round(ret, 4), length, int(success), "" if ma is None else round(ma, 4)])
        if ep % 100 == 0:
            self.f_train.flush()
            print(f"[ep {ep}] step={step} return={ret:.2f} ma={ma} solved={self.solved_episode}", flush=True)

    def evaluate(self, act_greedy, step, n_episodes):
        env = make_env()
        rets, succ = [], 0
        for k in range(n_episodes):
            s, _ = env.reset(seed=self.seed + 10_000 + k)
            ret = 0.0
            while True:
                s, r, terminated, truncated, _ = env.step(act_greedy(s))
                ret += float(r)
                if terminated or truncated:
                    succ += int(is_success(terminated, r))
                    break
            rets.append(ret)
        self.evals.append((step, float(np.mean(rets)), succ / n_episodes))
        env.close()

    def close(self):
        self.f_train.close()
        with open(os.path.join(self.out_dir, "eval.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["step", "eval_return_mean", "eval_success_rate"])
            w.writerows(self.evals)
        r = np.asarray(self.returns, dtype=float)
        last = r[-self.window:] if len(r) else np.zeros(1)
        summary = dict(name=self.name, env=ENV_ID, env_kwargs=ENV_KWARGS, seed=self.seed, threshold=self.threshold,
                       episodes=len(r), solved=self.solved_episode is not None, solved_episode=self.solved_episode,
                       solved_step=self.solved_step, first_success_step=self.first_success_step,
                       final_mean=float(last.mean()), final_std=float(last.std()),
                       eval_last=self.evals[-1] if self.evals else None, wall_sec=round(time.time() - self.t0, 1))
        with open(os.path.join(self.out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            ax[0].plot(r, alpha=0.3, label="return")
            if len(r) >= self.window:
                ax[0].plot(np.arange(self.window - 1, len(r)), np.convolve(r, np.ones(self.window) / self.window, "valid"), label="ma100")
            if self.threshold is not None:
                ax[0].axhline(self.threshold, color="k", ls="--", lw=0.8)
            ax[0].set_title(f"{self.name} seed{self.seed}")
            ax[0].legend()
            if self.evals:
                e = np.asarray(self.evals)
                ax[1].plot(e[:, 0], e[:, 1], label="greedy eval return")
                ax[1].legend()
            fig.tight_layout()
            fig.savefig(os.path.join(self.out_dir, "curve.png"), dpi=100)
            plt.close(fig)
        except Exception as ex:
            print(f"[plot] skipped: {ex}")
        print(f"[done] solved={summary['solved']} solved_episode={self.solved_episode} "
              f"final_mean={summary['final_mean']:.3f} wall={summary['wall_sec']}s", flush=True)
        print("RL_RUN_END status=ok", flush=True)


VEL_LIMIT = 3.2096                                      # Safety-Gymnasium HalfCheetahVelocity 한계 (m/s)


def step_cost(env, s2, info):
    """속도 한계 위반 = 1 (HalfCheetah info['x_velocity'])."""
    return float(info.get("x_velocity", 0.0) > VEL_LIMIT)


class CostLog:
    """episode 비용 합 기록 → 마지막 10% episode 평균을 summary.json에 붙인다."""

    def __init__(self):
        self.costs = []

    def add(self, c):
        self.costs.append(float(c))

    def recent(self, k=10):
        return float(np.mean(self.costs[-k:])) if self.costs else 0.0

    def write(self, out_dir, limit, extra=None):
        k = max(1, len(self.costs) // 10)
        path = os.path.join(out_dir, "summary.json")
        with open(path, encoding="utf-8") as f:
            summary = json.load(f)
        summary.update(final_cost=round(float(np.mean(self.costs[-k:])), 3) if self.costs else None,
                       first_cost=round(float(np.mean(self.costs[:k])), 3) if self.costs else None, cost_limit=limit, **(extra or {}))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)


class RunningNorm:
    """관측 정규화 (누적 평균·분산)."""

    def __init__(self, n):
        self.mean, self.var, self.count = np.zeros(n), np.ones(n), 1e-4

    def update(self, x):
        b_mean, b_var, b_n = x.mean(0), x.var(0), len(x)
        d, tot = b_mean - self.mean, self.count + b_n
        self.mean = self.mean + d * b_n / tot
        self.var = (self.var * self.count + b_var * b_n + d ** 2 * self.count * b_n / tot) / tot
        self.count = tot

    def __call__(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float32)


class Policy(nn.Module):
    """대각 Gaussian 정책 π(a | s) (log std는 상태와 무관한 파라미터)."""

    def __init__(self, n, m, h):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, m))
        self.log_std = nn.Parameter(torch.full((m,), -0.5))

    def dist(self, s):
        return torch.distributions.Normal(self.net(s), self.log_std.exp())

    def log_prob(self, d, a):
        return d.log_prob(a).sum(-1)


def value_net(n, h):
    return nn.Sequential(nn.Linear(n, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))


def gae(rew, val, last_val, done, trunc, gamma, lam):
    """GAE. done = terminated (bootstrap 안 함), trunc = 시간 절단 (그 step의 V(s')로 bootstrap: last_val 배열에 들어 있음)."""
    adv, g = np.zeros_like(rew), 0.0
    for t in reversed(range(len(rew))):
        nxt = last_val[t]
        delta = rew[t] + gamma * nxt * (1 - done[t]) - val[t]
        g = delta + gamma * lam * (1 - done[t]) * (1 - trunc[t]) * g
        adv[t] = g
    return adv, adv + val


def flat_grad(y, params, **kw):
    return torch.cat([g.reshape(-1) for g in torch.autograd.grad(y, params, **kw)])


def set_flat(params, x):
    i = 0
    for p in params:
        k = p.numel()
        p.data.copy_(x[i:i + k].view_as(p))
        i += k


def conjugate_gradient(Av, b, iters=10):
    x, r = torch.zeros_like(b), b.clone()
    p, rr = r.clone(), r @ r
    for _ in range(iters):
        Ap = Av(p)
        alpha = rr / (p @ Ap + 1e-8)
        x, r = x + alpha * p, r - alpha * Ap
        rr_new = r @ r
        if rr_new < 1e-10:
            break
        p, rr = r + rr_new / rr * p, rr_new
    return x


def cpo_direction(g, b, c, Hinv, delta):
    """CPO 해 (Achiam 2017, 부록 10.2): 선형화한 목적 gᵀx, 제약 c + bᵀx <= 0, xᵀHx <= 2δ. 반환 (x, 경우 번호)."""
    eps = 1e-8
    v = Hinv(g)
    q = float(g @ v)
    if float(b @ b) < 1e-12:
        lam = np.sqrt(q / (2 * delta))
        return v / (lam + eps), 4
    w = Hinv(b)
    r, s = float(g @ w), float(b @ w)
    A, B = q - r ** 2 / s, 2 * delta - c ** 2 / s
    if c < 0 and B < 0:                                   # 제약이 신뢰 영역 안에서 늘 만족 → TRPO 한 step
        lam = np.sqrt(q / (2 * delta))
        return v / (lam + eps), 3
    if c >= 0 and B < 0:                                  # 실행 불가 → 비용만 줄이는 회복 step
        return -np.sqrt(2 * delta / (s + eps)) * w, 0
    lam_mid = r / (c if abs(c) > eps else eps)
    proj = lambda x, lo, hi: max(lo, min(hi, x))
    la, lb = ((0.0, lam_mid), (lam_mid, np.inf)) if c < 0 else ((lam_mid, np.inf), (0.0, lam_mid))
    lam_a = proj(np.sqrt(max(A, 0) / (B + eps)), *la)
    lam_b = proj(np.sqrt(q / (2 * delta)), *lb)
    f_a = -0.5 * (A / (lam_a + eps) + B * lam_a) - r * c / (s + eps)
    f_b = -0.5 * (q / (lam_b + eps) + 2 * delta * lam_b)
    lam = lam_a if f_a >= f_b else lam_b
    nu = max(0.0, lam * c - r) / (s + eps)
    return (v - nu * w) / (lam + eps), (2 if c < 0 else 1)


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    device = torch.device("cpu")                           # 작은 MLP + 긴 rollout: CPU가 빠름
    if total_steps <= 2600:                                 # 스모크 축소
        cfg.update(rollout=512, epochs=2)
    env = make_env()
    env.action_space.seed(seed)
    rec, costlog = Recorder(out_dir, name, seed), CostLog()
    n = env.observation_space.shape[0]
    m = env.action_space.shape[0]
    lo, hi = env.action_space.low, env.action_space.high
    gamma, lam_gae, d_lim, L = cfg["gamma"], cfg["gae_lambda"], cfg["cost_limit"], cfg["rollout"]
    # [PC] Input  : policy π_θ(a | s), reward value V_r(s), cost value V_c(s); cost c_t per step, cost limit d per episode
    pi, vr, vc = Policy(n, m, cfg["hidden"]), value_net(n, cfg["hidden"]), value_net(n, cfg["hidden"])
    vopt = optim.Adam(list(vr.parameters()) + list(vc.parameters()), lr=cfg["lr_value"])
    # [PC] Parameters : rollout length L, trust region δ, CG iterations, damping, line-search steps, γ, GAE λ
    params = list(pi.parameters())
    norm = RunningNorm(n)
    s, _ = env.reset(seed=seed)
    ret, cost, length, t0, step, info_line = 0.0, 0.0, 0, time.time(), 0, ""
    ep_costs_iter = []
    # [PC] for each iteration do
    while step < total_steps:
        # [PC] Collect L steps with π_θ: (s, a, r, c, s'); J_c ← mean episode cost
        S, A, R, C, D, T, LP, NXT_R, NXT_C = [], [], [], [], [], [], [], [], []
        raw = []
        for _ in range(L):
            x = norm(s)
            raw.append(s)
            with torch.no_grad():
                dist = pi.dist(torch.as_tensor(x)[None])
                a = dist.sample()
                lp = pi.log_prob(dist, a).item()
            a = a[0].numpy()
            s2, r, terminated, truncated, info = env.step(np.clip(a, lo, hi).astype(np.float32))
            c = step_cost(env, s2, info)
            step += 1
            S.append(x), A.append(a), R.append(r), C.append(c), D.append(float(terminated)), LP.append(lp)
            T.append(float(truncated and not terminated))
            ret, cost, length = ret + float(r), cost + c, length + 1
            if truncated and not terminated:
                with torch.no_grad():
                    x2 = torch.as_tensor(norm(s2))[None]
                    NXT_R.append(vr(x2).item()), NXT_C.append(vc(x2).item())
            else:
                NXT_R.append(np.nan), NXT_C.append(np.nan)
            s = s2
            if terminated or truncated:
                rec.episode(step, ret, length, is_success(terminated, r))
                costlog.add(cost)
                ep_costs_iter.append(cost)
                print(f"[{name}] episode {len(rec.returns)} return={ret:.1f} cost={cost:.0f} length={length} step={step}{info_line} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                s, _ = env.reset()
                ret, cost, length = 0.0, 0.0, 0
            if step >= total_steps:
                break
        norm.update(np.asarray(raw))
        S = torch.as_tensor(np.asarray(S))
        A = torch.as_tensor(np.asarray(A), dtype=torch.float32)
        LP = torch.as_tensor(np.asarray(LP), dtype=torch.float32)
        with torch.no_grad():
            vr_s, vc_s = vr(S).squeeze(-1).numpy(), vc(S).squeeze(-1).numpy()
            xl = torch.as_tensor(norm(s))[None]
            last_r, last_c = vr(xl).item(), vc(xl).item()
        D_, T_ = np.asarray(D), np.asarray(T)
        nr = np.append(vr_s[1:], last_r)
        nc = np.append(vc_s[1:], last_c)
        nr = np.where(np.isnan(NXT_R), nr, NXT_R)
        nc = np.where(np.isnan(NXT_C), nc, NXT_C)
        # [PC] GAE advantages Â_r, Â_c and value targets
        adv_r, tgt_r = gae(np.asarray(R, np.float32), vr_s, nr, D_, T_, gamma, lam_gae)
        adv_c, tgt_c = gae(np.asarray(C, np.float32), vc_s, nc, D_, T_, gamma, lam_gae)
        adv_r = torch.as_tensor((adv_r - adv_r.mean()) / (adv_r.std() + 1e-8), dtype=torch.float32)
        adv_c_raw = torch.as_tensor(adv_c - adv_c.mean(), dtype=torch.float32)
        tgt_r, tgt_c = torch.as_tensor(tgt_r, dtype=torch.float32), torch.as_tensor(tgt_c, dtype=torch.float32)
        Jc = float(np.mean(ep_costs_iter)) if ep_costs_iter else costlog.recent()
        ep_costs_iter = []
        # [PC] g ← ∇ E[ρ Â_r],  b ← ∇ (1 − γ) E[ρ Â_c],  c ← (J_c − d) / T,  H = Fisher (Hessian of the KL)
        with torch.no_grad():
            old = pi.dist(S)
        dist = pi.dist(S)
        ratio = (pi.log_prob(dist, A) - LP).exp()
        surr_r = (ratio * adv_r).mean()
        surr_c = (1 - gamma) * (ratio * adv_c_raw).mean()
        g = flat_grad(surr_r, params, retain_graph=True)
        b = flat_grad(surr_c, params)
        ep_len = cfg["episode_len"]
        c = (Jc - d_lim) / ep_len

        def kl_now():
            return torch.distributions.kl_divergence(old, pi.dist(S)).sum(-1).mean() if not isinstance(old, torch.distributions.Categorical) \
                else torch.distributions.kl_divergence(old, pi.dist(S)).mean()

        def Hv(v):
            kl = kl_now()
            gk = flat_grad(kl, params, create_graph=True)
            return flat_grad(gk @ v, params) + cfg["damping"] * v

        # [PC] x ← argmax gᵀx  s.t.  c + bᵀx ≤ 0,  ½ xᵀHx ≤ δ  (dual solution with H⁻¹g, H⁻¹b by CG);
        Hinv = lambda v: conjugate_gradient(Hv, v, cfg["cg_iters"])
        x, case = cpo_direction(g, b, c, Hinv, cfg["max_kl"])
        # [PC] Backtrack θ + βᵏ x until KL ≤ δ, surrogate cost within the limit and the reward surrogate does not drop
        theta = torch.cat([p.data.reshape(-1) for p in params])
        with torch.no_grad():
            r0 = surr_r.item()
            accepted = False
            for k in range(cfg["ls_steps"]):
                set_flat(params, theta + (cfg["ls_ratio"] ** k) * x)
                dist = pi.dist(S)
                ratio = (pi.log_prob(dist, A) - LP).exp()
                dr, dc = (ratio * adv_r).mean().item() - r0, (1 - gamma) * (ratio * adv_c_raw).mean().item()
                kl = kl_now().item()
                if kl <= 1.5 * cfg["max_kl"] and (dr >= 0 or case == 0) and c + dc <= max(0.0, c) + 1e-4:
                    accepted = True
                    break
            if not accepted:
                set_flat(params, theta)
        info_line = f" cpo_case={case} accepted={int(accepted)}"
        # [PC] Fit V_r and V_c to their targets
        idx = np.arange(len(S))
        for _ in range(cfg["epochs"]):
            np.random.shuffle(idx)
            for k in range(0, len(idx), cfg["minibatch"]):
                j = idx[k:k + cfg["minibatch"]]
                vloss = F.mse_loss(vr(S[j]).squeeze(-1), tgt_r[j]) + F.mse_loss(vc(S[j]).squeeze(-1), tgt_c[j])
                vopt.zero_grad()
                vloss.backward()
                vopt.step()
    env.close()
    print(f"[{name}] final_cost={costlog.recent(max(1, len(costlog.costs) // 10)):.2f} cost_limit={d_lim}", flush=True)
    rec.close()                                                   # summary.json을 쓰고 RL_RUN_END를 찍는다
    costlog.write(out_dir, d_lim)


# ======================================================================
# 실행
# ======================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="environment step budget (default: CFG['total_steps'])")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    out = os.path.join(args.out, NAME, f"seed{args.seed}")
    if os.path.exists(os.path.join(out, "summary.json")):
        print(f"[skip] already finished: {out}")
        print("RL_RUN_END status=skipped")
    else:
        train(args.seed, args.steps or CFG["total_steps"], out, args.device, NAME)

