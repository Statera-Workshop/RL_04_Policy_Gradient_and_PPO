# -*- coding: utf-8 -*-
"""V01. REPS  ·  InvertedPendulum   (단일 파일: 다른 모듈을 import하지 않음)

계보     : -  →  REPS
바뀐 것   : KL 제약 아래 반환 지수 가중 → 가중 최대 우도 (episodic, 파라미터 공간)
게임     : InvertedPendulum-v5 
실행     : python InvertedPendulum/V01_REPS.py --seed 10          (예산 --steps = 환경 step 수 (표본 episode + 반복마다 평가 episode 1개, 평가 episode만 기록), 결과: runs/REPS_InvertedPendulum/seed<k>/)
읽는 법  : train() 안의 `# [PC] ...` 주석은 아래 의사코드의 같은 줄이다. 의사코드 순서대로 내려간다.
           train() 앞: 공통 도구 → replay memory → 신경망 정의.
규칙     : 학습 목표에는 terminated만 종료로 쓰고 시간 절단(truncated)은 bootstrap한다.
           시드는 첫 reset에만 준다. 판정 = 학습 episode 100개 이동 평균 >= reward_threshold.
생성     : tools/build_single.py   (이 파일을 직접 고치지 말고 생성기를 고친 뒤 다시 만든다)

Pseudocode — REPS   (◀ = 기준 알고리즘 대비 바뀐 줄, 들여쓰기 1단계 = 공백 4칸)
Input  : parametric policy π_θ (IP: a = clip(θᵀs), MCC: a = tanh(θᵀφ(s))), search distribution N(μ, Σ) over θ   ◀
Parameters : samples N per iteration, KL bound ε, initial σ
for each iteration do
    Sample θ_i ~ N(μ, Σ), i = 1 … N; run one episode each → returns R_i
    η ← argmin_η ηε + η log (1/N) Σ exp(R_i / η);  w_i ∝ exp(R_i / η)   ◀
    μ ← Σ w_i θ_i,  Σ ← Σ w_i (θ_i − μ)(θ_i − μ)ᵀ   (weighted maximum likelihood)   ◀
    Run one evaluation episode with θ = μ (recorded)
end for
"""

import argparse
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


NAME = "REPS_InvertedPendulum"
ENV_ID = "InvertedPendulum-v5"
ENV_KWARGS = {}
# 하이퍼파라미터 (total_steps = 환경 step 예산, warm-up 포함)
CFG = dict(
    log_every=5, max_episode=1000, n_samples=20, epsilon=1.0,
    min_var=0.0001, total_steps=200000, sigma0=1.0,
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
    """CartPole·InvertedPendulum: 쓰러지면 terminated → 시간 끝까지 버티면(terminated 아님) 성공."""
    return not bool(terminated)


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


def features(s):
    return np.asarray(s, np.float64)


def act(theta, s):
    return np.clip([theta @ features(s)], -3.0, 3.0).astype(np.float32)


def rollout(env, theta, budget):
    """정책 θ로 한 episode. 반환 (return, step 수). budget step을 넘으면 거기서 자름."""
    s, _ = env.reset(seed=int(np.random.randint(1 << 30)))
    ret, n = 0.0, 0
    while True:
        s, r, terminated, truncated, _ = env.step(act(theta, s))
        ret, n = ret + float(r), n + 1
        if terminated or truncated or n >= budget:
            return ret, n, terminated, r


def reps_weights(R, eps):
    """episodic REPS: 쌍대 g(η) = ηε + η log mean exp((R − max R)/η) + max R 를 η > 0에서 최소화 → w ∝ exp(R/η)."""
    Rm = R - R.max()

    def g(log_eta):
        eta = np.exp(log_eta)
        return eta * eps + eta * np.log(np.mean(np.exp(Rm / eta)) + 1e-300)

    lo, hi = -10.0, 10.0                                  # 1차원 볼록 → 황금 분할 탐색 (log η)
    for _ in range(80):
        a, b = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if g(a) < g(b):
            hi = b
        else:
            lo = a
    eta = np.exp(0.5 * (lo + hi))
    w = np.exp(Rm / eta)
    return w / w.sum(), eta


def train(seed, total_steps, out_dir, device, name):
    cfg = dict(CFG)
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    if total_steps <= 2600:                                       # 스모크 축소
        cfg.update(n_samples=min(cfg.get("n_samples", 4), 4), max_episode=300, n_cand=200)
    env = make_env()
    env.action_space.seed(seed)
    rec = Recorder(out_dir, name, seed)
    d = len(features(env.reset(seed=seed)[0]))
    # [PC] Input  : parametric policy π_θ (IP: a = clip(θᵀs), MCC: a = tanh(θᵀφ(s))), search distribution N(μ, Σ) over θ
    mu = np.zeros(d)
    sigma = np.full(d, cfg["sigma0"])
    cov = np.diag(sigma ** 2)
    # [PC] Parameters : samples N per iteration, KL bound ε, initial σ
    step, it, t0 = 0, 0, time.time()
    # [PC] for each iteration do
    while step < total_steps:
        it += 1
        budget = cfg["max_episode"]
        # [PC] Sample θ_i ~ N(μ, Σ), i = 1 … N; run one episode each → returns R_i
        TH, R = [], []
        for _ in range(cfg["n_samples"]):
            if step >= total_steps:
                break
            th = rng.multivariate_normal(mu, cov)
            Ri, n, term, r = rollout(env, th, min(budget, total_steps - step))
            step += n
            TH.append(th), R.append(Ri)
        if len(R) < 2:
            break
        TH, R = np.asarray(TH), np.asarray(R)
        # [PC] η ← argmin_η ηε + η log (1/N) Σ exp(R_i / η);  w_i ∝ exp(R_i / η)
        w, eta = reps_weights(R, cfg["epsilon"])
        # [PC] μ ← Σ w_i θ_i,  Σ ← Σ w_i (θ_i − μ)(θ_i − μ)ᵀ   (weighted maximum likelihood)
        mu = w @ TH
        diff = TH - mu
        cov = (w[:, None] * diff).T @ diff + cfg["min_var"] * np.eye(d)
        info = f"eta={eta:.3g}"
        # [PC] Run one evaluation episode with θ = μ (recorded)
        if step < total_steps:
            Re, n, term, r = rollout(env, mu, min(budget, total_steps - step))
            step += n
            rec.episode(step, Re, n, is_success(term, r))
        else:
            Re = float("nan")
        info += f" eval={Re:.1f} samples_mean={R.mean():.1f}"
        if it % cfg["log_every"] == 0 or step >= total_steps:
            print(f"[{name}] iter {it} step={step} {info} ({time.time() - t0:.0f}s)", flush=True)
    env.close()
    rec.close()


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

