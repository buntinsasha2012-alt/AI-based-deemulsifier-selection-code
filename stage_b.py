#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Этап Б (синтетический эксперимент) к статье «Методы ИИ и МО в разработке
нефтепромысловых деэмульгаторов». Версия 3 — исправления по второй внешней проверке.

Часть 3:
  1. Подтверждающие опыты плана: жадный выбор по приросту гиперобъёма к уже
     проведённым 28 опытам (их наблюдённые значения), без повторов точек плана;
     модель Шеффе выбирается по PRESS из 5 вложенных вариантов.
  2. Реализация БО фиксируется до первой повторности (--bo-objectives); при сбое прогон
     останавливается, режим не переключается. Имя функции приобретения сохраняется.
  3. torch.manual_seed для каждой повторности; все точки -> part3_points_*.csv.
  4. Бюджеты выровнены и в --quick; HV на границах пакетов; первый допустимый пакет.
  5. Проверка интервала калибровки, S = hi после бисекции; HV_ref_union с проверкой.
Часть 1:
  6. Статус сходимости (fit_failed); граница по каждому параметру; истинные η∞ строго
     внутри области оценки; n_total, n_ci, ci_share.
  7. Симметричная форма формулы (9) + самопроверка формул.
Часть 2:
  8. Протокол leave_curve_out (целые кривые, знакомые нефти); отношения ошибок
     разложены на «запоминание кривой» и «перенос на новую нефть».
Общее:
  9. Имена файлов содержат часть и режим; размерности признаков не зашиты;
     подавляются только известные безвредные предупреждения.

Запуск:  python stage_b.py --part all --seed 0
         python stage_b.py --part all --quick
"""
import argparse, json, math, os, platform, warnings, logging
from collections import Counter
warnings.filterwarnings("ignore", message=r".*torch\.jit\.script.*")
warnings.filterwarnings("ignore", message=r".*fused qLogEHVI.*")
logging.getLogger("torch.utils.cpp_extension").setLevel(logging.ERROR)
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit, logit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "results_stage_b"
DELTA_MIN = 0.5                      # мин, нижняя граница ширины перехода δ
NAMES = ["k", "tau_ind", "delta", "eta_inf"]


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def lib_versions():
    v = dict(python=platform.python_version())
    for mod in ["numpy", "scipy", "pandas", "sklearn", "matplotlib", "torch", "gpytorch", "botorch"]:
        try:
            v[mod] = __import__(mod).__version__
        except Exception:
            v[mod] = None
    return v

# =====================================================================
# Кинетические модели
# =====================================================================
def G_np(t, tau, delta):
    return delta * (np.logaddexp(0.0, (t - tau) / delta) - np.logaddexp(0.0, -tau / delta))

def eta5(t, k, tau, delta, eta_inf):
    """Формула (5): аналитическое решение уравнения (4) при n = 1."""
    return eta_inf * (1.0 - np.exp(-k * G_np(t, tau, delta)))

def eta9(t, kf, kc, eta_inf):
    """Формула (9) в симметричной форме, устойчивой при kf ≈ kc.
    При kf = kc = r: η∞[1 − (1 + r t) e^{−r t}]."""
    t = np.asarray(t, float); kf = np.asarray(kf, float); kc = np.asarray(kc, float)
    a = np.minimum(kf, kc)
    u = np.abs(kc - kf) * t
    us = np.where(u == 0, 1.0, u)
    h = np.where(u == 0, 1.0, -np.expm1(-u) / us)          # h(u) = (1 − e^{−u})/u, h(0) = 1
    at = a * t
    return eta_inf * (-np.expm1(-at) - np.exp(-at) * at * h)

def noise_sd(eta, s0=0.01, s1=0.02):
    """Гетероскедастичный шум: максимален в фазе активного расслоения."""
    return s0 + s1 * 4.0 * eta * (1.0 - eta)

def selftest():
    t = np.linspace(0.0, 200.0, 101)
    r, kf, kc = 0.05, 0.10, 0.03
    assert np.allclose(eta9(t, r, r, 0.9), 0.9 * (1 - (1 + r * t) * np.exp(-r * t)))
    direct = 0.9 * (1 - (kc * np.exp(-kf * t) - kf * np.exp(-kc * t)) / (kc - kf))
    assert np.allclose(eta9(t, kf, kc, 0.9), direct)
    for a, b in [(kf, kc), (r, r * (1 + 1e-9))]:
        assert np.allclose(eta9(t, a, b, 0.9), eta9(t, b, a, 0.9))
    assert np.allclose(eta9(t, r, r * (1 + 1e-9), 0.9), eta9(t, r, r, 0.9))
    assert abs(float(eta9(0.0, kf, kc, 0.9))) < 1e-15
    assert abs(float(eta5(0.0, 0.05, 20.0, 4.0, 0.9))) < 1e-15
    print("Самопроверка формул (5) и (9): пройдена")

# =====================================================================
# ЧАСТЬ 1. Идентифицируемость
# =====================================================================
# Границы в преобразованных переменных p = (ln k, ln τ, ln(δ − δ_min), logit η∞)
P_LO = np.array([np.log(1e-4), np.log(0.1), np.log(1e-3), -6.0])
P_HI = np.array([np.log(10.0), np.log(1000.0), np.log(100.0), 8.0])
EI_TRUE = (0.8, 0.995)            # истинные η∞ строго внутри области оценки (expit(8) ≈ 0.99966)

def _unpack(p):
    return np.exp(p[0]), np.exp(p[1]), DELTA_MIN + np.exp(p[2]), expit(p[3])

def fit_curve(t, y, rng, n_starts=5, n_irls=2, cond_max=1e8):
    """Взвешенный МНК с мультистартом и IRLS; ковариация через SVD якобиана.
    Победитель выбирается среди сошедшихся стартов; если не сошёлся ни один — fit_failed."""
    best_any, best_ok = None, None
    for _ in range(n_starts):
        p = np.array([np.log(rng.uniform(0.005, 0.5)), np.log(rng.uniform(2, 90)),
                      np.log(rng.uniform(0.5, 15)), logit(rng.uniform(0.6, 0.99))])
        p = np.clip(p, P_LO + 1e-6, P_HI - 1e-6)
        sd = noise_sd(np.clip(y, 0, 1))                        # начальные веса — по наблюдениям
        for _ in range(n_irls + 1):
            r = least_squares(lambda pp, sd=sd: (eta5(t, *_unpack(pp)) - y) / sd, p,
                              bounds=(P_LO, P_HI), method="trf", x_scale="jac", max_nfev=3000)
            p, sd_used = r.x, sd
            sd = noise_sd(eta5(t, *_unpack(p)))                # IRLS: веса по модели
        m = eta5(t, *_unpack(p))
        nll = 0.5 * np.sum(((y - m) / sd) ** 2) + np.sum(np.log(sd))
        cand = (nll, p, r.jac * (sd_used / sd)[:, None])
        if best_any is None or nll < best_any[0]:
            best_any = cand
        if r.success and (best_ok is None or nll < best_ok[0]):
            best_ok = cand
    fit_failed = best_ok is None
    _, p, J = best_any if fit_failed else best_ok
    bound = np.isclose(p, P_LO, atol=1e-3) | np.isclose(p, P_HI, atol=1e-3)
    s, Vt = np.linalg.svd(J, full_matrices=False)[1:]
    degenerate = bool(s[-1] <= s[0] / cond_max)
    if fit_failed or degenerate or bound.any():               # консервативное правило
        cov = np.full((4, 4), np.inf)
    else:
        cov = (Vt.T / s ** 2) @ Vt
    return p, cov, dict(fit_failed=fit_failed, degenerate=degenerate, bound=bound)

def part1(seed, n_rep=100):
    durations, steps = [30, 60, 120, 240], [1, 5, 15, 30]
    rt = np.random.default_rng(seed)                           # общие случайные числа
    thetas = np.c_[np.exp(rt.uniform(np.log(0.01), np.log(0.2), n_rep)),
                   rt.uniform(5, 60, n_rep), rt.uniform(1, 10, n_rep), rt.uniform(*EI_TRUE, n_rep)]
    t_full = np.arange(0, max(durations) + 1, 1.0)
    z_full = np.random.default_rng(seed + 1).normal(size=(n_rep, t_full.size))
    rows = []
    for T_obs in durations:
        for dt in steps:
            t = np.arange(0, T_obs + 1e-9, dt)
            if t.size < 6:
                continue
            idx = np.round(t).astype(int)
            for i, (k, tau, delta, ei) in enumerate(thetas):
                eta = eta5(t, k, tau, delta, ei)
                y = eta + z_full[i, idx] * noise_sd(eta)          # без обрезки по [0, 1]
                p, cov, info = fit_curve(t, y, np.random.default_rng([seed + 2, i]))
                est = _unpack(p)
                q_true = np.array([np.log(k), np.log(tau), np.log(delta - DELTA_MIN), logit(ei)])
                ci_ok = bool(np.isfinite(cov).all())
                if ci_ok:
                    se = np.sqrt(np.clip(np.diag(cov), 0, None))
                    rel_se = np.array([se[0], se[1], se[2] * np.exp(p[2]) / est[2], (1 - est[3]) * se[3]])
                    cover = (np.abs(p - q_true) <= 1.96 * se).astype(float)
                    corr = cov[0, 3] / np.sqrt(cov[0, 0] * cov[3, 3])
                else:
                    rel_se, cover, corr = np.full(4, np.inf), np.full(4, np.nan), np.nan
                row = dict(T_obs=T_obs, dt=dt, n_points=t.size, rep=i,
                           plateau=float(T_obs > tau + 3.0 / k),
                           fit_failed=float(info["fit_failed"]), degenerate=float(info["degenerate"]),
                           at_bound_any=float(info["bound"].any()), ci_available=float(ci_ok),
                           corr_k_eta=corr)
                for j, (nm, e, tr) in enumerate(zip(NAMES, est, (k, tau, delta, ei))):
                    row[f"relerr_{nm}"] = abs(e - tr) / tr
                    row[f"ident_{nm}"] = float(1.96 * rel_se[j] < 0.25)
                    row[f"cover_{nm}"] = cover[j]
                    row[f"bound_{nm}"] = float(info["bound"][j])
                rows.append(row)
        print(f"  T_obs = {T_obs} мин: готово")
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/part1_raw.csv", index=False)
    agg = df.groupby(["T_obs", "dt"]).agg(
        n_points=("n_points", "first"), n_total=("rep", "count"),
        n_ci=("ci_available", "sum"), ci_share=("ci_available", "mean"),
        plateau_share=("plateau", "mean"), fit_failed_share=("fit_failed", "mean"),
        degenerate_share=("degenerate", "mean"), boundary_share=("at_bound_any", "mean"),
        **{f"bound_{n}": (f"bound_{n}", "mean") for n in NAMES},
        **{f"ident_{n}": (f"ident_{n}", "mean") for n in NAMES},
        **{f"cover_{n}": (f"cover_{n}", "mean") for n in NAMES},      # только среди n_ci
        **{f"MdARE_{n}": (f"relerr_{n}", "median") for n in NAMES},
        corr_k_eta=("corr_k_eta", "median")).reset_index()
    agg.to_csv(f"{OUT}/table_part1_identifiability.csv", index=False)
    df.groupby("plateau")[[f"relerr_{n}" for n in NAMES] + ["corr_k_eta"]].median() \
      .to_csv(f"{OUT}/table_part1_plateau.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, nm, title in zip(axes, ["tau_ind", "eta_inf"], ["τ_ind", "η∞"]):
        for T_obs in durations:
            s = agg[agg.T_obs == T_obs]
            ax.plot(s.dt, s[f"ident_{nm}"], "o-", label=f"T_obs = {T_obs} мин")
        ax.set_xlabel("Шаг регистрации Δt, мин"); ax.set_ylabel("Доля идентифицируемых")
        ax.set_title(title); ax.set_ylim(0, 1.05); ax.legend()
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_part1_identifiability.png", dpi=200); plt.close(fig)

    # Симметрия модели (9)
    rng = np.random.default_rng(seed + 3)
    t = np.arange(0, 181, 2.0)
    y = eta9(t, 0.10, 0.03, 0.95) + rng.normal(size=t.size) * 0.01
    sym = []
    for s_kf, s_kc in [(0.2, 0.01), (0.01, 0.2)]:
        r = least_squares(lambda p: eta9(t, np.exp(p[0]), np.exp(p[1]), expit(p[2])) - y,
                          [np.log(s_kf), np.log(s_kc), logit(0.9)])
        sym.append(dict(start_kf=s_kf, start_kc=s_kc, kf_hat=np.exp(r.x[0]),
                        kc_hat=np.exp(r.x[1]), eta_inf_hat=expit(r.x[2]), SSE=2 * r.cost,
                        converged=bool(r.success)))
    pd.DataFrame(sym).to_csv(f"{OUT}/table_part1_symmetry_eq9.csv", index=False)
    print(agg.round(3).to_string()); print(pd.DataFrame(sym).round(5).to_string())

# =====================================================================
# Синтетический «мир»
# =====================================================================
class World:
    """(нефть f, реагент d, ln C, T) -> параметры кинетики (k, τ_ind, δ, η∞)."""
    def __init__(self, rng, df=4, dd=4):
        self.df, self.dd = df, dd
        self.Wf = rng.normal(size=(df, 4)) * 0.4
        self.Wd = rng.normal(size=(dd, 4)) * 0.4
        self.A = rng.normal(size=(df, dd)) * 0.4      # сродство «нефть × реагент»

    def params(self, f, d, C, T):
        f, d = np.asarray(f, float), np.asarray(d, float)
        lin = f @ self.Wf + d @ self.Wd
        aff = np.tanh(np.sum((f @ self.A) * d, axis=-1))
        dose = np.log(C) - (np.log(40.0) + 0.3 * np.tanh(lin[..., 0]))   # оптимум ~40 млн⁻¹
        arr = -4000.0 * (1.0 / (T + 273.15) - 1.0 / 313.15)              # Аррениус
        k = np.exp(np.log(0.05) + 0.5 * lin[..., 0] + 0.8 * aff + arr - 0.6 * dose ** 2)
        tau = np.exp(np.log(20.0) + 0.5 * lin[..., 1] - 0.5 * aff - 0.03 * (T - 40)
                     - 0.5 * np.minimum(dose, 0.0))
        delta = DELTA_MIN + np.exp(np.log(4.0) + 0.3 * lin[..., 2])
        eta_inf = expit(2.0 + lin[..., 3] + aff + 0.02 * (T - 40)
                        - 2.0 * np.maximum(dose, 0.0) ** 2)
        return k, tau, delta, eta_inf

def make_dataset(world, rng, kinetic="eq5", n_oils=12, n_reag=30, reag_per_oil=8,
                 doses=(15.0, 40.0, 90.0), temps=(25.0, 50.0)):
    t = np.arange(0, 121, 2.0)
    Fo, Dr = rng.normal(size=(n_oils, world.df)), rng.normal(size=(n_reag, world.dd))
    X, Y, E, go, gr = [], [], [], [], []
    for o in range(n_oils):
        for r in rng.choice(n_reag, reag_per_oil, replace=False):
            for C in doses:
                for T in temps:
                    k, tau, delta, ei = world.params(Fo[o], Dr[r], C, T)
                    eta = eta5(t, k, tau, delta, ei) if kinetic == "eq5" else eta9(t, 3.0 / tau, k, ei)
                    # Наблюдения обрезаются по [0, 1] как физически допустимые; одинаково для всех моделей
                    Y.append(np.clip(eta + rng.normal(size=t.size) * noise_sd(eta), 0, 1))
                    X.append(np.r_[Fo[o], Dr[r], np.log(C), T]); E.append(eta)
                    go.append(o); gr.append(r)
    return dict(X=np.array(X), Y=np.array(Y), E=np.array(E), t=t,
                oil=np.array(go), reag=np.array(gr))

# =====================================================================
# ЧАСТЬ 2. Модели и протоколы валидации
# =====================================================================
def part2(seed, epochs=1500, misspec=False, n_random=5):
    import torch, torch.nn as nn, torch.nn.functional as Fn
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold, KFold

    rng = np.random.default_rng(seed)
    world = World(np.random.default_rng(1000 + seed))
    iC = world.df + world.dd; iT = iC + 1                     # столбцы ln C и T

    def mlp(din, dout, h=64):
        return nn.Sequential(nn.Linear(din, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, dout))

    class Hybrid(nn.Module):
        """Нейросеть -> параметры с ограничениями (6) -> аналитическое решение (5)."""
        def __init__(self, din):
            super().__init__(); self.net = mlp(din, 4)
        def params(self, x):
            h = self.net(x)
            return (0.1 * Fn.softplus(h[:, 0]), 30.0 * Fn.softplus(h[:, 1]),
                    DELTA_MIN + 5.0 * Fn.softplus(h[:, 2]), torch.sigmoid(h[:, 3] + 2.0))
        def forward(self, x, t):
            k, tau, delta, ei = [p[:, None] for p in self.params(x)]
            G = delta * (Fn.softplus((t[None] - tau) / delta) - Fn.softplus(-tau / delta))
            return ei * (1.0 - torch.exp(-k * G))

    class Direct(nn.Module):
        """Прямая регрессия η(x, t) без физической структуры."""
        def __init__(self, din):
            super().__init__(); self.net = mlp(din + 1, 1)
        def forward(self, x, t):
            B, nt = x.shape[0], t.shape[0]
            inp = torch.cat([x[:, None, :].expand(B, nt, -1),
                             (t / 120.0)[None, :, None].expand(B, nt, 1)], -1)
            return torch.sigmoid(self.net(inp)).squeeze(-1)

    def fit_nn(cls, Xs, Y, t, mask, lam_mono=0.0):
        torch.manual_seed(seed)
        model = cls(Xs.shape[1])
        X_, Y_, t_, M = (torch.tensor(a, dtype=torch.float32) for a in (Xs, Y, t, mask))
        pool = torch.as_tensor(np.where(mask.sum(1) > 0)[0], dtype=torch.long)   # только обучающие кривые
        opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
        for _ in range(epochs):
            opt.zero_grad()
            loss = (((model(X_, t_) - Y_) ** 2) * M).sum() / M.sum()
            if lam_mono > 0:                                     # слагаемое (8)
                xr = X_[pool[torch.randint(0, len(pool), (256,))]].clone()
                xr[:, iT] = torch.empty(256).uniform_(-2, 2)
                xr.requires_grad_(True)
                k, tau, _, _ = model.params(xr)
                dk = torch.autograd.grad(k.sum(), xr, create_graph=True)[0][:, iT]
                dtau = torch.autograd.grad(tau.sum(), xr, create_graph=True)[0][:, iT]
                loss = loss + lam_mono * (Fn.relu(dtau) ** 2 / 900.0 + Fn.relu(-dk) ** 2 / 0.01).mean()
            loss.backward(); opt.step()
        with torch.no_grad():
            return model(X_, t_).numpy()

    def fit_gbr(Xs, Y, t, mask, cols):
        nC, nt = Y.shape
        XX = np.c_[np.repeat(Xs[:, cols], nt, 0), np.tile(t, nC)]
        m = mask.ravel().astype(bool)
        g = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=seed)
        g.fit(XX[m], Y.ravel()[m])
        return np.clip(g.predict(XX).reshape(nC, nt), 0, 1)

    ds = make_dataset(world, rng, kinetic="eq9" if misspec else "eq5")
    nC, nt = ds["Y"].shape
    protos = [("random_points", i, (rng.random((nC, nt)) < 0.8).astype(float)) for i in range(n_random)]
    # Целые кривые отложены, нефти и реагенты знакомы
    for i, (tr, _) in enumerate(KFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(nC))):
        m = np.zeros((nC, nt)); m[tr] = 1.0; protos.append(("leave_curve_out", i, m))
    # GroupKFold: 6 блоков по 2 нефти; 5 блоков по 6 реагентов
    for name, grp, k in [("leave_oil_out", ds["oil"], 6), ("leave_reagent_out", ds["reag"], 5)]:
        for i, (tr, _) in enumerate(GroupKFold(n_splits=k).split(np.zeros(nC), groups=grp)):
            m = np.zeros((nC, nt)); m[tr] = 1.0; protos.append((name, i, m))
    protos.append(("time_extrapolation", 0, np.tile((ds["t"] <= 40).astype(float), (nC, 1))))

    j60 = int(np.argmin(np.abs(ds["t"] - 60)))
    rows, acc, example = [], {}, None
    for proto, fold, m in protos:
        tr = m.sum(1) > 0
        mu, sd = ds["X"][tr].mean(0), ds["X"][tr].std(0) + 1e-9   # нормировка только по обучению
        Xs = (ds["X"] - mu) / sd
        preds = {
            "Б1: GBR, только режим": fit_gbr(Xs, ds["Y"], ds["t"], m, [iC, iT]),
            "Б2: GBR, все признаки": fit_gbr(Xs, ds["Y"], ds["t"], m, list(range(iT + 1))),
            "Прямая регрессия (MLP)": fit_nn(Direct, Xs, ds["Y"], ds["t"], m),
            "Гибридная (5)-(6)": fit_nn(Hybrid, Xs, ds["Y"], ds["t"], m),
            "Гибридная (5)-(6)+(8)": fit_nn(Hybrid, Xs, ds["Y"], ds["t"], m, lam_mono=0.1),
        }
        te = (1 - m).astype(bool)
        c = te[:, j60]
        for name, P in preds.items():
            err = P[te] - ds["E"][te]
            e60 = np.abs(P[c, j60] - ds["E"][c, j60])
            rows.append(dict(protocol=proto, fold=fold, model=name, n_test=err.size,
                             RMSE=np.sqrt(np.mean(err ** 2)),
                             MAE_t60=e60.mean() if e60.size else np.nan))
            a = acc.setdefault((proto, name), [0.0, 0, 0.0, 0])
            a[0] += float((err ** 2).sum()); a[1] += err.size
            a[2] += float(e60.sum()); a[3] += e60.size
        if proto == "leave_oil_out" and fold == 0:
            example = (te, preds)
        print(f"  {proto}, блок {fold}: готово")

    tag = "eq9" if misspec else "eq5"
    df = pd.DataFrame(rows); df.to_csv(f"{OUT}/part2_raw_{tag}.csv", index=False)
    df.groupby(["model", "protocol"])["RMSE"].agg(["mean", "std", "count"]) \
      .to_csv(f"{OUT}/table_part2_fold_spread_{tag}.csv")
    pooled = pd.DataFrame([dict(protocol=p, model=mn, RMSE=np.sqrt(a[0] / a[1]),
                                MAE_t60=(a[2] / a[3]) if a[3] else np.nan)
                           for (p, mn), a in acc.items()])
    tab = pooled.pivot(index="model", columns="protocol", values=["RMSE", "MAE_t60"])
    tab.to_csv(f"{OUT}/table_part2_validation_{tag}.csv"); print(tab.round(4).to_string())
    r = tab["RMSE"]
    ratios = pd.DataFrame({
        "curve_memorization (curve_out / random_points)": r["leave_curve_out"] / r["random_points"],
        "new_oil_vs_known_oil (oil_out / curve_out)": r["leave_oil_out"] / r["leave_curve_out"],
        "grouped_oil_to_random_points": r["leave_oil_out"] / r["random_points"]})
    ratios.to_csv(f"{OUT}/table_part2_ratios_{tag}.csv"); print(ratios.round(2).to_string())

    te, preds = example
    idx = np.where(te.all(1))[0][:4]
    fig, axes = plt.subplots(1, len(idx), figsize=(4 * len(idx), 3.5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, i in zip(axes, idx):
        ax.plot(ds["t"], ds["Y"][i], ".", color="grey", ms=3, label="наблюдение")
        ax.plot(ds["t"], ds["E"][i], "k-", lw=2, label="истина")
        for name in ["Прямая регрессия (MLP)", "Гибридная (5)-(6)+(8)", "Б2: GBR, все признаки"]:
            ax.plot(ds["t"], preds[name][i], label=name)
        ax.set_xlabel("t, мин")
        ax.set_title(f"C = {np.exp(ds['X'][i, iC]):.0f} млн⁻¹, T = {ds['X'][i, iT]:.0f} °C")
    axes[0].set_ylabel("η"); axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_part2_example_{tag}.png", dpi=200); plt.close(fig)

# =====================================================================
# ЧАСТЬ 3. Многокритериальная БО
# =====================================================================
def part3(seed, n_seeds=5, n_init=6, n_iter=8, q=3, cost_mode="treatment",
          bo_objectives="deterministic", num_restarts=10, raw_samples=256):
    import torch
    from botorch.models import SingleTaskGP, ModelListGP
    from botorch.models.model import ModelList
    from botorch.models.deterministic import GenericDeterministicModel
    from botorch.models.transforms.outcome import Standardize
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from botorch.optim import optimize_acqf
    from botorch.utils.multi_objective.pareto import is_non_dominated
    from botorch.utils.multi_objective.box_decompositions.dominated import DominatedPartitioning
    try:
        from botorch.acquisition.multi_objective.logei import \
            qLogNoisyExpectedHypervolumeImprovement as qNEHVI
    except ImportError:
        from botorch.acquisition.multi_objective.monte_carlo import \
            qNoisyExpectedHypervolumeImprovement as qNEHVI
    from scipy.stats import qmc
    tkw = dict(dtype=torch.double)
    acq_name = qNEHVI.__name__
    tag = f"{cost_mode}_{bo_objectives}"
    print(f"  функция приобретения: {acq_name}; критерии 2–3: {bo_objectives}; стоимость: {cost_mode}")

    wr = np.random.default_rng(2000 + seed)
    world = World(wr)
    f0, D3 = wr.normal(size=world.df), wr.normal(size=(3, world.dd))
    u = wr.normal(size=world.dd) * 0.7
    cost = np.array([1.0, 1.6, 2.2]); cmax = float(cost.max())
    T, t_norm, W0, phi_req = 40.0, 60.0, 0.30, 0.02
    eta_req = (W0 - phi_req) / (W0 * (1 - phi_req))                  # формула (11)
    L10, L15 = math.log(10.0), math.log(15.0)                        # C ∈ [10; 150] млн⁻¹
    cal = {"S": 0.0}                                                  # калибровочный сдвиг

    def decode(x):
        w = np.c_[x[:, 0], x[:, 1], 1 - x[:, 0] - x[:, 1]].clip(0, 1)
        return w, np.exp(L10 + x[:, 2] * L15)

    def eta_true(x):
        w, C = decode(x)
        dmix = w @ D3 + (4 * w[:, 0] * w[:, 1])[:, None] * u          # синергия основ 1 и 2
        k, tau, delta, ei = world.params(f0, dmix, C, T)
        k = k * np.exp(cal["S"])
        ei = expit(logit(np.clip(ei, 1e-9, 1 - 1e-9)) + cal["S"])
        return eta5(t_norm, k, tau, delta, ei)

    def obj23(x):
        w, C = decode(x); price = w @ cost
        c3 = price / cmax if cost_mode == "mixture" else C * price / (150.0 * cmax)
        return np.c_[-C / 150.0, -c3]

    def true_obj(x):
        return np.c_[eta_true(x), obj23(x)]

    cost_t = torch.tensor(cost, **tkw)
    def det_C(X):
        return -torch.exp(L10 + X[..., 2:3] * L15) / 150.0
    def det_cost(X):
        w = torch.cat([X[..., 0:1], X[..., 1:2], 1 - X[..., 0:1] - X[..., 1:2]], -1).clamp(0, 1)
        price = (w * cost_t).sum(-1, keepdim=True)
        if cost_mode == "mixture":
            return -price / cmax
        return -torch.exp(L10 + X[..., 2:3] * L15) * price / (150.0 * cmax)

    def simplex(uu):
        x = uu.copy(); fl = x[:, 0] + x[:, 1] > 1
        x[fl, 0], x[fl, 1] = 1 - x[fl, 0], 1 - x[fl, 1]; return x

    # Сетка и калибровка: η_req строго по (11); S даёт ~10 % допустимых рецептур
    g = np.linspace(0, 1, 31)
    G1, G2, G3 = np.meshgrid(g, g, g, indexing="ij")
    Xg = np.c_[G1.ravel(), G2.ravel(), G3.ravel()]; Xg = Xg[Xg[:, 0] + Xg[:, 1] <= 1 + 1e-12]

    def share_at(Sv):
        cal["S"] = Sv; return float((eta_true(Xg) >= eta_req).mean())
    lo, hi = -2.0, 8.0
    if not (share_at(lo) < 0.10 <= share_at(hi)):
        raise RuntimeError("Интервал калибровки S ∈ [-2; 8] не охватывает целевую долю 10 %")
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if share_at(mid) < 0.10: lo = mid
        else: hi = mid
    cal["S"] = hi                                                     # сторона, достигающая цели
    Yg = true_obj(Xg)
    feas_share = float((Yg[:, 0] >= eta_req).mean())
    print(f"  калибровка: S = {hi:.3f}, η_req = {eta_req:.3f}, доля допустимых рецептур = {feas_share:.3f}")

    ref = torch.tensor([eta_req, -1.05, -1.05], **tkw)

    def hv(Y):
        Y = torch.tensor(np.asarray(Y), **tkw); Y = Y[Y[:, 0] >= eta_req]
        if Y.shape[0] == 0: return 0.0
        Y = Y[is_non_dominated(Y)]
        return float(DominatedPartitioning(ref_point=ref, Y=Y).compute_hypervolume())

    N = n_init + n_iter * q
    k_prev = n_init + q * (n_iter - 1)                                # граница предпоследнего пакета

    def hv_curve(Y):
        return [hv(Y[:n]) for n in range(1, len(Y) + 1)]
    def first_feas(Y):
        ok = np.where(Y[:, 0] >= eta_req)[0]
        return (int(ok[0]) + 1, False) if ok.size else (N + 1, True)  # неудача -> N + 1
    def batch_of(order):
        return 0 if order <= n_init else int(math.ceil((order - n_init) / q))

    bounds = torch.tensor([[0.0] * 3, [1.0] * 3], **tkw)
    ineq = [(torch.tensor([0, 1]), torch.tensor([-1.0, -1.0], **tkw), -1.0)]   # x0 + x1 ≤ 1

    def make_model(Xt, Yt):
        gp = SingleTaskGP(Xt, Yt[:, :1], outcome_transform=Standardize(m=1))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
        if bo_objectives == "deterministic":                         # известные критерии — точно
            return ModelList(gp, GenericDeterministicModel(det_C, num_outputs=1),
                             GenericDeterministicModel(det_cost, num_outputs=1)), False
        gps = [gp]
        for i in (1, 2):
            mm = SingleTaskGP(Xt, Yt[:, i:i + 1], outcome_transform=Standardize(m=1))
            fit_gpytorch_mll(ExactMarginalLogLikelihood(mm.likelihood, mm)); gps.append(mm)
        return ModelListGP(*gps), True

    def propose(model, Xt, cache_root):
        acq = qNEHVI(model=model, ref_point=ref, X_baseline=Xt, prune_baseline=True,
                     constraints=[lambda Z: eta_req - Z[..., 0]], cache_root=cache_root)
        cand, _ = optimize_acqf(acq, bounds=bounds, q=q, num_restarts=num_restarts,
                                raw_samples=raw_samples, inequality_constraints=ineq, sequential=True)
        return cand.detach().numpy()

    # ----- Симплекс-решётчатый план {3,2} + центроид × 4 уровня дозировки -----
    mix = np.array([[1, 0], [0, 1], [0, 0], [.5, .5], [.5, 0], [0, .5], [1 / 3, 1 / 3]])
    Xd = np.array([[a, b, c] for a, b in mix for c in np.linspace(0, 1, 4)])
    in_design = (np.abs(Xg[:, None, :] - Xd[None, :, :]) < 1e-6).all(-1).any(1)
    assert int(in_design.sum()) == len(Xd), "точки плана должны лежать на сетке"

    SPECS = {                                         # вложенные модели Шеффе × полином по z
        "Q×(1,z)":      [("Q", (0, 1))],
        "L×(1,z,z²)":   [("L", (0, 1, 2))],
        "Q×(1,z)+L×z²": [("Q", (0, 1)), ("L", (2,))],
        "Q×(1,z,z²)":   [("Q", (0, 1, 2))],
        "SC×(1,z,z²)":  [("SC", (0, 1, 2))],
    }
    def mix_cols(x, kind):
        w1, w2 = x[:, 0], x[:, 1]; w3 = 1 - w1 - w2
        cols = [w1, w2, w3]
        if kind in ("Q", "SC"): cols += [w1 * w2, w1 * w3, w2 * w3]
        if kind == "SC": cols += [w1 * w2 * w3]
        return np.column_stack(cols)
    def scheffe_matrix(x, spec):
        z = x[:, 2]
        return np.hstack([mix_cols(x, kind) * (z ** p)[:, None] for kind, powers in spec for p in powers])
    def select_scheffe(x, y):
        """Выбор модели по PRESS (ошибка прогноза с исключением одного опыта)."""
        best = None
        for name, spec in SPECS.items():
            A = scheffe_matrix(x, spec)
            if np.linalg.matrix_rank(A) < A.shape[1]:
                continue
            Qm, _ = np.linalg.qr(A)
            h = (Qm ** 2).sum(1)
            beta = np.linalg.lstsq(A, y, rcond=None)[0]
            e = y - A @ beta
            press = np.inf if np.any(1 - h < 1e-8) else float(np.sum((e / (1 - h)) ** 2))
            if best is None or press < best[1]:
                best = (name, press, beta, spec)
        return best

    def pick_confirm(Yhat, B_obs, n_pick=2):
        """Жадный выбор по приросту гиперобъёма к уже проведённым опытам плана (наблюдённые
        значения). Точки плана и уже выбранные исключаются. Если прогнозно допустимых новых
        точек с положительным приростом нет — точка с максимальной прогнозной η."""
        avail = ~in_design
        B = B_obs.copy(); chosen = []
        for _ in range(n_pick):
            pick = None
            cand = np.where(avail & (Yhat[:, 0] >= eta_req))[0]
            if cand.size:
                nd = cand[is_non_dominated(torch.tensor(Yhat[cand], **tkw)).numpy()]
                base = hv(B)
                gains = np.array([hv(np.vstack([B, Yhat[i:i + 1]])) - base for i in nd])
                if gains.size and gains.max() > 1e-12:
                    pick = int(nd[int(np.argmax(gains))])
            if pick is None:
                rest = np.where(avail)[0]
                pick = int(rest[int(np.argmax(Yhat[rest, 0]))])
            chosen.append(pick); avail = avail.copy(); avail[pick] = False
            B = np.vstack([B, Yhat[pick:pick + 1]])
        return np.array(chosen)

    points = []
    def log_points(method, rep, Xm, Ytrue, Yobs=None, with_batch=False):
        w, C = decode(Xm)
        for i in range(len(Xm)):
            points.append(dict(method=method, rep=rep, order=i + 1,
                               batch=(batch_of(i + 1) if with_batch else np.nan),
                               x0=Xm[i, 0], x1=Xm[i, 1], x2=Xm[i, 2],
                               w1=w[i, 0], w2=w[i, 1], w3=w[i, 2], C=C[i],
                               eta_true=Ytrue[i, 0],
                               eta_obs=(Yobs[i, 0] if Yobs is not None and i < len(Yobs) else np.nan),
                               obj_C=Ytrue[i, 1], obj_cost=Ytrue[i, 2]))

    curves = {"BO": [], "Random": []}; firsts = {"BO": [], "Random": []}
    doe_Y, doe_models, allY = [], [], [Yg]
    for s in range(n_seeds):
        rep_seed = seed * 100 + s
        rng = np.random.default_rng(rep_seed)
        torch.manual_seed(rep_seed)
        def noisy(x):
            Y = true_obj(x); Y[:, 0] += rng.normal(size=len(x)) * 0.01; return Y
        # Случайный поиск
        Xr = simplex(rng.random((N, 3))); Yr = true_obj(Xr)
        curves["Random"].append(hv_curve(Yr)); firsts["Random"].append(first_feas(Yr))
        log_points("Random", s, Xr, Yr)
        # БО (реализация фиксирована до начала; без автоматического переключения)
        X = simplex(qmc.LatinHypercube(d=3, seed=int(rng.integers(2 ** 31 - 1))).random(n_init))
        Yo = noisy(X)
        for it in range(n_iter):
            Xt, Yt = torch.tensor(X, **tkw), torch.tensor(Yo, **tkw)
            model, cache_root = make_model(Xt, Yt)
            try:
                xn = propose(model, Xt, cache_root)
            except Exception as e:
                raise RuntimeError(
                    f"Сбой БО (повторность {s + 1}, итерация {it + 1}, режим {bo_objectives}). "
                    f"Режим автоматически не переключается; при необходимости запустите отдельный "
                    f"прогон с --bo-objectives gp и укажите его в статье как отдельный метод.") from e
            X = np.r_[X, xn]; Yo = np.r_[Yo, noisy(xn)]
        Yb = true_obj(X)
        curves["BO"].append(hv_curve(Yb)); firsts["BO"].append(first_feas(Yb))
        log_points("BO", s, X, Yb, Yo, with_batch=True)
        # План + модель Шеффе (по наблюдениям) + 2 подтверждающих опыта
        Yd_obs = noisy(Xd)
        name, press, beta, spec = select_scheffe(Xd, Yd_obs[:, 0])
        Yhat = np.c_[scheffe_matrix(Xg, spec) @ beta, obj23(Xg)]
        Xdc = np.r_[Xd, Xg[pick_confirm(Yhat, Yd_obs)]]; Ydc = true_obj(Xdc)
        doe_Y.append(Ydc); doe_models.append(name)
        log_points("DoE+Scheffe", s, Xdc, Ydc, Yd_obs)
        allY += [Yb, Yr, Ydc]
        print(f"  повторность {s + 1}/{n_seeds}: готово (модель Шеффе: {name})")

    Yd0 = true_obj(Xd); allY.append(Yd0)
    log_points("DoE, без модели", 0, Xd, Yd0)
    HV_ref = hv(np.vstack(allY))          # эмпирический ориентир: сетка ∪ все найденные точки
    if not (np.isfinite(HV_ref) and HV_ref > 0):
        raise RuntimeError(f"Некорректный HV_ref_union = {HV_ref}")

    def msd(v):
        v = np.asarray(v, float); return v.mean(), (v.std(ddof=1) if v.size > 1 else np.nan)
    rows = []
    for key, lab in [("BO", acq_name), ("Random", "Случайный поиск")]:
        A = np.array(curves[key]) / HV_ref
        m, sd = msd(A[:, -1]); fm, fsd = msd([f for f, _ in firsts[key]])
        row = dict(method=lab, n=N, HV_mean=m, HV_sd=sd,
                   n_prev_batch=k_prev, HV_prev_batch_mean=A[:, k_prev - 1].mean(),
                   first_feasible_mean=fm, first_feasible_sd=fsd,
                   n_fail=int(sum(fl for _, fl in firsts[key])), n_seeds=n_seeds)
        if key == "BO":
            fb = np.array([batch_of(f) if not fl else n_iter + 1 for f, fl in firsts[key]], float)
            row.update(first_feasible_batch_mean=fb.mean(),
                       feasible_in_initial_design_share=float(np.mean(fb == 0)))
        rows.append(row)
    rows.append(dict(method="Симплекс-решётка {3,2}+центроид × 4 дозы, без модели", n=len(Xd),
                     HV_mean=hv(Yd0) / HV_ref, n_fail=int(not (Yd0[:, 0] >= eta_req).any()), n_seeds=1))
    m, sd = msd([hv(Y) / HV_ref for Y in doe_Y])
    rows.append(dict(method="Тот же план + модель Шеффе (PRESS) + 2 подтверждающих опыта",
                     n=len(Xd) + 2, HV_mean=m, HV_sd=sd,
                     n_fail=int(sum(not (Y[:, 0] >= eta_req).any() for Y in doe_Y)), n_seeds=n_seeds,
                     scheffe_models="; ".join(f"{k}: {v}" for k, v in Counter(doe_models).items())))
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{OUT}/table_part3_bo_{tag}.csv", index=False); print(tab.round(3).to_string())
    pd.DataFrame(points).to_csv(f"{OUT}/part3_points_{tag}.csv", index=False)
    save_json(dict(acquisition=acq_name, bo_objectives=bo_objectives, cost_mode=cost_mode,
                   eta_req=eta_req, calib_shift_S=cal["S"], feasible_share_grid=feas_share,
                   HV_ref_union=HV_ref, n_init=n_init, n_iter=n_iter, q=q, N=N,
                   num_restarts=num_restarts, raw_samples=raw_samples,
                   ref=ref.numpy().tolist(), scheffe_models=doe_models),
              f"{OUT}/part3_setup_{tag}.json")

    fig, ax = plt.subplots(figsize=(6, 4)); n = np.arange(1, N + 1)
    for key, lab in [("BO", acq_name), ("Random", "Случайный поиск")]:
        A = np.array(curves[key]) / HV_ref; ax.plot(n, A.mean(0), label=lab)
        if len(A) > 1:
            ax.fill_between(n, A.mean(0) - A.std(0, ddof=1), A.mean(0) + A.std(0, ddof=1), alpha=0.2)
    ax.plot([len(Xd)], [hv(Yd0) / HV_ref], "ks", label="План без модели")
    ax.errorbar([len(Xd) + 2], [m], yerr=[0 if np.isnan(sd) else sd], fmt="k^",
                label="План + модель Шеффе + 2 опыта")
    ax.set_xlabel("Число опытов"); ax.set_ylabel("HV / HV_ref_union"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_part3_hv_{tag}.png", dpi=200); plt.close(fig)

# =====================================================================
if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", None)
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["1", "2", "3", "all"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--misspec", action="store_true", help="часть 2: только данные по модели (9)")
    ap.add_argument("--cost", default="treatment", choices=["treatment", "mixture"],
                    help="третий критерий: удельные затраты C·цена или цена смеси")
    ap.add_argument("--bo-objectives", default="deterministic", choices=["deterministic", "gp"],
                    help="известные критерии 2–3: точные функции или GP (отдельный метод)")
    ap.add_argument("--quick", action="store_true", help="быстрый пробный прогон")
    a = ap.parse_args()
    selftest()
    OUT = f"results_stage_b_seed{a.seed}" + ("_quick" if a.quick else "")
    os.makedirs(OUT, exist_ok=True)
    save_json(dict(args=vars(a), versions=lib_versions()),
              f"{OUT}/run_info_part{a.part}_{a.cost}_{a.bo_objectives}"
              f"{'_misspec' if a.misspec else ''}.json")
    ep = 300 if a.quick else 1500
    if a.part in ("1", "all"):
        print("Часть 1"); part1(a.seed, n_rep=20 if a.quick else 100)
    if a.part in ("2", "all"):
        print("Часть 2"); part2(a.seed, epochs=ep, misspec=a.misspec)
        if a.part == "all" and not a.misspec:
            print("Часть 2 (модель (9))"); part2(a.seed, epochs=ep, misspec=True)
    if a.part in ("3", "all"):
        print("Часть 3")
        part3(a.seed, n_seeds=1 if a.quick else 5, cost_mode=a.cost, bo_objectives=a.bo_objectives,
              num_restarts=4 if a.quick else 10, raw_samples=64 if a.quick else 256)