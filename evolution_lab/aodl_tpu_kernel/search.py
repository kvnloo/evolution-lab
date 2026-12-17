"""Vectorized TPU/JAX (pmap + vmap + lax.scan) + NumPy-fallback AODL policy search engine."""
from __future__ import annotations

import pathlib
import time
from typing import Any

import numpy as np

from .codec import (
    BASELINE_SEED_GENOME,
    GAMMA_LEGAL_MASK,
    KILL_WALL_VALUES,
    LANE_MIN_WALL_MIN,
    LANES,
    MAX_CARD,
    NUM_GENES,
    NUM_LANES,
    gene_to_dict,
)

try:
    import jax
    import jax.numpy as jnp

    HAS_JAX = True
except ImportError:
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    HAS_JAX = False

DEFAULT_WEIGHTS: dict[str, float] = {
    "w_ok": 1.00,
    "w_esc": 1.25,
    "w_cost": 0.14,
    "w_wall": 0.12,
    "w_human": 0.18,
}


def load_env_arrays(npz_path: pathlib.Path) -> dict[str, np.ndarray]:
    raw = np.load(npz_path)
    return {k: raw[k] for k in raw.files}


def make_synthetic_smoke_env(seed: int = 0) -> dict[str, np.ndarray]:
    """Tiny offline synthetic replay bundle strictly for unit tests (never used for promotion)."""
    rng = np.random.default_rng(seed)
    n = 280
    ep_lane = rng.integers(0, NUM_LANES, size=n, dtype=np.int32)
    ep_state = np.zeros((n, 12), dtype=np.float32)
    ep_state[np.arange(n), ep_lane] = 1.0
    ep_state[:, 7:] = rng.uniform(0.2, 0.9, size=(n, 5)).astype(np.float32)
    ep_action = np.zeros((n, NUM_GENES), dtype=np.int32)
    for i in range(n):
        l_idx = int(ep_lane[i])
        for g in range(NUM_GENES):
            legal = np.where(GAMMA_LEGAL_MASK[l_idx, g])[0]
            ep_action[i, g] = int(rng.choice(legal))
    p_ok = np.clip(0.45 + 0.10 * (ep_action[:, 1] - 2) + 0.06 * (ep_action[:, 9] - 1), 0.1, 0.95)
    ok = (rng.uniform(size=n) < p_ok).astype(np.float32)
    ep_outcome = np.stack(
        [ok, 1.0 - ok, rng.uniform(0.3, 2.0, n), rng.uniform(0.1, 0.8, n), rng.uniform(0.1, 1.5, n)],
        axis=1,
    ).astype(np.float32)
    ep_is_val = np.arange(n) >= int(0.75 * n)

    env: dict[str, np.ndarray] = {
        "ep_lane": ep_lane,
        "ep_state": ep_state,
        "ep_action": ep_action,
        "ep_outcome": ep_outcome,
        "ep_is_val": ep_is_val,
        "ep_source": np.zeros(n, dtype=np.int32),
        "gamma_legal_mask": GAMMA_LEGAL_MASK.copy(),
        "baseline_seed_genome": BASELINE_SEED_GENOME.copy(),
        "cost_mult": np.ones((NUM_GENES, MAX_CARD), dtype=np.float32),
        "wall_mult": np.ones((NUM_GENES, MAX_CARD), dtype=np.float32),
        "human_cost": np.zeros((NUM_GENES, MAX_CARD), dtype=np.float32),
    }
    env["cost_mult"][8, :4] = [0.20, 0.55, 0.85, 2.40]
    env["wall_mult"][2, :5] = [1.40, 1.05, 0.80, 0.65, 0.55]
    env["human_cost"][1, :5] = [1.6, 1.4, 0.85, 0.55, 0.25]
    for sp in ("train", "val"):
        env[f"{sp}_lane_alpha"] = np.full(NUM_LANES, 22.0, dtype=np.float32)
        env[f"{sp}_lane_beta"] = np.full(NUM_LANES, 12.0, dtype=np.float32)
        env[f"{sp}_lane_esc_a"] = np.full(NUM_LANES, 8.0, dtype=np.float32)
        env[f"{sp}_lane_esc_b"] = np.full(NUM_LANES, 26.0, dtype=np.float32)
        lift = np.zeros((NUM_LANES, NUM_GENES, MAX_CARD), dtype=np.float32)
        esc = np.zeros((NUM_LANES, NUM_GENES, MAX_CARD), dtype=np.float32)
        lift[:, 1, :5] = np.array([-0.4, -0.3, 0.0, 0.18, 0.32], dtype=np.float32)
        esc[:, 1, :5] = np.array([0.4, 0.35, 0.05, -0.15, -0.35], dtype=np.float32)
        env[f"{sp}_lift_logit"] = lift
        env[f"{sp}_esc_logit"] = esc
        env[f"{sp}_cell_n"] = np.full((NUM_LANES, NUM_GENES, MAX_CARD), 25.0, dtype=np.float32)
    return env


def _np_sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _np_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _eval_one_numpy(
    env: dict[str, np.ndarray],
    genome: np.ndarray,
    rng: np.random.Generator,
    *,
    split: str,
    mc: int,
    gamma_mask: np.ndarray,
    weights: dict[str, float],
) -> dict[str, Any]:
    g = np.clip(genome.astype(np.int32), 0, MAX_CARD - 1)
    l_idx = np.arange(NUM_LANES)[:, None]
    g_idx = np.arange(NUM_GENES)[None, :]
    is_legal = bool(np.all(gamma_mask[l_idx, g_idx, g]))

    la = env[f"{split}_lane_alpha"].astype(np.float32)
    lb = env[f"{split}_lane_beta"].astype(np.float32)
    ea = env[f"{split}_lane_esc_a"].astype(np.float32)
    eb = env[f"{split}_lane_esc_b"].astype(np.float32)
    base_logit = _np_logit(la / (la + lb))
    base_esc_logit = _np_logit(ea / (ea + eb))
    base_std = np.sqrt(1.0 / np.maximum(la, 1.0) + 1.0 / np.maximum(lb, 1.0))

    lifts = env[f"{split}_lift_logit"][l_idx, g_idx, g]
    elifts = env[f"{split}_esc_logit"][l_idx, g_idx, g]
    ns = env[f"{split}_cell_n"][l_idx, g_idx, g]
    gene_std = 0.22 / np.sqrt(ns + 8.0)

    topo, verif, k_idx, kill_idx, m_tier, scope = g[:, 0], g[:, 1], g[:, 2], g[:, 7], g[:, 8], g[:, 9]
    k_mismatch = ((topo != 5) & (k_idx == 0)).astype(np.float32) * (-0.25)
    armc_syn = ((np.arange(NUM_LANES) <= 2) & (topo == 1) & (k_idx >= 2) & (m_tier <= 2)).astype(np.float32) * 0.18
    ver_syn = ((verif == 4) & (scope >= 2)).astype(np.float32) * 0.14
    trunc_pen = (KILL_WALL_VALUES[kill_idx] < LANE_MIN_WALL_MIN).astype(np.float32) * (-0.45)

    mu_s = base_logit + lifts.sum(axis=1) + k_mismatch + armc_syn + ver_syn + trunc_pen
    mu_e = base_esc_logit + elifts.sum(axis=1) - ver_syn - 0.10 * (verif >= 3).astype(np.float32) - trunc_pen * 0.5
    tot_std = np.sqrt(base_std**2 + (gene_std**2).sum(axis=1))

    p_draws = _np_sigmoid(mu_s[None, :] + rng.normal(size=(mc, NUM_LANES)) * tot_std[None, :])
    e_draws = _np_sigmoid(mu_e[None, :] + rng.normal(size=(mc, NUM_LANES)) * tot_std[None, :])

    lcb_s = np.quantile(p_draws, 0.10, axis=0)
    ucb_e = np.quantile(e_draws, 0.90, axis=0)
    cost_l = np.prod(env["cost_mult"][g_idx, g], axis=1) * 1.2
    wall_l = np.prod(env["wall_mult"][g_idx, g], axis=1) * 0.6
    human_l = np.sum(env["human_cost"][g_idx, g], axis=1)

    util_l = (
        weights["w_ok"] * lcb_s
        - weights["w_esc"] * ucb_e
        - weights["w_cost"] * np.log1p(cost_l)
        - weights["w_wall"] * wall_l
        - weights["w_human"] * human_l
    )
    fit = float(util_l.mean()) if is_legal else -1e6
    bd_cost = int(np.clip(np.floor(np.log1p(cost_l.mean()) / 0.38), 0, 7))
    rigor = float((verif * 1.2 + scope * 0.8).mean())
    bd_rigor = int(np.clip(np.floor((rigor - 3.6) * 2.1), 0, 7))
    return {
        "fitness": fit, "is_legal": is_legal, "util_lane": util_l,
        "lcb_success": lcb_s, "ucb_escape": ucb_e,
        "cost_lane": cost_l, "wall_lane": wall_l, "human_lane": human_l,
        "bd_cost": bd_cost, "bd_rigor": bd_rigor,
    }


def _make_jax_evaluator(env: dict[str, np.ndarray], split: str, gamma_mask: np.ndarray, weights: dict[str, float]):
    la = jnp.asarray(env[f"{split}_lane_alpha"], dtype=jnp.float32)
    lb = jnp.asarray(env[f"{split}_lane_beta"], dtype=jnp.float32)
    ea = jnp.asarray(env[f"{split}_lane_esc_a"], dtype=jnp.float32)
    eb = jnp.asarray(env[f"{split}_lane_esc_b"], dtype=jnp.float32)
    lift_logit = jnp.asarray(env[f"{split}_lift_logit"], dtype=jnp.float32)
    esc_logit = jnp.asarray(env[f"{split}_esc_logit"], dtype=jnp.float32)
    cell_n = jnp.asarray(env[f"{split}_cell_n"], dtype=jnp.float32)
    cost_mult = jnp.asarray(env["cost_mult"], dtype=jnp.float32)
    wall_mult = jnp.asarray(env["wall_mult"], dtype=jnp.float32)
    human_cost = jnp.asarray(env["human_cost"], dtype=jnp.float32)
    gmask = jnp.asarray(gamma_mask, dtype=jnp.bool_)
    min_wall_j = jnp.asarray(LANE_MIN_WALL_MIN, dtype=jnp.float32)
    kill_vals_j = jnp.asarray(KILL_WALL_VALUES, dtype=jnp.float32)

    lane_idx = jnp.arange(NUM_LANES)[:, None]
    gene_idx = jnp.arange(NUM_GENES)[None, :]

    def _jlogit(p):
        p = jnp.clip(p, 1e-4, 1.0 - 1e-4)
        return jnp.log(p / (1.0 - p))

    base_logit = _jlogit(la / (la + lb))
    base_esc_logit = _jlogit(ea / (ea + eb))
    base_std = jnp.sqrt(1.0 / jnp.maximum(la, 1.0) + 1.0 / jnp.maximum(lb, 1.0))

    w_ok, w_esc, w_cost, w_wall, w_human = (
        float(weights["w_ok"]), float(weights["w_esc"]), float(weights["w_cost"]),
        float(weights["w_wall"]), float(weights["w_human"]),
    )

    def eval_one(genome, key, mc: int):
        g = jnp.clip(genome, 0, MAX_CARD - 1)
        is_legal = jnp.all(gmask[lane_idx, gene_idx, g])
        lifts = lift_logit[lane_idx, gene_idx, g]
        elifts = esc_logit[lane_idx, gene_idx, g]
        ns = cell_n[lane_idx, gene_idx, g]
        gene_std = 0.22 / jnp.sqrt(ns + 8.0)

        topo, verif, k_idx, kill_idx, m_tier, scope = g[:, 0], g[:, 1], g[:, 2], g[:, 7], g[:, 8], g[:, 9]
        k_mismatch = ((topo != 5) & (k_idx == 0)).astype(jnp.float32) * (-0.25)
        armc_syn = ((lane_idx[:, 0] <= 2) & (topo == 1) & (k_idx >= 2) & (m_tier <= 2)).astype(jnp.float32) * 0.18
        ver_syn = ((verif == 4) & (scope >= 2)).astype(jnp.float32) * 0.14
        trunc_pen = (kill_vals_j[kill_idx] < min_wall_j).astype(jnp.float32) * (-0.45)

        mu_s = base_logit + jnp.sum(lifts, axis=1) + k_mismatch + armc_syn + ver_syn + trunc_pen
        mu_e = base_esc_logit + jnp.sum(elifts, axis=1) - ver_syn - 0.10 * (verif >= 3).astype(jnp.float32) - trunc_pen * 0.5
        tot_std = jnp.sqrt(base_std**2 + jnp.sum(gene_std**2, axis=1))

        k1, k2 = jax.random.split(key)
        p_draws = jax.nn.sigmoid(mu_s[None, :] + jax.random.normal(k1, (mc, NUM_LANES)) * tot_std[None, :])
        e_draws = jax.nn.sigmoid(mu_e[None, :] + jax.random.normal(k2, (mc, NUM_LANES)) * tot_std[None, :])

        lcb_s = jnp.quantile(p_draws, 0.10, axis=0)
        ucb_e = jnp.quantile(e_draws, 0.90, axis=0)
        cost_l = jnp.prod(cost_mult[gene_idx, g], axis=1) * 1.2
        wall_l = jnp.prod(wall_mult[gene_idx, g], axis=1) * 0.6
        human_l = jnp.sum(human_cost[gene_idx, g], axis=1)

        util_l = w_ok * lcb_s - w_esc * ucb_e - w_cost * jnp.log1p(cost_l) - w_wall * wall_l - w_human * human_l
        fit = jnp.where(is_legal, jnp.mean(util_l), -1e6)
        bd_cost = jnp.clip(jnp.floor(jnp.log1p(jnp.mean(cost_l)) / 0.38).astype(jnp.int32), 0, 7)
        rigor = jnp.mean(verif.astype(jnp.float32) * 1.2 + scope.astype(jnp.float32) * 0.8)
        bd_rigor = jnp.clip(jnp.floor((rigor - 3.6) * 2.1).astype(jnp.int32), 0, 7)
        return {
            "fitness": fit, "is_legal": is_legal, "util_lane": util_l,
            "lcb_success": lcb_s, "ucb_escape": ucb_e,
            "cost_lane": cost_l, "wall_lane": wall_l, "human_lane": human_l,
            "bd_cost": bd_cost, "bd_rigor": bd_rigor,
        }

    return eval_one


def run_map_elites(
    env: dict[str, np.ndarray],
    *,
    gens: int = 80,
    pop_total: int = 128,
    mc: int = 32,
    seed: int = 0,
    gamma_mask: np.ndarray | None = None,
    weights: dict[str, float] | None = None,
    warm_seed_genome: np.ndarray | None = None,
    force_numpy: bool = False,
) -> dict[str, Any]:
    gmask = env["gamma_legal_mask"].astype(np.bool_) if gamma_mask is None else gamma_mask.astype(np.bool_)
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    base = env["baseline_seed_genome"].astype(np.int32)
    seed_g = base if warm_seed_genome is None else warm_seed_genome.astype(np.int32)

    if HAS_JAX and not force_numpy:
        return _run_map_elites_jax(env, gens=gens, pop_total=pop_total, mc=mc, seed=seed, gamma_mask=gmask, weights=w, seed_g=seed_g)
    return _run_map_elites_numpy(env, gens=gens, pop_total=pop_total, mc=mc, seed=seed, gamma_mask=gmask, weights=w, seed_g=seed_g)


def _run_map_elites_numpy(env, *, gens, pop_total, mc, seed, gamma_mask, weights, seed_g) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    N_NICHES = 64
    arch_fit = np.full(N_NICHES, -1e9, dtype=np.float32)
    arch_gen = np.broadcast_to(seed_g[None, :, :], (N_NICHES, NUM_LANES, NUM_GENES)).copy()
    t0 = time.time()

    def sample_one() -> np.ndarray:
        g = np.zeros((NUM_LANES, NUM_GENES), dtype=np.int32)
        for l_idx in range(NUM_LANES):
            for j in range(NUM_GENES):
                legal = np.where(gamma_mask[l_idx, j])[0]
                g[l_idx, j] = int(rng.choice(legal))
        return g

    evals = 0
    for gen_i in range(gens + 1):
        if gen_i == 0:
            pop = [seed_g.copy()] + [sample_one() for _ in range(pop_total - 1)]
        else:
            pop = []
            valid = np.where(arch_fit > -1e8)[0]
            for _ in range(pop_total):
                p1 = arch_gen[int(rng.choice(valid))]
                p2 = arch_gen[int(rng.choice(valid))]
                c = np.where(rng.uniform(size=(NUM_LANES, 1)) < 0.5, p1, p2).copy()
                fresh = sample_one()
                c = np.where(rng.uniform(size=(NUM_LANES, NUM_GENES)) < 0.14, fresh, c)
                pop.append(c)
        for cand in pop:
            res = _eval_one_numpy(env, cand, rng, split="train", mc=mc, gamma_mask=gamma_mask, weights=weights)
            evals += mc
            nid = res["bd_cost"] * 8 + res["bd_rigor"]
            if res["fitness"] > arch_fit[nid]:
                arch_fit[nid] = res["fitness"]
                arch_gen[nid] = cand

    elapsed = time.time() - t0
    best_n = int(np.argmax(arch_fit))
    filled = arch_fit > -1e8
    lean_cands = [n for n in range(N_NICHES) if (n // 8) <= 2 and filled[n]]
    lean_n = int(max(lean_cands, key=lambda n: arch_fit[n])) if lean_cands else best_n
    return {
        "backend": "numpy", "n_devices": 1, "pop_total": pop_total, "gens": gens, "mc": mc,
        "elapsed_sec": round(elapsed, 3), "policy_episode_evals": evals,
        "evals_per_sec": int(evals / max(elapsed, 1e-4)),
        "filled_niches": int(filled.sum()), "best_niche": [best_n // 8, best_n % 8],
        "best_train_fitness": round(float(arch_fit[best_n]), 4), "best_genome": arch_gen[best_n].astype(np.int32),
        "lean_niche": [lean_n // 8, lean_n % 8], "lean_train_fitness": round(float(arch_fit[lean_n]), 4),
        "lean_genome": arch_gen[lean_n].astype(np.int32),
    }


def _run_map_elites_jax(env, *, gens, pop_total, mc, seed, gamma_mask, weights, seed_g) -> dict[str, Any]:
    n_dev = jax.device_count()
    pop_per_dev = max(8, (pop_total + n_dev - 1) // n_dev)
    eval_one = _make_jax_evaluator(env, "train", gamma_mask, weights)
    gmask_j = jnp.asarray(gamma_mask, dtype=jnp.bool_)
    seed_j = jnp.asarray(seed_g, dtype=jnp.int32)
    N_NICHES = 64

    def sample_batch(key, n: int):
        logits = jnp.where(gmask_j, 0.0, -1e9)
        noise = jax.random.gumbel(key, shape=(n, NUM_LANES, NUM_GENES, MAX_CARD))
        return jnp.argmax(logits[None, :, :, :] + noise, axis=-1).astype(jnp.int32)

    def dev_search(dev_key):
        k_init, k_eval, k_loop = jax.random.split(dev_key, 3)
        init_pop = sample_batch(k_init, pop_per_dev).at[0].set(seed_j)
        eval_batch = jax.vmap(lambda g, k: eval_one(g, k, mc))

        def update_archive(a_fit, a_gen, pop, res):
            nids = res["bd_cost"] * 8 + res["bd_rigor"]
            fit = res["fitness"]

            def body(n_id, carry):
                af, ag = carry
                mf = jnp.where(nids == n_id, fit, -1e9)
                bi = jnp.argmax(mf)
                bf = mf[bi]
                bet = bf > af[n_id]
                af = af.at[n_id].set(jnp.where(bet, bf, af[n_id]))
                ag = ag.at[n_id].set(jnp.where(bet, pop[bi], ag[n_id]))
                return (af, ag)

            return jax.lax.fori_loop(0, N_NICHES, body, (a_fit, a_gen))

        af0 = jnp.full((N_NICHES,), -1e9, dtype=jnp.float32)
        ag0 = jnp.broadcast_to(seed_j[None, :, :], (N_NICHES, NUM_LANES, NUM_GENES)).copy()
        af0, ag0 = update_archive(af0, ag0, init_pop, eval_batch(init_pop, jax.random.split(k_eval, pop_per_dev)))

        def step(carry, key_t):
            af, ag = carry
            ks, kc, km, ke = jax.random.split(key_t, 4)
            vl = jnp.where(af > -1e8, af * 4.0, -1e9)
            p1 = ag[jax.random.categorical(ks, vl, shape=(pop_per_dev,))]
            p2 = ag[jax.random.categorical(kc, vl, shape=(pop_per_dev,))]
            cx = jax.random.bernoulli(kc, 0.5, shape=(pop_per_dev, NUM_LANES, 1))
            ch = jnp.where(cx, p1, p2)
            km1, km2 = jax.random.split(km)
            ch = jnp.where(jax.random.uniform(km2, (pop_per_dev, NUM_LANES, NUM_GENES)) < 0.14, sample_batch(km1, pop_per_dev), ch)
            af, ag = update_archive(af, ag, ch, eval_batch(ch, jax.random.split(ke, pop_per_dev)))
            return (af, ag), jnp.max(af)

        (final_fit, final_gen), hist = jax.lax.scan(step, (af0, ag0), jax.random.split(k_loop, gens))
        return final_fit, final_gen, hist

    pmap_fn = jax.pmap(dev_search)
    t0 = time.time()
    all_fit, all_gen, _ = pmap_fn(jax.random.split(jax.random.PRNGKey(seed), n_dev))
    jax.block_until_ready(all_fit)
    elapsed = time.time() - t0

    af_np = np.asarray(all_fit)
    ag_np = np.asarray(all_gen)
    best_dev = np.argmax(af_np, axis=0)
    m_fit = af_np[best_dev, np.arange(N_NICHES)]
    m_gen = ag_np[best_dev, np.arange(N_NICHES)]
    filled = m_fit > -1e8
    best_n = int(np.argmax(m_fit))
    lean_cands = [n for n in range(N_NICHES) if (n // 8) <= 2 and filled[n]]
    lean_n = int(max(lean_cands, key=lambda n: m_fit[n])) if lean_cands else best_n
    total_evals = int(n_dev * pop_per_dev * (gens + 1) * mc)
    return {
        "backend": f"jax-{jax.default_backend()}", "n_devices": n_dev,
        "pop_total": int(n_dev * pop_per_dev), "gens": gens, "mc": mc,
        "elapsed_sec": round(elapsed, 3), "policy_episode_evals": total_evals,
        "evals_per_sec": int(total_evals / max(elapsed, 1e-4)),
        "filled_niches": int(filled.sum()), "best_niche": [best_n // 8, best_n % 8],
        "best_train_fitness": round(float(m_fit[best_n]), 4), "best_genome": m_gen[best_n].astype(np.int32),
        "lean_niche": [lean_n // 8, lean_n % 8], "lean_train_fitness": round(float(m_fit[lean_n]), 4),
        "lean_genome": m_gen[lean_n].astype(np.int32),
    }


def run_contextual_es(
    env: dict[str, np.ndarray],
    *,
    iters: int = 80,
    pop: int = 64,
    mc: int = 24,
    seed: int = 7,
    gamma_mask: np.ndarray | None = None,
    weights: dict[str, float] | None = None,
    force_numpy: bool = False,
) -> dict[str, Any]:
    gmask = env["gamma_legal_mask"].astype(np.bool_) if gamma_mask is None else gamma_mask.astype(np.bool_)
    w = {**DEFAULT_WEIGHTS, **(weights or {})}

    ep_l = env["ep_lane"][~env["ep_is_val"]]
    ep_s = env["ep_state"][~env["ep_is_val"]]
    s_canon = np.zeros((NUM_LANES, ep_s.shape[1]), dtype=np.float32)
    for l_idx in range(NUM_LANES):
        m = ep_l == l_idx
        s_canon[l_idx] = ep_s[m].mean(axis=0) if np.any(m) else np.eye(NUM_LANES, ep_s.shape[1])[l_idx]

    D_IN, H, D_OUT = ep_s.shape[1], 48, NUM_GENES * MAX_CARD
    N_PARAMS = D_IN * H + H + H * D_OUT + D_OUT

    if not (HAS_JAX and not force_numpy):
        rng = np.random.default_rng(seed)
        theta = rng.normal(0.0, 0.15, size=N_PARAMS).astype(np.float32)
        best_th, best_f = theta.copy(), -1e9
        t0 = time.time()

        def fwd_np(th: np.ndarray) -> np.ndarray:
            i0 = D_IN * H
            i1 = i0 + H
            i2 = i1 + H * D_OUT
            h = np.tanh(s_canon @ th[:i0].reshape(D_IN, H) + th[i0:i1])
            logits = (h @ th[i1:i2].reshape(H, D_OUT) + th[i2:]).reshape(NUM_LANES, NUM_GENES, MAX_CARD)
            return np.argmax(np.where(gmask, logits, -1e9), axis=-1).astype(np.int32)

        half = max(4, pop // 2)
        for _ in range(iters):
            eh = rng.normal(size=(half, N_PARAMS)).astype(np.float32)
            eps = np.concatenate([eh, -eh], axis=0)
            fits = np.array([
                _eval_one_numpy(env, fwd_np(theta + 0.25 * e), rng, split="train", mc=mc, gamma_mask=gmask, weights=w)["fitness"]
                for e in eps
            ], dtype=np.float32)
            adv = (fits - fits.mean()) / (fits.std() + 1e-6)
            theta = theta + 0.08 * (adv[:, None] * eps).mean(axis=0) / 0.25
            bi = int(np.argmax(fits))
            if float(fits[bi]) > best_f:
                best_f = float(fits[bi])
                best_th = (theta + 0.25 * eps[bi]).copy()
        return {
            "backend": "numpy", "n_params": N_PARAMS, "iters": iters, "pop": 2 * half,
            "elapsed_sec": round(time.time() - t0, 3), "best_train_fitness": round(best_f, 4),
            "distilled_genome": fwd_np(best_th),
        }

    eval_one = _make_jax_evaluator(env, "train", gmask, w)
    s_canon_j = jnp.asarray(s_canon)
    gmask_j = jnp.asarray(gmask, dtype=jnp.bool_)

    def forward_to_genome(theta):
        i0 = D_IN * H
        i1 = i0 + H
        i2 = i1 + H * D_OUT
        h = jnp.tanh(s_canon_j @ theta[:i0].reshape(D_IN, H) + theta[i0:i1])
        logits = (h @ theta[i1:i2].reshape(H, D_OUT) + theta[i2:]).reshape(NUM_LANES, NUM_GENES, MAX_CARD)
        return jnp.argmax(jnp.where(gmask_j, logits, -1e9), axis=-1).astype(jnp.int32)

    @jax.jit
    def train_es(key):
        half = max(4, pop // 2)
        k_init, k_scan = jax.random.split(key)
        th0 = jax.random.normal(k_init, (N_PARAMS,)) * 0.15

        def step(carry, key_t):
            th, bth, bf = carry
            ke, kv = jax.random.split(key_t)
            eh = jax.random.normal(ke, (half, N_PARAMS))
            eps = jnp.concatenate([eh, -eh], axis=0)
            ths = th[None, :] + 0.25 * eps
            gs = jax.vmap(forward_to_genome)(ths)
            fits = jax.vmap(lambda g, k: eval_one(g, k, mc)["fitness"])(gs, jax.random.split(kv, 2 * half))
            adv = (fits - jnp.mean(fits)) / (jnp.std(fits) + 1e-6)
            th_new = th + 0.08 * jnp.mean(adv[:, None] * eps, axis=0) / 0.25
            bi = jnp.argmax(fits)
            cand_f = fits[bi]
            imp = cand_f > bf
            return (th_new, jnp.where(imp, ths[bi], bth), jnp.where(imp, cand_f, bf)), cand_f

        (_, bth, bf), _ = jax.lax.scan(step, (th0, th0, -1e9), jax.random.split(k_scan, iters))
        return forward_to_genome(bth), bf

    t0 = time.time()
    dg, bf = train_es(jax.random.PRNGKey(seed))
    jax.block_until_ready(dg)
    return {
        "backend": f"jax-{jax.default_backend()}", "n_params": N_PARAMS, "iters": iters, "pop": pop,
        "elapsed_sec": round(time.time() - t0, 3), "best_train_fitness": round(float(bf), 4),
        "distilled_genome": np.asarray(dg, dtype=np.int32),
    }


def evaluate_heldout(
    env: dict[str, np.ndarray],
    genome: np.ndarray,
    *,
    mc: int = 256,
    seed: int = 999,
    gamma_mask: np.ndarray | None = None,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    gmask = env["gamma_legal_mask"].astype(np.bool_) if gamma_mask is None else gamma_mask.astype(np.bool_)
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    rng = np.random.default_rng(seed)
    res = _eval_one_numpy(env, genome, rng, split="val", mc=mc, gamma_mask=gmask, weights=w)

    vmask = env["ep_is_val"]
    v_lanes = env["ep_lane"][vmask]
    v_acts = env["ep_action"][vmask]
    v_outs = env["ep_outcome"][vmask]
    key_axes = [0, 1, 8, 9]
    matches = (v_acts[:, key_axes] == genome[v_lanes][:, key_axes]).mean(axis=1)
    sw = np.exp(4.0 * (matches - 1.0))
    ips_ok = float(np.sum(sw * v_outs[:, 0]) / np.maximum(np.sum(sw), 1e-8))
    ips_bad = float(np.sum(sw * v_outs[:, 1]) / np.maximum(np.sum(sw), 1e-8))
    ips_cost = float(np.sum(sw * v_outs[:, 2]) / np.maximum(np.sum(sw), 1e-8))

    return {
        "heldout_val_fitness": round(float(res["fitness"]), 4),
        "heldout_mean_lcb90_success": round(float(res["lcb_success"].mean()), 4),
        "heldout_mean_ucb90_escape": round(float(res["ucb_escape"].mean()), 4),
        "heldout_mean_cost_usd": round(float(res["cost_lane"].mean()), 3),
        "heldout_mean_wall_hr": round(float(res["wall_lane"].mean()), 3),
        "heldout_mean_human_load": round(float(res["human_lane"].mean()), 3),
        "direct_soft_ips_val": {
            "n_val_episodes": int(vmask.sum()),
            "weighted_success": round(ips_ok, 4),
            "weighted_escape": round(ips_bad, 4),
            "weighted_cost_usd": round(ips_cost, 3),
        },
        "per_lane": [
            {
                "lane": LANES[l_idx]["slug"],
                "util": round(float(res["util_lane"][l_idx]), 4),
                "lcb_success": round(float(res["lcb_success"][l_idx]), 4),
                "ucb_escape": round(float(res["ucb_escape"][l_idx]), 4),
                "cost_usd": round(float(res["cost_lane"][l_idx]), 3),
                "wall_hr": round(float(res["wall_lane"][l_idx]), 3),
                "config": gene_to_dict(l_idx, genome[l_idx]),
            }
            for l_idx in range(NUM_LANES)
        ],
    }
