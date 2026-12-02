# Chapter 3 (Continuation): Pure Native Enhancements to Ellipsoidal LiuQP — Rigorous Mathematical Derivations, Proofs & Complete Experimental Report

> **Reading Guide**: This document seamlessly continues [Chapter 2 · Ellipsoidal LiuQP Mathematical Derivation](../library/pages/ch02.html) ([Download Ch. 2 MD](../library/files/ch02/02_%E6%A4%AD%E7%90%83%E5%9E%8BLiuQP%E6%95%B0%E5%AD%A6%E6%8E%A8%E5%AF%BC.md)), preserving its exact notation ($\tilde{s}_{ij}, a_{ij}, c_{ij}, h_{ij}, J_{p,i}(q), d_{\mathrm{safe}}$, Eqs. (17), (23E), (26E), (27E), (E-I4), (E-J2)). Starting from the open native limitations identified in Sections 2.11 and 2.13 of Chapter 2, we derive every component of **`Native-Geo`** step-by-step with proofs, attribute each module transparently, and summarize all 6 experimental suites.

---

## 0. Executive Attribution Ledger: What Was Already in `known_v6` vs. Newly Built

| Module | Provenance | Problem Addressed | Verified Gain (Strict Audit) |
| :--- | :--- | :--- | :--- |
| Tight ellipsoid cover + ellipsoidal separating-hyperplane pruning | **Pre-existing in `known_v6`** (this study adds controlled ablation & proof; **no IRIS-ZO misattribution**) | Failure Mode 1 (geometry): restores narrow passages blocked by spheres | Held-out `13.8% → 33.9%` (+23/-1, $p=2.98\times10^{-6}$); active QP rows cut **-27% to -36%** |
| Broad-phase comparison (`NativeBallTree` vs 5-level MVT vs 1-level hash) | **Pre-existing C++ kernels** (this study discovers MVT degeneration & benchmarks Ball Tree) | Disproves degenerated-MVT claim; selects fastest broad-phase | 5-level MVT degenerates 100% to Level 5; C++ Ball Tree queries in **0.014–0.024 ms** (2–3× faster) |
| **Discrete ZOH Braking Barrier (`BrakingRowRule`, Eq. 23N)** | **Newly built** | Failure Mode 1 (dynamics): replaces slow external backup executor | **0 collisions, 0 margin audit fails** across 320 + 109 + 39 stress runs |
| **One-Sided Near Damping (Eq. 26N)** | **Newly built** | Removes symmetric drag on retreat/sliding in Eq. (26E) | Smooth narrow-passage traversal |
| **`quadprog` Exact Active-Set Solver (OSQP fallback)** | **Newly built** | Eliminates OSQP 53–60 ms `p99` tail stalls | 0.06 ms QP solve; `p99` cut from **53–60 ms → 2.1–5.6 ms** |
| **Clearance-Weighted 3D Voxel Geodesic Flow (Eq. 17N)** | **Newly built** | **Failure Mode 2 (local minima)**: replaces straight-line pull with zero state machine | Held-out `33.9% → 74.3%` (**+44/-0, $p=1.14\times10^{-13}$**); MBM **`41.1% → 90.0%`**; 320-run Tier-1 **98.0%** |
| **Tri-State Ray Carving + Distal Frontier Crawl + Nullspace Active-Look** | **Newly built** | Resolves unknown-environment visual blind-spot collisions | 80 severe-occlusion runs: **`30 → 19 → 0 collisions`**, `43.8% → 53.8%`, `p99 = 6.07 ms` |
| **Legacy Exp B (79 s Goal-IK + sliding state machine) / Dynamic PPO / KKT dual hacks** | **Completely removed** | Restores pure native principle (*remove LiuQP → nothing moves*) | Eliminates 20× slowdown and tangled scope |

---

## 1. Starting Point from Chapter 2 (Eq. E-I4)

Chapter 2 establishes the single-step ellipsoidal LiuQP (Eq. E-I4):

$$
\begin{aligned}
\min_{\dot{q}\in\mathbb{R}^6}\quad & \|\dot{q}\|_2^2 + \lambda\|J_{\mathrm{ee}}(q)\dot{q} - b(q)\|_2^2 + \sum_{(i,j)\in\mathcal{N}} \mu_{ij}\|a_{ij}\dot{q}\|_2^2, \\
\mathrm{s.t.}\quad & \dot{q}_{\min}(q) \le \dot{q} \le \dot{q}_{\max}(q),\quad \hat{s}_{if}^T J_{p,i}(q)\dot{q} \le \frac{d_{if}-r_i}{\Delta t}, \\
& a_{ij}\dot{q} \le \frac{h_{ij}}{\Delta t},\;\forall(i,j)\in\mathcal{S}^E,\qquad a_{ij}\dot{q} \le \gamma_{ij}<0,\;\forall(i,j)\in\mathcal{C}.
\end{aligned}
\tag{3.1}
$$

Three native gaps remained open: (1) braking overshoot under $|\ddot{q}|\le 10\text{ rad/s}^2$, symmetric near-damping drag, and OSQP tail stalls; (2) KKT deadlock under straight-line $b(q)=K(p_g-p_{\mathrm{ee}})$; (3) unknown-environment blind-spot collisions.

---

## 2. Constraint & Solver Derivations (Eqs. 23E → 23N, 26E → 26N)

### 2.1 Discrete ZOH Braking Velocity Barrier (`BrakingRowRule`)

Under joint acceleration limits $|\dot{q}_k-\dot{q}_{k-1}|\le a_{\max}\Delta t\cdot\mathbf{1}_6$ ($a_{\max}=10\text{ rad/s}^2$), a naive one-step Euler speed $v_0 = h_{ij}/\Delta t$ drives clearance to zero at the end of the step, leaving an unavoidable stopping overshoot $v_0^2/(2a_{\mathrm{eff}})>0$.

Define conservative effective normal deceleration:

$$
a_{\mathrm{eff},ij} = \max\!\Big(0.25,\; \eta\, a_{\max} \max\!\big(\|a_{ij}\|_2,\, 0.15\big)\Big),\qquad \eta=0.35.
\tag{3.2}
$$

Under discrete ZOH execution (constant speed $v>0$ for $\Delta t$, then constant deceleration $a_{\mathrm{eff},ij}$ to rest), total stopping displacement is $D_{\mathrm{stop}}(v) = v\Delta t + \frac{v^2}{2a_{\mathrm{eff},ij}}$. Enforcing $D_{\mathrm{stop}}(v) \le h_{ij}$ gives the quadratic inequality $v^2 + (2a_{\mathrm{eff},ij}\Delta t)v - 2a_{\mathrm{eff},ij}h_{ij} \le 0$, whose unique positive root yields **Eq. (23N)**:

$$
a_{ij}\dot{q} \le b_{ij}^{\mathrm{brake}} \triangleq
\begin{cases}
\min\!\left(\dfrac{h_{ij}}{\Delta t},\; -a_{\mathrm{eff},ij}\Delta t + \sqrt{(a_{\mathrm{eff},ij}\Delta t)^2 + 2 a_{\mathrm{eff},ij} h_{ij}}\right), & h_{ij} > 0, \\[8pt]
\dfrac{h_{ij}}{\Delta t}, & h_{ij} \le 0.
\end{cases}
\tag{23N}
$$

### 2.2 One-Sided Near Damping (Eq. 26N)

Restricting Eq. (26E)'s quadratic near-obstacle penalty to the approaching subset

$$
\mathcal{N}_+(q) \triangleq \left\{ (i,j)\in\mathcal{N} \;\middle|\; a_{ij}\dot{q}_{k-1} > -10^{-4} \;\;\text{or}\;\; a_{ij}(-g_0) > 0 \right\}
\tag{26N}
$$

preserves $H\succeq 0$ while eliminating artificial drag during tangential sliding or retreat.

### 2.3 MVT Degeneration Proof, Ellipsoidal Pruning Sufficiency & `quadprog`

1. **MVT Degeneration**: Exact 27-cell lookup requires $2^\ell v_0 \ge r_{\max}^{\mathrm{query}} \approx 0.136\text{ m}$ ($v_0=0.015\text{ m}$), forcing $\ell \ge 4$ (`0.24 m`). Thus 100% of proxies fall into Level 5 (`[0,0,0,0,N]`). A cache-resident C++ `NativeBallTree` returns identical candidate sets in **0.014–0.024 ms** (2–3× faster than 5-level MVT).
2. **Proposition 1 (Ellipsoidal Pruning Safety)**: For closest plane $H_k=\{x\mid \tilde{s}_{ik}^T x=d_k\}$, if a farther ellipsoid $\mathcal{E}_j$ satisfies $\tilde{s}_{ik}^T o_j - \sqrt{\tilde{s}_{ik}^T Q_j \tilde{s}_{ik}} \ge d_k$, then $\mathcal{E}_j\subset H_k^+$ is strictly separated by $\ge d_{\mathrm{safe}}$ from $\mathcal{B}_i(q^+)\subset H_k^-$. $\blacksquare$
3. **`quadprog`**: Goldfarb-Idnani dual active-set solving solves the 6-var QP to machine precision in **0.06 ms**, cutting `p99` from 53–60 ms to **2.1–5.6 ms**.

---

## 3. Target-Flow Derivation: Clearance-Weighted 3D Voxel Geodesic Flow (Eq. 17N)

Original Euclidean attraction $b^{\mathrm{orig}}(q)=\operatorname{clip}_{v_{\max}}(K(p_g-p_{\mathrm{ee}}))$ deadlocks at $\dot{q}^*=\mathbf{0}$ whenever $2\lambda J_{\mathrm{ee}}^T b^{\mathrm{orig}} = \sum_{k\in\mathcal{A}_{\mathrm{act}}}\nu_k a_k^T$ ($\nu_k\ge 0$). To eliminate workspace deadlocks without offline planners or state machines:
1. **Base-Excluded Occupancy**: $\mathcal{O}_{\mathrm{vox}} = \mathcal{O}_{\mathrm{env}} \cup \{p\mid \sqrt{p_x^2+p_y^2}<0.17,\; p_z<0.55\}$.
2. **Exact EDT & Soft Clearance Slowness**: $d_{\mathrm{edt}}(p)=\min_{o\in\mathcal{O}_{\mathrm{vox}}}\|p-o\|_2$, $c(p)=1+\alpha\exp(-\max(d_{\mathrm{edt}}-r_{\mathrm{hard}},0)/\sigma)$ ($r_{\mathrm{hard}}=1.6\text{ cm}, \alpha=3.5, \sigma=6\text{ cm}$), preserving narrow-passage connectivity while biasing paths onto the medial axis.
3. **Weighted Eikonal Fast Sweeping**: Solve $\|\nabla\Phi\|_2 = c(p), \Phi(p_g)=0$ via 26-neighbor vectorized Fast Sweeping (once per static map).
4. **$O(1)$ Tangent Lookup (Eq. 17N)**: Feed $b^{\mathrm{geo}}(q)=\operatorname{clip}_{v_{\max}}(K(p_{\mathrm{cmd}}-p_{\mathrm{ee}}))$ with lookahead $L_{\mathrm{look}}=0.10\text{ m}$ directly into Eq. (3.1).

**Proposition 2**: Because $c(u)\ge 1$ and $w_{uv}\ge h>0$, $\Phi$ has no non-goal local minima in connected free workspace corridors and smoothly reverts to exact $p_g$ within $L_{\mathrm{look}}$ for `< 1 mm` steady-state accuracy. $\blacksquare$

---

## 4. Native Tri-State Blind-Spot Defense for Causal Unknown Environments

1. **Tri-State Ray Carving**: Carve traversed depth rays (`UNKNOWN → FREE` up to $1.5h$ before hit; hit → `OCCUPIED`) and penalize `UNKNOWN` slowness by $3.5\times$.
2. **Distal-Only Frontier Caution-Crawl**: Index `FREE/UNKNOWN` frontier voxels $\mathcal{F}$ with `NativeBallTree` and cap only distal link approach at $\max(0.035, v_{\mathrm{brake}})$ (preventing shoulder freeze while limiting blind entry to `3.5 mm` per 10 Hz frame).
3. **Strictly-Nullspace Wrist Active-Look**: Project wrist-camera aiming through $N_{\mathrm{ee}}=I_6-J_{\mathrm{ee}}^+J_{\mathrm{ee}}$ via $f_{\mathrm{look}}(\dot{q})=w_{\mathrm{look}}\|(J_{\mathrm{rot}} N_{\mathrm{ee}})\dot{q}-\omega_{\mathrm{look}}\|_2^2$, sweeping the camera across frontiers with zero first-order EE interference.

---

## 5. Summary of All 6 Verified Experimental Suites

- **Frozen 109-Run Unseen Held-Out**: `Native-Geo` **81/109 (74.3%; 6 MBM scenes 81/90 = 90.0%)**, 0 collisions, `p50/p99 = 2.05 / 4.05 ms`, **+44/-0 vs `LiuQP-Ellipsoid` ($p=1.14\times10^{-13}$)**, beating `Sphere` (13.8%), `NEO` (8.3%), `Dither` (33.9%, 1 coll), `ModDS` (34.9%, 1 coll), and `RRT-Connect + LiuQP` (56.0%).
- **Full 320-Run 16-Scene Paired Suite**: `Native-Geo` **196/320 (61.2%; Tier-1 solvable 196/200 = 98.0%)**, 0 collisions, 0 audit fails, **+27/-0 vs `LiuQP-Ellipsoid` ($p=1.49\times10^{-8}$)**; negative ablation `Native-Unified` drops `drawer` 20→2/20 due to false retreat triggers.
- **4-Stage Compute & Broad-Phase**: Up to **2,640×** speedup (3,828.7 → 1.45 ms on 1,632 proxies); ellipsoidal pruning cuts active rows by **-27% to -36%** under identical OSQP; `NativeBallTree` queries in **0.014–0.024 ms** vs 5-level MVT (`0.044–0.071 ms`).
- **Sim-to-Real Stress (39 runs)**: **71.8% safe success, 0 collisions** under 20 ms delay + ±2 mm noise + 5% velocity noise.
- **Causal Unknown Environment (109 + 80 runs)**: 82%-visibility held-out maintains **81/109 (74.3%), 0 collisions**; 34%-visibility severe occlusion drops collisions from **30 → 19 (software-only) → 0 (+2 overhead side cameras)** with **53.8% strict success** and **`p99 = 6.07 ms`**.
- **Honest Failure Boundary (28/109)**: 9/28 are 6-DoF self-collision elbow branches (`min_self_clear = 5.0 mm`); 19/28 are extreme composite baffles (`unseen_L_chute`, `unseen_pillar_drawer`) where even `RRT-Connect + LiuQP` scores 0/19.
