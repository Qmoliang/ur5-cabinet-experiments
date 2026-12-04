# Native-Geo LiuQP: Hard Real-Time Reactive Manipulation in Narrow Cluttered Environments via Tight Ellipsoids, Braking Barriers, and Clearance-Weighted Voxel Geodesic Flows

**关键词 / Index Terms**：Reactive Motion Control, Quadratic Programming (QP), Collision Avoidance, Ellipsoidal Certificates, Geodesic Potential Fields, Active Perception, UR5e Manipulation

---

## 摘要 (Abstract)

基于速度级二次规划（QP）的反应式避障控制器（如 LiuQP 与 NEO）因计算轻量、闭环响应快，在受限空间机械臂操作中备受关注。然而，原版球体覆盖的 LiuQP 在极窄通道（20 cm 笼口、薄书架、窄抽屉）与非凸杂乱场景中存在两大原生失败模式：（1）**各向同性球证书过度保守**，吃掉窄缝余量，且一步欧拉线性化约束在加速度限幅下缺乏刹停保障、OSQP 在紧约束下出现 50–60 ms 尾延迟；（2）**欧氏直线末端吸引在非凸障碍前必然陷入一阶 KKT 局部平衡死锁**，局部随机扰动不仅难以逃逸，还会在窄缝中诱发碰撞。现有补救措施往往在 QP 外部堆叠耗时的离线逆运动学（IK）搜索或离散滑行状态机，使单次运行耗时激增 20×，本质上背离了反应式控制初衷。

本文提出 **`Native-Geo`**——一种完全驻留在 **20 ms 单步 6 维凸 QP 内部**的纯原生增强方案（无 C-space 关节规划器、无 RRT/IK、无离散状态机）：在**约束与求解端**，采用原生 C++ 球树（`NativeBallTree`，0.014–0.024 ms）配合紧致椭球覆盖与 LiuQP 分离超平面裁剪的椭球推广（削减 27%–36% 活跃行），推导了在 1D 离散零阶保持（ZOH）加速度限幅下保证递推可行性的**原生制动速度屏障**与**单侧近障阻尼**，并以 Goldfarb-Idnani 精确积极集法（`quadprog`）消除 OSQP 尾延迟；在**目标端**，在 2 cm 三维体素网格上构建带基座排除与指数软间隙惩罚的**加权 Eikonal 测地流场（`ClearanceVoxelFlow`）**，以 $O(1)$ 查表替换欧氏直线吸引；在**在线未知环境**中，进一步提出基于三态体素光线雕刻、仅远端连杆前沿限速爬行与阻尼零空间（$N_{\mathrm{ee}}$）腕部相机主动扫视的盲区防护机制。

在 UR5e（MuJoCo）上的严苛审计评测（`< 1 mm` 保持 1.0 s、零穿透、精确环境间隙 `>= 6 mm`、自碰撞 `>= 5 mm`、`<= 10 rad/s²`）表明：在从未调参的 **109 组冻结未见基准**上，`Native-Geo` 严格成功率达 **74.3%**（在 6 个 MotionBenchMaker 窄通道场景上达 **90.0%**），显著优于原版 `LiuQP-Sphere`（13.8%）、`NEO`（8.3%）、`LiuQP-Ellipsoid`（33.9%，配对 McNemar **+44 胜 / 0 负，$p=1.14\times10^{-13}$**）、随机扰动（33.9%，1 碰撞）与解析绕流 `Mod-DS`（34.9%，1 碰撞），且全过程 **0 碰撞**、`p50/p99 = 2.05 / 4.05 ms`；在原有 16 场景 320 组配对实验上实现 **+27 胜 / 0 负**（集中在 `drawer` 与 `wall2_topm10` 两场景，工作空间可解 10 场景达 **98.0%**）；在纯仿真 ±2 mm 感知噪声与 20 ms 延迟压测下维持 **0 碰撞**（最差间隙 `4.47 mm`，低于 `6 mm` 标称余量）；在重度遮挡未知环境中配合 **+2 台高侧视角相机**将盲区碰撞从 **30 次降至 0 次**（`p99 = 6.07 ms`）。

---

## I. 引言 (Introduction)

在工业料箱抓取、多层货架存取与受限柜体操作中，6 自由度机械臂需要在厘米级净空下高速、安全地到达目标位姿。全局采样运动规划（如 RRT-Connect、PRM）虽具备概率完备性，但在高杂乱窄通道中规划耗时波动大，且难以在 50 Hz 闭环内响应在线感知变化。相对地，以 **LiuQP** [1] 与 **NEO** [2] 为代表的单步速度级反应式二次规划（Reactive Velocity-QP）每 20 ms 仅求解一个 6 维凸 QP，天然适合高频闭环执行。

然而，在严格的物理与运动学审计标准下，原版 LiuQP 在真实窄通道与非凸障碍场景中频繁失效。通过系统化消融与遥测诊断，我们将其归结为**两大原生失败模式**以及一个**在线部署瓶颈**：
1. **失败模式 1（几何过保守 + 动力学制动失配 + 求解尾延迟）**：原版球体覆盖对薄板、货架隔板与抽屉边沿产生高达十余毫米的各向同性外鼓，直接封死物理可通的窄缝；同时，一步欧拉避障线性化 $a_{ij}\dot{q} \le h_{ij}/\Delta t$ 忽视了关节硬加速度限幅（$10\text{ rad/s}^2$），在近障高速逼近时存在刹停过冲风险；而一阶 ADMM 求解器 OSQP 在多条近平行约束下易触发千次迭代，导致 `p99` 单步延迟飙升至 **53–60 ms**，破坏 20 ms 硬实时性。
2. **失败模式 2（直线吸引导致的 KKT 局部平衡死锁）**：即便换用紧致椭球恢复了窄通道几何，原版欧氏直线牵引 $b(q)=K(p_g-p_{\mathrm{ee}})$ 仍会在隔板、深箱壁与高墙前落入活跃约束法向锥，形成 $\dot{q}^*=\mathbf{0}$ 的一阶 KKT 死锁。实验表明，局部随机扰动（Dither）无法跳出凹面吸引域，反而在窄抽屉中破坏通行（9/20 → 0/20）并引发碰撞。
3. **在线未知环境的盲区穿刺陷阱**：当环境未知、仅靠 10 Hz 深度相机增量建图时，若将未观测空间乐观视为自由空间，任何具备绕障能力的引导流都会主动将机械臂引入相机尚未扫描到的背面盲区，引发严重碰撞。

以往工程补救常在 QP 外部叠加离线目标逆解（Goal-IK）搜索与带记忆的贴墙滑行状态机，但这不仅使单次运行耗时激增 20×，更使控制器退化为“外部慢速规划器 + 底层防撞滤波器”，违背了纯反应式控制的初衷。本文坚守**“删掉 20 ms QP 机械臂一步都不能动”**的纯原生原则，做出以下 **4 项核心贡献**：

1. **硬实时与动力学安全的原生约束体系**：在统一 6 维凸 QP 框架下，结合原生 C++ 球树宽相（`NativeBallTree`，0.014–0.024 ms）、LiuQP 分离超平面裁剪的椭球支撑函数推广（削减 27%–36% 活跃行），推导了**离散 ZOH 加速度感知制动屏障**与**单侧近障阻尼**，并引入 Goldfarb-Idnani 精确积极集求解器（`quadprog`），将端到端 `p99` 从 53–60 ms 压至 **2.1–5.6 ms**，实现全基准零碰撞与零安全余量违规。
2. **零状态机的间隙加权 3D 体素测地流（`Native-Geo`）**：构建带机械臂底座排除与指数软间隙慢度场的加权 Eikonal 测地场，以 $O(1)$ 查表直接替换原版直线吸引项。证明其在连通自由工作空间内无非目标极小值，在 6 个未见 MotionBenchMaker 窄通道基准上达到 **90.0%** 严格成功率（相对原版椭球 **+44 胜 / 0 负，$p=1.14\times10^{-13}$**）。
3. **宽相索引真相与诚实边界定量剖析**：首次定量揭示均匀代理切分下 5 层多级体素表（MVT）100% 退化至第 5 层且查询慢于紧凑 C++ 球树；并通过失败遥测精准划出 3D 反应式末端流与 6-DoF 整臂自碰撞构型分支之间的理论边界。
4. **未知环境视觉盲区的原生三态防护**：在同一体素网格上实现三态光线雕刻（`UNKNOWN/FREE/OCCUPIED`）、仅远端连杆前沿限速爬行与严格零空间腕部相机主动扫视，在 80 组重度遮挡未知环境测试中将盲区碰撞从 **30 次彻底降至 0 次**（`p99 = 6.07 ms`）。

![Fig. 1: Pure Native 20 ms Reactive LiuQP Architecture](figures/fig1_architecture.png)
*图 1：`Native-Geo` 纯原生 20 ms 反应式控制架构。宽相采用 L1 缓存友好的原生 C++ 球树（0.02 ms），窄相沿用紧致椭球与分离超平面裁剪，约束端植入离散 ZOH 制动屏障与单侧近障阻尼，目标端由 2 cm 三维体素网格提供间隙加权测地流 $b^{\mathrm{geo}}(q)$ 与零空间腕部主动扫视，最终由 `quadprog` 在 0.06 ms 内精确求解 6 维凸 QP。*

---

## II. 相关工作 (Related Work)

**A. 反应式避障 QP 与控制障碍函数（CBF-QP）**：
LiuQP [1] 与 NEO [2] 通过一阶运动学速度线性化将全身球体避障嵌入单步 QP，实现高频闭环控制；控制障碍函数（CBF-QP）[3] 为连续时间前向不变性提供了李雅普诺夫式理论框架，但在离散周期 $\Delta t = 20\text{ ms}$ 与硬加速度限幅下，高相对阶（HOCBF）调参敏感。相比外置备份校验安全滤波器 [4]，本文直接在速度约束右端解析引入离散 ZOH 刹停边界，零额外状态机与滚动时域开销。

**B. 凸几何代理、宽相检索与冗余约束裁剪**：
球体近似因距离计算解析而被广泛采用，但在窄缝中过度保守。将障碍物替换为紧致椭球 [5] 可显著恢复可通行空间，但需配合高效宽相与窄相裁剪。多级体素表（MVT）[6] 在多尺度动态点云上具有优势，而本文实测表明，在均匀细切分代理（$\le 7.5\text{ cm}$）下，紧凑 C++ 球树（BVH/Ball Tree）的静态查询速度优于退化的 5 层 MVT。在窄相中，本文严格延续原版 LiuQP 的最近分离超平面剔除机制，通过椭球支撑函数闭式解将其推广至各向异性椭球（区别于 C-space 零阶采样凸区域扩张算法 IRIS-ZO [7]）。

**C. 局部极小值逃逸与无碰流场**：
解析调制动力学系统（Mod-DS）[8] 依据局部最近障碍法向旋转速度矢量，但缺乏全局拓扑视野，在深箱与多层薄书架中易陷入振荡或卡死。本文采用工作空间三维加权 Eikonal 测地势场 [9]，兼顾窄通道连通性与走廊中轴线间隙偏置，直接驱动单步 QP。

**D. 未知环境三态建图与主动感知**：
OctoMap [10] 等三态占据网格显式区分自由、占据与未知体素。与乐观规划不同，保守安全探索要求禁止高速冲入未观测前沿 [11]。本文将前沿限速严格限制在远端连杆（避免冻结相机盲区内的肩部），并在末端雅可比零空间内驱动腕部相机主动扫视前沿，在 20 ms 反应式循环内实现安全与活性的平衡。

---

## III. 问题定义与预备知识 (Problem Formulation)

本文严格沿用第二章椭球型 LiuQP 的符号体系。考虑 $n = 6$ 自由度 UR5e 机械臂，关节角 $q\in\mathbb{R}^6$，控制周期 $\Delta t = 0.02\text{ s}$，离散状态演化为 $q_{k+1} = q_k + \Delta t\dot{q}_k$。机械臂本体由 65 个闭球证书 $\mathcal{B}_i(q) = B(p_i(q), r_i)$ 包覆，其球心点雅可比为 $J_{p,i}(q)\in\mathbb{R}^{3\times 6}$；静态或在线观测环境由紧致椭球集合 $\{\mathcal{E}_j = E(o_j, Q_j)\}$ 覆盖，其中 $Q_j\succ 0$，沿任意单位方向 $s\in\mathbb{S}^2$ 的支持半径为 $\rho_{Q_j}(s) = \sqrt{s^T Q_j s}$。

令 $\tilde{s}_{ij}\in\mathbb{S}^2$ 为从第 $i$ 个机器人球指向第 $j$ 个障碍椭球的精确分离单位法向，$a_{ij} \triangleq \tilde{s}_{ij}^T J_{p,i}(q)$，$c_{ij} = \|x_{ij}^* - p_i\|_2 - r_i$ 为真实表面间隙，$h_{ij} = c_{ij} - d_{\mathrm{safe}}$ 为扣除控制安全余量后的净空。原版椭球型 LiuQP（式 E-I4）每步求解：

$$
\begin{aligned}
\min_{\dot{q}\in\mathbb{R}^6}\quad & \|\dot{q}\|_2^2 + \lambda\|J_{\mathrm{ee}}(q)\dot{q} - b(q)\|_2^2 + \sum_{(i,j)\in\mathcal{N}} \mu_{ij}\|a_{ij}\dot{q}\|_2^2, \\
\mathrm{s.t.}\quad & \dot{q}_{\min}(q) \le \dot{q} \le \dot{q}_{\max}(q), \qquad |\dot{q} - \dot{q}_{k-1}| \le a_{\max}\Delta t\cdot\mathbf{1}_6, \\
& a_{ij}\dot{q} \le \frac{h_{ij}}{\Delta t},\quad \forall(i,j)\in\mathcal{S}^E, \qquad a_{ij}\dot{q} \le \gamma_{ij}<0,\quad \forall(i,j)\in\mathcal{C}.
\end{aligned}
\tag{1}
$$

**严苛审计成功判定**：一次运行记为严格成功（Strict Success），当且仅当同时满足：（i）末端位置误差 $\|p_g - p_{\mathrm{ee}}\|_2 < 1\text{ mm}$ 连续保持 50 周期（1.0 s）；（ii）全过程 MuJoCo 接触零穿透（`dist >= -1e-8`）；（iii）相对**真实场景盒体**的精确最小环境间隙 $\ge 6\text{ mm}$、精确最小自碰撞间隙 $\ge 5\text{ mm}$；（iv）关节速度 $\le [1,1,1,1.4,1.4,1.4]\text{ rad/s}$、加速度 $\le 10\text{ rad/s}^2$。

---

## IV. 方法论：Native-Geo 纯原生增强框架 (Methodology)

### A. 宽相检索与 LiuQP 分离超平面裁剪的椭球推广

**1) 宽相索引选择与 MVT 退化分析**：在多级体素表（MVT，基尺度 $v_0=0.015\text{ m}$）中，为保证每层固定 27 格查询不漏检，代理存放层级 $\ell$ 必须满足 $2^\ell v_0 \ge r_{\max}^{\mathrm{query}} = \max_i r_i + d_{\mathrm{near}} + d_{\mathrm{safe}} \approx 0.136\text{ m}$，解得最小层级 $\ell = 4$（第 5 层 `0.24 m`）。在均匀切分代理（`MAX_CELL_SPAN = 0.075 m`）下，100% 代理落入第 5 层，前 4 层全空。实测表明，采用紧凑扁平的原生 C++ 球树（`NativeBallTree`）可输出与 MVT 逐比特相同的候选集，且 65 球批查询仅需 **0.014–0.024 ms**（快于 5 层 MVT 2–3×）。因此主系统选用原生 C++ 球树作为宽相。

**2) 椭球分离超平面支配裁剪**：对每个机器人球 $\mathcal{B}_i(q)$，将宽相候选椭球按表面距离由近到远排序。对当前最近椭球 $\mathcal{E}_k$ 求精确分离超平面 $H_k = \{x\mid \tilde{s}_{ik}^T x = d_k\}$ 后，利用椭球最小支撑函数闭式解检查所有更远候选 $\mathcal{E}_j$：

$$
h_{\mathcal{E}_j}(\tilde{s}_{ik}) \triangleq \min_{x\in\mathcal{E}_j}\tilde{s}_{ik}^T x = \tilde{s}_{ik}^T o_j - \sqrt{\tilde{s}_{ik}^T Q_j \tilde{s}_{ik}}.
\tag{2}
$$

**命题 1（裁剪安全充分性）**：若 $h_{\mathcal{E}_j}(\tilde{s}_{ik}) \ge d_k$，则删除 $\mathcal{E}_j$ 对应的 QP 约束行不损失碰撞安全性。

*证明*：由 $h_{\mathcal{E}_j}(\tilde{s}_{ik}) \ge d_k$ 得 $\mathcal{E}_j \subset H_k^+ = \{x\mid \tilde{s}_{ik}^T x \ge d_k\}$。保留的 $H_k$ 约束保证下一拍球体 $\mathcal{B}_i(q^+)\subset H_k^- = \{x\mid \tilde{s}_{ik}^T x \le d_k - d_{\mathrm{safe}}\}$。两互补半空间相距至少 $d_{\mathrm{safe}}$，故 $\operatorname{dist}(\mathcal{B}_i(q^+), \mathcal{E}_j)\ge d_{\mathrm{safe}}$ 自动满足。$\blacksquare$

### B. 离散 ZOH 制动屏障、单侧近障阻尼与 `quadprog` 精确求解

**1) 离散 ZOH 制动速度屏障（`BrakingRowRule`）**：式（1）中一步欧拉上界 $h_{ij}/\Delta t$ 在硬加速度限幅 $a_{\max}=10\text{ rad/s}^2$ 下会导致下一拍刹停过冲。定义沿法向 $\tilde{s}_{ij}$ 的保守有效减速度 $a_{\mathrm{eff},ij} = \eta a_{\max}\max(\|a_{ij}\|_2, 0.15)$（$\eta=0.35$；代码中额外保留 `0.25 m/s²` 防护地板，但在 $a_{\max}=10$ 下右侧恒 $\ge 0.525$ 不会触底）。在离散零阶保持下，本周期以法向速度 $v>0$ 前进 $\Delta t$ 后全力匀减速至零的总位移为 $D_{\mathrm{stop}}(v) = v\Delta t + \frac{v^2}{2a_{\mathrm{eff},ij}}$。令 $D_{\mathrm{stop}}(v)\le h_{ij}$ 并解一元二次方程唯一正根（对任意 $h_{ij}>0$ 恒有 $v_{\mathrm{brake}} < h_{ij}/\Delta t$，无需额外取 $\min$），得到替换式（1）右端的**原生制动屏障（式 23N）**：

$$
a_{ij}\dot{q} \le b_{ij}^{\mathrm{brake}} \triangleq
\begin{cases}
-a_{\mathrm{eff},ij}\Delta t + \sqrt{(a_{\mathrm{eff},ij}\Delta t)^2 + 2 a_{\mathrm{eff},ij} h_{ij}}, & h_{ij} > 0, \\[8pt]
\dfrac{h_{ij}}{\Delta t}, & h_{ij} \le 0.
\end{cases}
\tag{3}
$$

式（3）同步施加于全部环境椭球行与自碰撞行，不增加任何决策变量。在 1D 离散法向模型下，式（3）保证了**递推可行性（Recursive Feasibility）**：只要当前步满足 $v_k \le v_{\mathrm{brake}}(h_k)$，下一拍必存在合法减速动作 $v_{k+1}=\max(0, v_k-a_{\mathrm{eff}}\Delta t) < v_{\mathrm{brake}}(h_{k+1})$，从根源消除刹停过冲。

**2) 单侧近障阻尼**：将式（1）对称 NEAR 惩罚集合收窄为单侧逼近活跃集：

$$
\mathcal{N}_+(q) = \left\{(i,j)\in\mathcal{N} \;\middle|\; a_{ij}\dot{q}_{k-1} > -10^{-4} \;\text{或}\; a_{ij}(-g_0) > 0\right\},
\tag{4}
$$

仅阻尼逼近障碍物的法向分量，消除对主动撤离运动的误惩罚（纯切向滑行本就不受法向项 $a_{ij}\dot{q}$ 惩罚）。

**3) Goldfarb-Idnani 精确积极集求解**：针对裁剪后仅 6 维变量、20–60 行不等式的严格凸 QP，采用 `quadprog` 替代一阶 ADMM（OSQP），在有限步内求得机器精度解（纯求解 **0.06 ms**，仅在极端数值不可行时回退 OSQP），彻底根治 OSQP 的 `53–60 ms` 尾延迟。

![Fig. 4: ZOH Braking Curve and 2D ClearanceVoxelFlow Streamlines](figures/fig4_braking_and_flow.png)
*图 2（对应 `fig4`）：核心机理可视化。（a）式（3）离散 ZOH 制动曲线相比原版一步欧拉 $h/\Delta t$ 消除了红色刹停过冲危险区；（b）`wall2_topm10` 实景 X-Z 剖面上的 `ClearanceVoxelFlow` 测地等高线与矢量流，黄色中轴线主动抬高越过墙沿，而红色直线吸引正面撞墙陷入 KKT 死锁。*

### C. 间隙加权 3D 体素测地流（`ClearanceVoxelFlow`）

当障碍物阻隔 $p_{\mathrm{ee}}$ 与 $p_g$ 时，原版直线牵引满足一阶 KKT 驻点条件 $2\lambda J_{\mathrm{ee}}^T b^{\mathrm{orig}} = \sum_{k\in\mathcal{A}_{\mathrm{act}}}\nu_k a_k^T$（$\nu_k\ge 0$），陷入 $\dot{q}^*=\mathbf{0}$ 死锁。我们在分辨率 $h=0.02\text{ m}$ 的 3D 体素网格 $\mathcal{G}$ 上构造全局引导场：
1. **底座排除占据集**：$\mathcal{O}_{\mathrm{vox}} = \mathcal{O}_{\mathrm{env}} \cup \{p\in\mathcal{G}\mid \sqrt{p_x^2+p_y^2}<0.17,\; p_z<0.55\}$，防止流线穿心经过机械臂自身肩座；
2. **精确 EDT 与指数软慢度场**：计算 $d_{\mathrm{edt}}(p)=\min_{o\in\mathcal{O}_{\mathrm{vox}}}\|p-o\|_2$，设极小硬膨胀 $r_{\mathrm{hard}}=0.016\text{ m}$ 与指数软间隙代价（$\alpha=3.5, \sigma=0.06\text{ m}$）：
   $$
   c(p) = 1 + \alpha\exp\!\left(-\frac{\max(d_{\mathrm{edt}}(p)-r_{\mathrm{hard}},0)}{\sigma}\right),\quad d_{\mathrm{edt}}(p)\ge r_{\mathrm{hard}},
   \tag{5}
   $$
   既保证 20 cm 窄笼/抽屉拓扑不断开，又在开阔区与墙沿自动向高间隙中轴线偏置；
3. **加权 Eikonal 方程与 $O(1)$ 前瞻查表**：通过 26 邻域向量化 Fast Sweeping 求解 $\|\nabla\Phi(p)\|_2 = c(p),\; \Phi(p_g)=0$。每 20 ms 查表取负梯度单位向量 $\hat{u}(p_{\mathrm{ee}})=-\nabla\Phi/\|\nabla\Phi\|_2$，构造前瞻速度替换式（1）中的 $b(q)$：
   $$
   b^{\mathrm{geo}}(q) = \operatorname{clip}_{v_{\max}}\!\Big(K\big(p_{\mathrm{cmd}}(p_{\mathrm{ee}}) - p_{\mathrm{ee}}\big)\Big),\quad
   p_{\mathrm{cmd}} = \begin{cases} p_g, & \|p_g-p_{\mathrm{ee}}\|\le L_{\mathrm{look}}, \\ p_{\mathrm{ee}}+L_{\mathrm{look}}\hat{u}(p_{\mathrm{ee}}), & \text{otherwise}. \end{cases}
   \tag{6}
   $$

**命题 2（工作空间无虚假极小值）**：在连通自由网格上，因 $c(u)\ge 1$ 且边权 $w_{uv}\ge h > 0$，任意可达非目标格点 $u\neq u_g$ 必存在邻居 $v^*$ 满足 $\Phi(v^*)<\Phi(u)$，故 $\Phi$ 在自由工作空间内严格无非目标局部极小值；且进入 $L_{\mathrm{look}}=0.10\text{ m}$ 邻域后平滑退化回精确 $p_g$，保障 `< 1 mm` 稳态精度。$\blacksquare$

### D. 在线未知环境的原生三态盲区防护

在 10 Hz 深度相机因果未知建图下，我们在同一 3D 体素网格上维护三态标签 $s(u)\in\{\mathrm{UNKNOWN}, \mathrm{FREE}, \mathrm{OCCUPIED}\}$：沿每条深度射线将命中点前 $1.5h$ 内的未知格雕刻为 $\mathrm{FREE}$，并对未知格施加慢度惩罚 $c_{\mathrm{tri}}(u) = 3.5\,c(u)$。提取 6-邻接于 $\mathrm{FREE}$ 的未知前沿集 $\mathcal{F}$，用 `NativeBallTree` 索引后，**仅对远端连杆**施加谨慎爬行上限 $\tilde{s}_{if}^T J_{p,i}\dot{q} \le \max(0.035,\; v_{\mathrm{brake}})$（避免冻死相机盲区内的肩部）；同时在阻尼伪逆近似零空间 $N_{\mathrm{ee}} = I_6 - J_{\mathrm{ee}}^+ J_{\mathrm{ee}}$ 中加入带防 180° 翻转保护的腕部相机主动扫视项 $f_{\mathrm{look}}(\dot{q}) = w_{\mathrm{look}}\|(J_{\mathrm{rot}} N_{\mathrm{ee}})\dot{q} - \omega_{\mathrm{look}}\|_2^2$（因阻尼项 $\epsilon_J > 0$，一阶末端残留耦合上界为 $\|J_{\mathrm{ee}} N_{\mathrm{ee}}\|_2 \le \sqrt{\epsilon_J}/2$，在非奇异区可忽略），在不显著干扰末端跟踪的前提下边走边扫开未知前沿。

---

## V. 实验评估 (Experimental Evaluation)

### A. 冻结未见 Held-Out 基准（8 场景 = 109 组 RRT 验证有解起点）

为彻底杜绝过拟合，我们新建并冻结了 8 个未见场景（6 个 MotionBenchMaker 风格窄通道场景共 90 runs + 2 个极端复合边界场景 `unseen_L_chute` 与 `unseen_pillar_drawer` 共 19 runs），所有方法零调参盲测：

| 方法 | 严格成功 (n=109) | 95% Wilson CI | **6 个 MBM 场景 (n=90)** | 碰撞 | 中位到达 | Step p50 / p99 | 相对 `LiuQP-Ellip` McNemar |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `NEO-Ellipsoid` | 9/109 (8.3%) | [4.4, 15.0]% | 9/90 (10.0%) | 0 | 5.12 s | 1.56 / 2.77 ms | — |
| `LiuQP-Sphere` | 15/109 (13.8%) | [8.5, 21.5]% | 15/90 (16.7%) | 0 | 20.24 s | 2.80 / 60.06 ms | — |
| `LiuQP-Ellipsoid` | 37/109 (33.9%) | [25.7, 43.2]% | 37/90 (41.1%) | 0 | 11.28 s | 2.66 / 55.68 ms | vs Sphere: **+23/-1** ($p=2.98\times10^{-6}$) |
| `Ellip + Dither` | 37/109 (33.9%) | [25.7, 43.2]% | 37/90 (41.1%) | **1** | 12.62 s | 2.22 / 5.35 ms | +0/-0 ($p=1.00$) |
| `Ellip + ModDS` | 38/109 (34.9%) | [26.6, 44.2]% | 38/90 (42.2%) | **1** | 10.78 s | 2.36 / 5.79 ms | +1/-0 ($p=1.00$) |
| `RRT-Connect + LiuQP` | 61/109 (56.0%) | [46.6, 64.9]% | 61/90 (67.8%) | 0 | — | — | `Native-Geo` 胜 **+26/-6** ($p=5.35\times10^{-4}$) |
| `Native-Unified` (消融) | 76/109 (69.7%) | [60.5, 77.6]% | 76/90 (84.4%) | 0 | 11.56 s | 2.08 / 4.39 ms | +44/-5 ($p=7.60\times10^{-9}$) |
| **`Native-Geo (Ours)`** | **81/109 (74.3%)** | **[65.4, 81.6]%** | **81/90 (90.0%)** | **0** | **11.94 s** | **2.05 / 4.05 ms** | **+44/-0 ($p=1.14\times10^{-13}$)** |

![Fig. 2: Frozen Unseen Held-Out Benchmark Comparison](figures/fig2_heldout_comparison.png)
*图 3（对应 `fig2`）：109 组冻结未见基准对比。（a）`Native-Geo` 在全基准达 74.3%、6 个 MBM 窄通道场景达 90.0%，且 0 碰撞；（b）逐场景热力图显示随机扰动与 Mod-DS 在薄书架与深箱上几乎失效，而 `Native-Geo` 在 6 个 MBM 场景上全面领先。*

### B. 原有 16 场景全量配对实验（16 场景 × 20 起点 = 320 runs）

将 16 个场景按物理拓扑划分为 **Tier-1（10 个工作空间可解场景，200 runs）** 与 **Tier-2（6 个纯 6-DoF 整臂构型同伦陷阱，120 runs）**：

| 方法 | 全量严格成功 (n=320) | **Tier-1 可解场景 (n=200)** | 违规/碰撞 | Step p50 / p99 | 相对 `LiuQP-Ellip` McNemar |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `LiuQP-Sphere` | 115/320 (35.9%) | 115/200 (57.5%) | 5 / 0 | 2.33 / 59.94 ms | — |
| `LiuQP-Ellipsoid` | 169/320 (52.8%) | 169/200 (84.5%) | 0 / 0 | 2.41 / 52.69 ms | vs Sphere: **+69/-15** ($p=1.94\times10^{-9}$) |
| `NEO-Ellipsoid` | 172/320 (53.8%) | 152/200 (76.0%) | 10 / 0 | 2.83 / 8.19 ms | — |
| `Ellip + Dither` | 176/320 (55.0%) | 160/200 (80.0%) | 0 / 0 | 1.88 / 4.85 ms | +16/-9 ($p=0.23$, `drawer` 9→0) |
| `Ellip + ModDS` | 177/320 (55.3%) | 177/200 (88.5%) | 0 / 0 | 1.97 / 6.96 ms | +8/-0 ($p=7.81\times10^{-3}$) |
| **`Native-Geo (Ours)`** | **196/320 (61.2%)** | **196/200 (98.0%)** | **0 / 0** | **1.73 / 5.56 ms** | **+27/-0 ($p=1.49\times10^{-8}$)** |
| `Native-Unified` (消融) | 198/320 (61.9%) | 178/200 (89.0%) | 0 / 0 | 1.84 / 5.56 ms | +38/-9 (`drawer` 20→2, `bins_t0` 0→20) |

![Fig. 3: Full 320-Run 16-Scene Paired Benchmark](figures/fig3_full320_ablation.png)
*图 4（对应 `fig3`）：320 组全量配对实验。（a）`Native-Geo` 在工作空间可解 10 场景上达到 98.0%（相对原版椭球 `+27/-0`，集中在 `drawer` 9→20 与 `wall2_topm10` 0→16 两场景，因同场景 20 起点相关，单看 320 组 $p$ 值偏乐观）；（b）`Native-Geo` 与 `Native-Unified` 在 320 组上总体持平（+19/-21, $p=0.87$），但后者在 `drawer` 上从 20/20 崩跌至 2/20，且在未见 109 组上落后（69.7% vs 74.3%）。*

### C. 计算延迟 4 级消融与宽相真对手（球树 vs MVT）对比

如图 5 所示，在 1,632 代理（106,080 原始配对）的 `iris_4shelves_t0` 上，4 级加速将单步中位延迟从 **3,828.7 ms 降至 1.45 ms（2,640× 加速，`p99 = 2.20 ms`）**；在同为 OSQP 的受控对比下，椭球分离超平面裁剪单独把 `cage` 的活跃约束行从 **65.5 削至 42.0（-36%）**、`iris_bins_t0` 从 **16.5 削至 12.0（-27%）**；`quadprog` 将纯 QP 求解再压 3.5× 至 **0.064 ms**。在宽相微基准中，原生 C++ 球树（0.014–0.024 ms）全面快于退化的 5 层 MVT（0.044–0.071 ms）与单层去空层体素哈希（0.041–0.052 ms）。

![Fig. 5: 4-Stage Compute Ablation and Real Broad-Phase Comparison](figures/fig5_compute_and_broadphase.png)
*图 5（对应 `fig5`）：（a）4 级逐项计算消融（对数坐标，最高 2,640× 加速，远低于 20 ms 虚线）；（b）宽相真对手实测，揭示 5 层 MVT 在均匀代理下退化为 `[0,0,0,0,N]`，原生 C++ 球树在全部 5 个场景查询最快。*

### D. 纯仿真延迟与噪声压测与因果未知环境盲区修复

如图 6(b) 所示，在 39 组纯仿真未见场景压测中，注入 **20 ms 执行器延迟 + ±2 mm 障碍噪声 + 5% 速度噪声**后，`Native-Geo` 仍保持 **71.8% 安全成功率与 0 碰撞**（需如实说明：最差真实间隙 `4.47 mm` 已低于 `6.0 mm` 标称控制安全余量，且本项仅限仿真扰动验证，非真机 Sim-to-Real 实验）。

在 10 Hz 因果未知环境测试中：
- 覆盖率良好（82%）的 109 组未见基准上，未知 `Native-Geo` 保持 **81/109（74.3%，MBM 90.0%）与 0 碰撞**（`p99 = 3.90 ms`），远胜未知 `Sphere`（14.7%，2 碰撞）与 `Ellipsoid`（33.0%，2 碰撞）。
- 严重遮挡（34% 观测率）的 80 组场景上（图 6(a)），无防护乐观 `Native-Geo` 因绕墙直冲盲区导致 **30 次碰撞**；纯软件三态光线雕刻 + 远端爬行 + 阻尼零空间主动扫视将 `cabinet_exit`、`drawer`、`4shelves` 碰撞全部清零，但在 `cage_gap240mm` 上新引入 5 次碰撞（总碰撞 `30 → 19`，且 `p99 = 68.98 ms` 超时）；再补足 **+2 台高侧俯视固定相机**消除高墙背面物理盲区后，实现 **80/80 零碰撞、53.8% 严格成功、`p99 = 6.07 ms`**。

![Fig. 6: Blind-Spot Resolution and Sim-to-Real Stress Test](figures/fig6_blindspot_and_stress.png)
*图 6（对应 `fig6`）：（a）80 组重度遮挡未知环境盲区 6 级消融，碰撞从 30 → 19 → 0，同时展示硬冻结前沿（0/80）的反面教训；（b）39 组噪声与延迟压测全程 0 碰撞。*

---

## VI. 失效边界与局限性 (Failure Taxonomy & Limitations)

未见基准 28/109 例失败中 **0 碰撞、0 求解超时**，遥测精准归因于两类物理边界：
1. **6-DoF 整臂自碰撞构型分支死锁（9/28 例）**：分布于 `mbm_box_deep`（6 例，`min_env_clear = 20.9 mm` 但 `min_self_clear = 5.0 mm` 顶死）、`mbm_shelf_thin_mid`（2 例）与 `mbm_shelf_thin_post`（1 例）。由于 3D 末端流无法跨越 6-DoF 关节空间翻转肘部（全局 RRT-Connect 解开其中 6/9），这构成了单步工作空间反应式控制的理论上限。
2. **极端复合狭缝的姿态耦合与代理残余包络（19/28 例）**：`unseen_L_chute` 与 `unseen_pillar_drawer` 上连全局 `RRT-Connect + LiuQP` 亦为 0/19（3 例停在 10.8 mm 处，`min_proxy_clear = 0.0 mm` 而 `min_env_clear = 8.2 mm`），反映 7.5 cm 切分下约 1.2–2.2 mm 的椭球残余外凸与 L 槽腕部姿态耦合。
3. **工程实现局限**：`ClearanceVoxelFlow` 当前以 Python/NumPy 实现，静态场景仅启动算一次无感，但在线 10 Hz 动态重算单次需 ~333 ms；后续将 20 行 Fast Sweeping 移植至 C++ 即可压至 `< 10 ms`，同时未来工作将在真机 UR5e 上结合粗全局构型提示开展硬件验证。

---

## VII. 结论 (Conclusion)

本文彻底摒弃了偏离初衷的慢速离线外挂，提出了完全运行于 20 ms 单步 6 维凸 QP 内的纯原生反应式控制器 **`Native-Geo`**。通过将原生 C++ 球树宽相、椭球分离超平面裁剪、离散 ZOH 制动屏障、单侧近障阻尼、`quadprog` 精确求解、间隙加权 3D 体素测地流以及三态体素盲区防护有机统一，系统在冻结未见 MotionBenchMaker 窄通道基准上达到 **90.0%** 严格成功率（全基准 74.3%，相对原版椭球 +44 胜 / 0 负，$p=1.14\times10^{-13}$）、全实验 **0 碰撞**与 **2.1–6.1 ms** 硬实时性能，并清晰界定了纯反应式控制与全局规划的能力边界。

---

## 参考文献 (References)

[1] C. Liu, M. Tomizuka, "Control in a safe set: Addressing safety in human-robot interactions," *ASME DSCC*, 2014; and velocity-level reactive QP collision avoidance (LiuQP).  
[2] J. Haviland and P. Corke, "NEO: A novel expeditious optimisation algorithm for reactive motion control of manipulators," *IEEE Robotics and Automation Letters (RA-L)*, vol. 6, no. 2, pp. 1043–1050, 2021.  
[3] A. D. Ames et al., "Control barrier functions: Theory and applications," *European Control Conference (ECC)*, pp. 3420–3431, 2019.  
[4] K. P. Wabersich and M. N. Zeilinger, "A predictive safety filter for learning-based control of constrained nonlinear dynamical systems," *Automatica*, vol. 129, 2021.  
[5] A. Rimon and S. P. Boyd, "Obstacle collision detection using best ellipsoid fit," *Journal of Intelligent and Robotic Systems*, vol. 18, pp. 105–126, 1997.  
[6] Voxel-based Collision Checking (VCC): Multilevel Voxel Table broad-phase spatial indexing for robotic manipulators.  
[7] P. Werner, A. Amice, T. Marcucci, D. Rus, and R. Tedrake, "Approximating robot configuration spaces with few convex sets using clique covers of visibility graphs (IRIS-ZO)," *IEEE ICRA*, 2024.  
[8] S. M. Khansari-Zadeh and A. Billard, "A dynamical system approach to realtime obstacle avoidance," *Autonomous Robots*, vol. 32, pp. 433–454, 2012.  
[9] H. Zhao, "A fast sweeping method for Eikonal equations," *Mathematics of Computation*, vol. 74, no. 250, pp. 603–627, 2005.  
[10] A. Hornung et al., "OctoMap: An efficient probabilistic 3D mapping framework based on octrees," *Autonomous Robots*, vol. 34, pp. 189–206, 2013.  
[11] C. Chamzas et al., "MotionBenchMaker: A tool to generate and benchmark motion planning datasets," *IEEE RA-L*, vol. 7, no. 2, pp. 882–889, 2022.  
[12] D. Goldfarb and A. Idnani, "A numerically stable dual method for solving strictly convex quadratic programs," *Mathematical Programming*, vol. 27, pp. 1–33, 1983.
