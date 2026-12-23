# -*- coding: utf-8 -*-
"""
第 16 章：精細肌骨四足 —— 骨架、肌束 3D 走線、旋轉電機（MuJoCo 模型生成）
=======================================================================
座標：x 前、y 左、z 上。四條腿同構：大腿（髖→膝）、小腿（膝→踝）、蹠骨（踝→足）。
關節：abd 髖外展（x 軸）、hip 髖屈伸、knee、ankle（y 軸，正值 = 遠端往後轉）。

每腿 11 塊肌肉，每塊 NF 條肌束；每條肌束是一條獨立的 spatial tendon，起點散佈在骨面的附著區、
終點匯到腱膜，膝伸肌繞過股骨髁（圓柱包繞）。肌束的力由 neuromuscular.py 計算後寫進致動器。
旋轉電機是關節力矩致動器，帶折算到輸出端的轉子慣量。

三種身體：
  muscle  全部肌肉，沒有電機
  motor   16 個旋轉電機，沒有肌肉
  hybrid  髖外展 + 髖屈伸用電機（在軀幹側），膝和踝由 7 塊肌肉驅動（含跨髖膝、跨膝踝的雙關節肌）
"""
from __future__ import annotations
import math
import numpy as np
import mujoco

LEGS = ["FL", "FR", "RL", "RR"]
SIGN = {"FL": (1, 1), "FR": (1, -1), "RL": (-1, 1), "RR": (-1, -1)}      # (前後, 左右)
JNT = ["abd", "hip", "knee", "ankle"]
HIP_X, HIP_Y, HIP_Z = 0.19, 0.075, -0.02
L1, L2, L3 = 0.15, 0.15, 0.09
R_FOOT = 0.016
R_KNEE = 0.017                                                            # 股骨髁半徑（伸膝肌繞過它）
Q0 = np.array([0.0, -0.60, 1.25, -0.75])                                  # 站姿
RANGE = [(-0.6, 0.6), (-1.6, 0.7), (0.25, 2.3), (-1.7, 0.1)]
NF = 32                                                                   # 每塊肌肉的肌束數
RHO = 1060.0                                                              # 肌肉密度 kg/m³
SIGMA = 0.3e6                                                             # 哺乳類骨骼肌等長應力 Pa

# 名稱: (等長力 N, 最適肌束長 m, 作用)；y 的正方向在下面鏡射成「腿的外側」
MUSCLES = {
    "ILP": (400, 0.055, "髖屈"), "GLU": (500, 0.055, "髖伸"), "GMD": (300, 0.040, "髖外展"), "ADD": (300, 0.045, "髖內收"),
    "RF": (250, 0.055, "髖屈+膝伸"), "BF": (300, 0.065, "髖伸+膝屈"), "VAS": (700, 0.045, "膝伸"), "BFS": (200, 0.050, "膝屈"),
    "GAS": (400, 0.045, "膝屈+踝伸"), "SOL": (500, 0.035, "踝伸"), "TA": (200, 0.040, "踝屈"),
}
MN = list(MUSCLES)
HYBRID_MUSCLES = ["RF", "BF", "VAS", "BFS", "GAS", "SOL", "TA"]
BODIES = {"muscle": (MN, []), "motor": ([], JNT), "hybrid": (HYBRID_MUSCLES, ["abd", "hip"])}

# 膝伸肌先過髁前的滑車點（髕骨溝）再繞髁：少了它，膝屈過約 110° 時走線會翻到膝後，伸肌變屈肌。
# 走線：每點 (骨, 中心 xyz, 沿骨散佈 半寬, 橫向散佈 半寬)；"wrap" 表示繞過股骨髁
T, F, S, M = "torso", "thigh", "shank", "meta"
ROUTE = {
    "ILP": [(T, (.045, -.012, .030), .020, .014), (F, (.016, 0, -.055), .018, .006)],
    "GLU": [(T, (-.060, .000, .028), .022, .018), (F, (-.016, .004, -.060), .024, .007)],
    "GMD": [(T, (.000, .035, .040), .024, .006), (F, (.000, .016, -.045), .010, .010)],
    "ADD": [(T, (.000, -.045, -.022), .022, .005), (F, (.000, -.012, -.075), .026, .007)],
    "RF": [(T, (.040, .008, .006), .006, .008), (F, (.026, .003, -.060), .004, .010), (F, (.0176, 0, -L1 + .004), .0, .007), "wrap", (S, (.013, 0, -.026), .004, .005)],
    "BF": [(T, (-.050, .010, -.012), .008, .010), (F, (-.026, .012, -.090), .004, .008), (S, (-.014, .011, -.030), .010, .004)],
    "VAS": [(F, (.014, 0, -.055), .032, .013), (F, (.0176, 0, -L1 + .004), .0, .007), "wrap", (S, (.013, 0, -.026), .004, .007)],
    "BFS": [(F, (-.013, .010, -.075), .022, .005), (S, (-.013, .010, -.036), .010, .004)],
    "GAS": [(F, (-.016, 0, -.136), .006, .014), (S, (-.030, 0, -.055), .004, .010), (M, (-.026, 0, .008), .002, .004)],
    "SOL": [(S, (-.010, 0, -.050), .030, .011), (M, (-.025, 0, .006), .002, .005)],
    "TA": [(S, (.012, .004, -.050), .028, .006), (S, (.016, .002, -.138), .001, .003), (M, (.010, .002, -.034), .006, .003)],
}

# 旋轉電機（準直驅，減速比約 6–9）：量級取自公開的小型四足致動器；Km = 輸出端 N·m/√W
MOTOR = dict(tau_max=14.0, w_max=30.0, Km=0.85, tau_c=0.004, armature=0.0045, friction=0.06, mass=0.24)


def _spread(k, n):
    """在單位附著區內均勻散佈第 k 條肌束（黃金角螺旋），回傳 (沿骨, 橫向) ∈ [-1,1]。"""
    r = math.sqrt((k + 0.5) / n); a = k * 2.399963
    return r * math.cos(a), r * math.sin(a)


def muscle_mass(name, sigma=SIGMA):
    f, l, _ = MUSCLES[name]
    return RHO * f / sigma * l


def build_xml(body="hybrid", nf=NF, world="", dt=0.0005, payload=0.0):
    mus, mot = BODIES[body]
    legs, tendons, acts = [], [], []
    seg_m = {T: 0.0, F: 0.0, S: 0.0, M: 0.0}
    for m in mus:                                                         # 肌肉質量平均分到走線經過的骨頭（肌腹附近）
        parts = [r[0] for r in ROUTE[m] if r != "wrap"]
        w = {"ILP": {T: .5, F: .5}, "GLU": {T: .5, F: .5}, "GMD": {T: .6, F: .4}, "ADD": {T: .3, F: .7}, "RF": {F: 1}, "BF": {F: 1},
             "VAS": {F: 1}, "BFS": {F: 1}, "GAS": {F: .3, S: .7}, "SOL": {S: 1}, "TA": {S: 1}}[m]
        for b, x in w.items():
            seg_m[b] += x * muscle_mass(m)
    # 電機：外展、髖、膝電機放在髖部（軀幹側），踝電機放在大腿近端
    nm = {T: sum(j in mot for j in ("abd", "hip", "knee")), F: int("ankle" in mot)}
    torso_extra = 4 * (seg_m[T] + nm[T] * MOTOR["mass"]) + payload
    sites = {}
    for L in LEGS:
        fx, sy = SIGN[L]; px, py = fx * HIP_X, sy * HIP_Y
        for b in (T, F, S, M):
            sites[b] = []
        for mn in mus:
            for k in range(nf):
                u, v = _spread(k, nf); path = []
                for i, r in enumerate(ROUTE[mn]):
                    if r == "wrap":
                        path.append(f'<geom geom="{L}_cond" sidesite="{L}_front"/>'); continue
                    b, (x, y, z), ds, dw = r
                    # 骨上：u 沿骨軸 z、v 沿橫向 y；軀幹上：u 沿 x、v 沿 y（外展肌起點沿 x 散佈）
                    p = (x + u * ds, y + v * dw, z) if b == T else (x, y + v * dw, z + u * ds)
                    p = (p[0], sy * p[1], p[2])
                    if b == T:
                        p = (px + p[0], py + p[1], HIP_Z + p[2])
                    nme = f"{L}_{mn}_{k}_{i}"
                    sites[b].append(f'<site name="{nme}" pos="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}"/>')
                    path.append(f'<site site="{nme}"/>')
                tn = f"{L}_{mn}_{k}"
                tendons.append(f'<spatial name="{tn}">{"".join(path)}</spatial>')
                acts.append(f'<general name="{tn}" tendon="{tn}" gainprm="1" biastype="none"/>')
        for j in mot:
            acts.append(f'<general name="{L}_m_{j}" joint="{L}_{j}" gainprm="1" biastype="none"/>')

        def jn(i, ax, d):
            a = 0.0006 + (MOTOR["armature"] if JNT[i] in mot else 0)
            fr = MOTOR["friction"] if JNT[i] in mot else 0.0
            lo, hi = RANGE[i]
            return f'<joint name="{L}_{JNT[i]}" axis="{ax}" range="{lo} {hi}" damping="{d}" armature="{a:.5f}" frictionloss="{fr}"/>'
        legs.append("".join(sites[T]) + f"""
  <body name="{L}_thigh" pos="{px} {py} {HIP_Z}">{jn(0, "1 0 0", .03)}{jn(1, "0 1 0", .03)}
    <geom name="{L}_femur" type="capsule" fromto="0 0 0 0 0 {-L1}" size=".008" mass="{0.09 + seg_m[F] + nm[F]*MOTOR['mass']:.4f}"/>
    <geom name="{L}_cond" type="cylinder" fromto="0 -.02 {-L1} 0 .02 {-L1}" size="{R_KNEE}" mass=".01" contype="0" conaffinity="0"/>
    <site name="{L}_front" pos=".040 0 {-L1 - .040}"/>{"".join(sites[F])}
    <body name="{L}_shank" pos="0 0 {-L1}">{jn(2, "0 1 0", .02)}
      <geom name="{L}_tibia" type="capsule" fromto="0 0 0 0 0 {-L2}" size=".007" mass="{0.05 + seg_m[S]:.4f}"/>{"".join(sites[S])}
      <body name="{L}_meta" pos="0 0 {-L2}">{jn(3, "0 1 0", .015)}
        <geom name="{L}_metat" type="capsule" fromto="0 0 0 0 0 {-L3 + .01}" size=".006" mass=".02"/>
        <geom name="{L}_heel" type="capsule" fromto="0 0 0 -.024 0 .006" size=".005" mass=".004" contype="0" conaffinity="0"/>
        <geom name="{L}_foot" type="sphere" pos="0 0 {-L3}" size="{R_FOOT}" mass=".012" friction="0.9 .02 .001" condim="4" priority="0"/>{"".join(sites[M])}
        <site name="{L}_sole" pos="0 0 {-L3}"/>
      </body></body></body>""")
    ex = "".join(f'<exclude body1="torso" body2="{L}_thigh"/><exclude body1="{L}_thigh" body2="{L}_shank"/><exclude body1="{L}_shank" body2="{L}_meta"/><exclude body1="{L}_thigh" body2="{L}_meta"/>' for L in LEGS)
    return f"""<mujoco model="musculoskeletal_quadruped_{body}">
<compiler angle="radian" autolimits="true"/>
<option timestep="{dt}" integrator="implicitfast" cone="elliptic" impratio="5"/>
<size njmax="600" nconmax="200"/>
<default><geom solref=".006 1" solimp=".9 .97 .001"/><site size=".002"/></default>
<worldbody>
  <geom name="floor" type="plane" size="30 30 .1" friction="0.9 .02 .001"/>
  {world}
  <body name="torso" pos="0 0 .36"><freejoint name="root"/>
    <geom name="trunk" type="capsule" fromto="-.17 0 0 .19 0 .005" size=".058" mass="{3.4 + torso_extra:.4f}"/>
    <geom name="head" type="ellipsoid" pos=".31 0 .075" size=".06 .034 .036" mass=".35"/>
    <site name="imu"/>{"".join(legs)}
  </body>
</worldbody>
<contact>{ex}</contact>
<tendon>{"".join(tendons)}</tendon>
<actuator>{"".join(acts)}</actuator>
</mujoco>"""


class Body:
    """模型 + 索引表。"""

    def __init__(self, body="hybrid", nf=NF, **kw):
        self.kind = body
        self.mus, self.mot = BODIES[body]
        self.nf = nf
        self.m = mujoco.MjModel.from_xml_string(build_xml(body, nf, **kw))
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.nmus = 4 * len(self.mus); self.nfas = self.nmus * nf
        self.names = [f"{L}.{x}" for L in LEGS for x in self.mus]
        self.leg_of = np.repeat(np.arange(4), len(self.mus))
        self.Fmax = np.array([MUSCLES[x][0] for _ in LEGS for x in self.mus], float)
        self.lopt = np.array([MUSCLES[x][1] for _ in LEGS for x in self.mus], float)
        self.act_f = np.array([m.actuator(f"{L}_{x}_{k}").id for L in LEGS for x in self.mus for k in range(nf)], int)
        self.ten_f = np.array([m.tendon(f"{L}_{x}_{k}").id for L in LEGS for x in self.mus for k in range(nf)], int)
        self.act_m = np.array([m.actuator(f"{L}_m_{j}").id for L in LEGS for j in self.mot], int)
        self.qadr = np.array([[m.jnt_qposadr[m.joint(f"{L}_{j}").id] for j in JNT] for L in LEGS])
        self.vadr = np.array([[m.jnt_dofadr[m.joint(f"{L}_{j}").id] for j in JNT] for L in LEGS])
        self.foot = np.array([m.geom(f"{L}_foot").id for L in LEGS])
        self.sole = np.array([m.site(f"{L}_sole").id for L in LEGS])
        self.torso = m.body("torso").id
        self.mass = float(m.body_mass.sum())
        self.reset()

    def reset(self, x=0.0, y=0.0, yaw=0.0):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        for l in range(4):
            d.qpos[self.qadr[l]] = Q0
        d.qpos[:3] = x, y, 0.5
        d.qpos[3:7] = math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)
        mujoco.mj_forward(m, d)
        d.qpos[2] -= d.geom_xpos[self.foot, 2].min() - R_FOOT - 0.0005
        mujoco.mj_forward(m, d)

    def tendon_jac(self):
        """dL/dq（肌束 × 自由度），稠密。"""
        m, d = self.m, self.d
        J = np.zeros((m.ntendon, m.nv))
        if m.ntendon:
            tj = np.asarray(d.ten_J)
            if tj.size == m.ntendon * m.nv and tj.ndim == 2:
                J[:] = tj
            else:
                rn = getattr(d, "ten_J_rownnz", None); ra = getattr(d, "ten_J_rowadr", None); ci = getattr(d, "ten_J_colind", None)
                if rn is None:
                    rn, ra, ci = m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind
                mujoco.mju_sparse2dense(J, tj.ravel(), rn, ra, ci.ravel())
        return J[self.ten_f]


if __name__ == "__main__":
    import time
    for k in BODIES:
        b = Body(k)
        J = b.tendon_jac()
        t = time.time()
        for _ in range(400):
            mujoco.mj_step(b.m, b.d)
        print(k, "mass %.2f kg" % b.mass, "bodies", b.m.nbody, "fascicles", b.nfas, "motors", len(b.act_m), "ms/step %.3f" % ((time.time() - t) / 400 * 1e3))
        if b.nfas:
            b.reset()
            L = b.d.ten_length[b.ten_f].reshape(-1, b.nf)
            for i, x in enumerate(b.mus):
                R = -J.reshape(-1, b.nf, b.m.nv)[i].mean(0)[b.vadr[0]]
                print(f"  {x:4s} L_mt {L[i].mean()*1e3:6.1f} mm (±{np.ptp(L[i])*5e2:4.1f})  moment arm mm abd/hip/knee/ankle {np.round(R*1e3,1)}")
