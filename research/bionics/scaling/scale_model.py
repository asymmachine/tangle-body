"""驅動單元縮小的尺度分析。執行：python scale_model.py（需要 numpy、matplotlib）

輸入分三類，程式裡逐項標明：
  [實測] 規格表或論文裡的數值；[假設] 沒有直接數據、由我們選的值；其餘都是推算。
輸出：results.json 和 fig_*.png
"""
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).parent
EPS0 = 8.854e-12

# ---------- 1. 電磁電機：Faulhaber 同一家族的規格表 [實測] ----------
# 名稱, 直徑mm, 質量g, 相間電阻ohm, 力矩常數mNm/A, 連續力矩mNm, 額定轉速rpm, 靜摩擦mNm, 最高效率
MOTORS = [
    ("0308", 3, 0.35, 34.0, 0.32, 0.013, 24820, 1.77e-3, 0.20),
    ("0620", 6, 2.5, 60.2, 2.82, 0.30, 7290, 0.011, 0.50),
    ("1226", 12, 13.0, 18.1, 7.72, 1.99, 22140, 0.073, 0.72),
    ("1628", 16, 30.0, 15.2, 7.08, 2.74, 20540, 0.148, 0.69),
    ("2057", 20, 95.0, 1.32, 8.54, 17.0, 23510, 0.12, 0.84),
    ("3564", 35, 311.0, 1.1, 19.9, 55.3, 9620, 1.2, 0.83),
    ("4490", 44, 742.0, 0.22, 24.2, 148.0, 9650, 4.96, 0.87),
]

# ---------- 2. 對照肌肉：約等於一塊上臂肌肉 ----------
AREA, LENGTH, RHO = 10e-4, 0.20, 1060.0          # [假設] 截面 10 cm2、長 20 cm
STRESS = 225e3                                    # [實測] 人體單纖維 22.5 N/cm2
P_AVG, P_PEAK = 50.0, 200.0                       # [實測] W/kg，典型平均與峰值
MUSCLE_KG = AREA * LENGTH * RHO
F_MAX = STRESS * AREA
V_MAX = 0.20                                      # [假設] 每秒縮短一個身長
MOTOR_FRACTION = 0.5                              # [假設] 一半重量是電機，其餘是齒輪、線、外殼
GEAR_EFF = 0.7                                    # [假設] 對所有尺寸相同，對小電機偏樂觀
RPM_CAP = 15000                                   # [實測] 3.4 mm 行星減速箱的連續輸入轉速上限；一律套用
R_OUT = np.sqrt(AREA / np.pi)
# 被動散熱上限：外殼比環境高 40 K，h=10 W/m2K [假設]
COOL = 10.0 * 2 * np.pi * R_OUT * LENGTH * 40.0


def motor_rows():
    rows = []
    for name, d, m, R, kt, tau, rpm, fric, eff in MOTORS:
        # 小電機空載能轉更快，但減速箱不行；大電機本身額定只有約 9,600 rpm。力矩沿用規格表的連續值
        w = (RPM_CAP if d <= 20 else rpm) * 2 * np.pi / 60
        tau, kt, fric = tau * 1e-3, kt * 1e-3, fric * 1e-3
        m = m * 1e-3
        n = MOTOR_FRACTION * MUSCLE_KG / m         # 同重量裡放幾個（容許非整數）
        km2 = kt**2 / R                            # (N m)^2/W
        gear = w / V_MAX                           # 讓額定轉速對應肌肉最高速度
        force_cont = n * tau * gear * GEAR_EFF
        hold = 0.2 * F_MAX                         # 長時間用 20% 的力靜止出力
        t_each = hold / (n * gear * GEAR_EFF)
        heat_hold = n * (t_each / np.sqrt(km2))**2
        mech = P_AVG * MUSCLE_KG
        rows.append(dict(
            name=name, d_mm=d, n_units=n,
            torque_per_kg=tau / m, watt_per_kg=tau * w / m, km2_per_kg=km2 / m,
            friction_ratio=fric / tau, eff_max=eff,
            bundle_force_cont_N=force_cont, bundle_force_ratio=force_cont / F_MAX,
            hold20_heat_W=heat_hold, hold20_torque_vs_rated=t_each / tau,
            move_heat_W=mech * (1 / eff - 1)))
    return rows


# ---------- 3. 靜電：間隙多小，介面壓力多大 ----------
def safe_voltage(g_um):
    """1 個大氣壓空氣間隙的耐壓。10 um 以上用 Paschen 公式；4-10 um 取 300 V [引用]；
    更小時場致發射主導，按 75 V/um 封頂 [假設，偏保守]。"""
    if g_um >= 10:
        pd = 760 * g_um * 1e-4                     # Torr cm
        return 365 * pd / (np.log(15 * pd) - np.log(np.log(1 + 1 / 0.01)))
    return min(300.0, 75.0 * g_um)


def electrostatic_rows():
    """吸合式單元：間隙從 g 收到 g/2，耐壓由收緊後的間隙決定。"""
    rows = []
    for g in [1, 2, 4, 8, 20, 50, 100, 1000]:
        gm = g * 1e-6
        v = safe_voltage(g / 2)
        pitch = gm + max(2e-6, 0.5 * gm)           # 電極與結構佔 2 um 或半個間隙 [假設]
        work = 0.5 * EPS0 * v**2 * (2 / gm - 1 / gm) / pitch   # J/m3 每次吸合
        rows.append(dict(gap_um=g, volt=v, closed_field_V_um=2 * v / g,
                         closed_pressure_kPa=0.5 * EPS0 * (2 * v / gm)**2 / 1e3,
                         work_kJ_m3=work / 1e3, hz_for_50W_per_kg=P_AVG * RHO / work))
    return rows


def dielectric_pressure(eps_r, field_v_um):
    return eps_r * EPS0 * (field_v_um * 1e6)**2 / 1e3     # DEA 的等效壓力，kPa


# ---------- 4. 並聯多少單元，控制會變細多少（蒙地卡羅）----------
def control(target=0.02, trials=400, seed=0):
    """target：想要的力，佔最大力的比例。每個單元：增益誤差 10%、獨立抖動 5%（佔自身輸出）、
    靜摩擦死區 fr（佔單元滿力）、整束共有的誤差 3%（溫度、電壓、線的張力）。皆為 [假設]，
    只有 fr 的範圍來自規格表。摩擦總是阻礙當前運動方向，所以整束同號、不會互相抵消。"""
    rng = np.random.default_rng(seed)
    res = {}
    for fr in (0.03, 0.14):
        for mode in ("all", "recruit", "recruit+sensor"):
            line = []
            for n in (1, 3, 10, 30, 100, 300, 1000, 3000, 10000):
                gain = 1 + 0.10 * rng.standard_normal((trials, n))
                stick = fr * rng.choice([-1, 1], (trials, 1))   # 加力時吃掉 fr，減力時多出 fr
                common = 1 + 0.03 * rng.standard_normal(trials)
                u = np.zeros(n)
                if mode == "all":
                    u[:] = target
                else:
                    # 先用滿足夠多的單元，最後一個補零頭；沒徵召的用離合器脫開
                    k = int(target * n)
                    u[:k] = 1.0
                    if k < n:
                        u[k] = target * n - k
                on = u > 0
                out = np.where(on, np.clip(u * gain * (1 + 0.05 * rng.standard_normal((trials, n)))
                                           + stick, 0, None), 0).mean(1) * common
                if mode == "recruit+sensor":
                    # 整束有一個力感測器，消掉 90% 的偏差，自身誤差為滿量程 0.05% [假設]
                    out = target + 0.1 * (out - target) + 0.0005 * rng.standard_normal(trials)
                line.append((n, float(np.sqrt(np.mean((out - target)**2)) / target)))
            res[f"fr={fr}/{mode}"] = line
    return res


# ---------- 5. 良率：一層擊穿讓整疊短路 ----------
def yield_rows():
    return [dict(layers=m, p_defect=p, whole_stack=(1 - p)**m)
            for p in (1e-3, 1e-4, 1e-5) for m in (100, 1000, 10000)]


# ---------- 6. 已經做出來的微靜電電機離肌肉多遠 ----------
def mems():
    force, w, l, t, handle = 15e-3, 3e-3, 4.7e-3, 40e-6, 0.55e-3   # [實測] 力與尺寸；襯底厚 [假設]
    speed, mass = 5e-3, 10e-6                                      # [實測] 5 mm/s，約 10 mg
    return dict(stress_active_layer_kPa=force / (w * t) / 1e3,
                stress_with_substrate_kPa=force / (w * (t + handle)) / 1e3,
                watt_per_kg_actuator=force * speed / mass,
                chips_for_muscle_force=F_MAX / force,
                field_V_um=110 / 5.77, pressure_kPa=0.5 * EPS0 * (110 / 5.77e-6)**2 / 1e3)


def main():
    r = dict(
        muscle=dict(kg=MUSCLE_KG, F_max_N=F_MAX, avg_W=P_AVG * MUSCLE_KG, passive_cooling_W=COOL),
        motors=motor_rows(), electrostatic=electrostatic_rows(),
        dea_pressure_kPa={"10um@200V(20V/um)": dielectric_pressure(2.8, 20),
                          "35V/um": dielectric_pressure(2.8, 35),
                          "100V/um": dielectric_pressure(2.8, 100)},
        move_heat_by_efficiency={str(e): P_AVG * MUSCLE_KG * (1 / e - 1)
                                 for e in (0.10, 0.20, 0.25, 0.40, 0.60, 0.80)},
        control=control(), yields=yield_rows(), mems=mems(),
        equal_mass_1226_vs_0620=None)
    m = {x["name"]: x for x in r["motors"]}
    r["equal_mass_1226_vs_0620"] = dict(
        n_small=13 / 2.5, torque_ratio=m["0620"]["torque_per_kg"] / m["1226"]["torque_per_kg"],
        hold_heat_ratio_same_torque=m["1226"]["km2_per_kg"] / m["0620"]["km2_per_kg"])
    (OUT / "results.json").write_text(json.dumps(r, indent=1, ensure_ascii=False) + "\n")
    return r


def figures(r):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "WenQuanYi Zen Hei", "axes.unicode_minus": False, "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    ms = r["motors"]
    d = [m["d_mm"] for m in ms]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for a, key, k, title in ((ax[0], "eff_max", 100, "最高效率（%）"),
                             (ax[1], "friction_ratio", 100, "静摩擦占连续力矩（%）"),
                             (ax[2], "km2_per_kg", 1e6, "每千克电机的省电程度 Km²/m\n(百万分之一 N²m²/W/kg，对数轴)")):
        a.plot(d, [m[key] * k for m in ms], "o-", color="#2a6fbb")
        a.set_xscale("log"); a.set_xticks(d, d); a.minorticks_off()
        a.set_title(title); a.set_xlabel("电机直径（mm）"); a.grid(alpha=.25)
    ax[2].set_yscale("log")
    fig.suptitle("电机越小越费电、越涩：同一厂家 7 款电机的规格表", y=1.02)
    fig.tight_layout(); fig.savefig(OUT / "fig_motors.png", dpi=160, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    names = {"all": ("全部一起出小力，无传感器", "#b5483a"), "recruit": ("逐个征召，无传感器", "#c99a2e"),
             "recruit+sensor": ("逐个征召＋总力传感器", "#2a6fbb")}
    for a, fr, t in ((ax[0], 0.03, "摩擦 3%（6 mm 以上电机）"), (ax[1], 0.14, "摩擦 14%（3 mm 电机）")):
        for mode, (label, c) in names.items():
            v = r["control"][f"fr={fr}/{mode}"]
            a.plot([x[0] for x in v], [x[1] * 100 for x in v], "o-", color=c, label=label)
        a.axhline(2, color="#555", ls="--", lw=1)
        a.text(1, 1.62, "人手看着反馈稳定出力 ≈2%", fontsize=9, color="#555")
        a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(1, 900); a.set_yticks([1, 3, 10, 30, 100, 300], [1, 3, 10, 30, 100, 300])
        a.set_title(t); a.set_xlabel("并联单元数"); a.grid(alpha=.25)
    ax[0].set_ylabel("出 2% 的小力时，相对误差（%）"); ax[0].legend(frameon=False, loc="upper right", fontsize=9)
    fig.suptitle("单元加到约 100 个后，精度不再随数量明显变好（简化模型）", y=1.0)
    fig.tight_layout(); fig.savefig(OUT / "fig_control.png", dpi=160, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    r = main()
    figures(r)
    print(json.dumps({k: v for k, v in r.items() if k != "control"}, indent=0)[:9000])
    for k, v in r["control"].items():
        print(k, [(n, round(e, 3)) for n, e in v])
