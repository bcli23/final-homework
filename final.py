import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
import platform
import pandas as pd
import matplotlib.font_manager as fm

# ==========================================
# 0. 核心：自动适配中文字体（解决本地+云端乱码）
# ==========================================
def apply_chinese_font():
    font_options = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK JP', 'WenQuanYi Micro Hei', 'Arial Unicode MS']
    found_font = None
    all_fonts = [f.name for f in fm.fontManager.ttflist]
    for font in font_options:
        if font in all_fonts:
            plt.rcParams['font.sans-serif'] = [font]
            found_font = font
            break
    if not found_font:
        for f in fm.fontManager.ttflist:
            if 'CJK' in f.name or 'Chinese' in f.name:
                plt.rcParams['font.sans-serif'] = [f.name]
                found_font = f.name
                break
    plt.rcParams['axes.unicode_minus'] = False
    return found_font

current_font = apply_chinese_font()

st.set_page_config(page_title="PKE 求解仿真站", layout="wide")
st.title("☢️ 核反应堆点堆动力学数值求解全功能仿真站 ")
st.markdown("---")

# ==========================================
# 1. 侧边栏：核心控制面板
# ==========================================
st.sidebar.header("🔬 1. 核物理基础参数")
lambda_gen = st.sidebar.number_input("中子代时间 Λ (s)", value=2.0e-5, format="%.2e")
num_groups = st.sidebar.selectbox("选择缓发中子组数 (1-6)", options=[1, 2, 3, 4, 5, 6], index=5)

st.sidebar.header("🔥 2. 双能级热工反馈")
use_fb = st.sidebar.checkbox("启用温度反馈 (Feedback)", value=True)

st.sidebar.markdown("**反馈系数 (Reactivity Coeffs)**")
alpha_f = st.sidebar.slider("燃料反馈系数 α_f (pcm/℃)", -10.0, 0.0, -2.5, help="多普勒效应，响应较快")
alpha_m = st.sidebar.slider("慢化剂反馈系数 α_m (pcm/℃)", -30.0, 0.0, -5.0, help="密度效应，响应较慢")

st.sidebar.markdown("**传热常数 (Heat Transfer)**")
K_heat = st.sidebar.slider("发热因子 K", 0.1, 10.0, 1.0, help="功率向燃料热量的转化率")
gamma_fm = st.sidebar.slider("燃料-慢化剂换热系数 γ_fm", 0.01, 2.0, 0.4, help="燃料向慢化剂传热的速率")
gamma_out = st.sidebar.slider("慢化剂散热系数 γ_out", 0.01, 1.0, 0.1, help="冷却系统排热能力")

st.sidebar.header("🎨 3. 仿真显示设置")
sim_time_input = st.sidebar.number_input("模拟总时长 (s)", min_value=0.1, max_value=2000.0, value=30.0, step=0.1)
legend_pos = st.sidebar.selectbox("图例位置", ("Best", "Upper Right", "Upper Left", "Outside Top"))

# ==========================================
# 2. 主界面：参数编辑器
# ==========================================
col_edit_nu, col_edit_rho = st.columns([1, 1])

with col_edit_nu:
    st.subheader("📊 核物理参数编辑器")
    def_betas = [0.000215, 0.001424, 0.001274, 0.002568, 0.000748, 0.000273]
    def_lambdas = [0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01]
    
    init_df = pd.DataFrame({
        "Beta_i": [0.0065] if num_groups == 1 else def_betas[:num_groups],
        "Lambda_i (s⁻¹)": [0.08] if num_groups == 1 else def_lambdas[:num_groups]
    }).astype(float)
    
    nu_df = st.data_editor(init_df, use_container_width=True, key="nu_editor")
    betas = nu_df.iloc[:,0].values
    lambdas = nu_df.iloc[:,1].values
    beta_sum = np.sum(betas)
    st.caption(f"当前总缓发中子份额 β_total: {beta_sum:.5f}")

with col_edit_rho:
    st.subheader("🕹️ 反应性引入工况设置")
    rho_type = st.selectbox("工况选择", ("阶跃 (Step)", "正比例 (Ramp)", "简谐 (Wave)", "自定义分段 (Piecewise)"))
    rho_ext_func = None
    final_sim_time = float(sim_time_input)
    current_step_time = 0.0 

    if rho_type == "阶跃 (Step)":
        s_val = st.number_input("大小 (pcm)", value=200)
        s_time = st.number_input("时刻 (s)", value=1.0, format="%.4f")
        current_step_time = s_time
        rho_ext_func = lambda t: (s_val * 1e-5) if t >= s_time else 0.0
    elif rho_type == "正比例 (Ramp)":
        r_rate = st.number_input("斜率 (pcm/s)", value=10.0, format="%.4f")
        rho_ext_func = lambda t: (r_rate * t * 1e-5)
    elif rho_type == "简谐 (Wave)":
        amp = st.number_input("振幅 (pcm)", value=200)
        period = st.number_input("周期 (s)", value=10.0, format="%.4f")
        rho_ext_func = lambda t: (amp * 1e-5) * np.sin(2 * np.pi / period * t)
    elif rho_type == "自定义分段 (Piecewise)":
        if 'pw_data' not in st.session_state:
            st.session_state.pw_data = pd.DataFrame({
                "时间(s)": [0.0, 5.0, 10.5, 30.0], 
                "反应性(pcm)": [0.0, 300.0, 300.0, 0.0]
            }).astype(float)
        
        pw_df = st.data_editor(
            st.session_state.pw_data, 
            num_rows="dynamic", 
            use_container_width=True,
            column_config={
                "时间(s)": st.column_config.NumberColumn(format="%.4f"),
                "反应性(pcm)": st.column_config.NumberColumn(format="%.2f"),
            }
        )
        if not pw_df.empty:
            final_sim_time = max(final_sim_time, float(np.max(pw_df.iloc[:,0])))
        rho_ext_func = lambda t: np.interp(t, pw_df.iloc[:,0], pw_df.iloc[:,1]) * 1e-5

# ==========================================
# 3. 核心求解器逻辑 (Radau IIA - 9阶系统)
# ==========================================
def solver_dynamics(t, y):
    # y 结构: [n, C1...C6, Tf, Tm]
    n = y[0]
    C = y[1 : 1 + num_groups]
    Tf = y[1 + num_groups]
    Tm = y[2 + num_groups]
    
    if n > 1e15 or n < 0: return np.zeros(num_groups + 3)
    
    # 反应性平衡 (双节点反馈)
    rho_ext = rho_ext_func(t)
    rho_fb = (alpha_f * 1e-5 * Tf + alpha_m * 1e-5 * Tm) if use_fb else 0.0
    rho_net = rho_ext + rho_fb
    
    # PKE 方程
    dndt = ((rho_net - beta_sum) / lambda_gen) * n + np.sum(lambdas * C)
    dCdt = (betas / lambda_gen) * n - lambdas * C
    
    # 双节点热平衡方程
    dTfdt = K_heat * (n - 1) - gamma_fm * (Tf - Tm)
    dTmdt = gamma_fm * (Tf - Tm) - gamma_out * Tm
    
    return np.concatenate(([dndt], dCdt, [dTfdt, dTmdt]))

# 初始稳态: n=1, Tf=0, Tm=0
y0 = np.concatenate(([1.0], (betas / (lambda_gen * lambdas)), [0.0, 0.0]))

t_eval_pts = np.linspace(0, final_sim_time, 10000)
with st.spinner('隐式求解器正在计算 9 阶耦合系统...'):
    sol = solve_ivp(solver_dynamics, (0, final_sim_time), y0, method='Radau', t_eval=t_eval_pts, rtol=1e-7)

# ==========================================
# 4. 数据特征提取与极值捕捉
# ==========================================
n_results = sol.y[0]
t_results = sol.t

# 峰值检测
peaks_idx, _ = find_peaks(n_results, prominence=1e-4)
valleys_idx, _ = find_peaks(-n_results, prominence=1e-4)
idx_g_max = np.argmax(n_results)
n_max_g, t_max_g = n_results[idx_g_max], t_results[idx_g_max]

# 绘图数据准备
hist_len = max(0.5, final_sim_time * 0.1)
t_h = np.linspace(-hist_len, -0.001, 100)
t_f, n_f = np.concatenate((t_h, sol.t)), np.concatenate((np.ones_like(t_h), n_results))
Tf_f, Tm_f = np.concatenate((np.zeros_like(t_h), sol.y[-2])), np.concatenate((np.zeros_like(t_h), sol.y[-1]))

t_rho_calc = np.sort(np.concatenate((sol.t, [current_step_time-1e-9]))) if rho_type == "阶跃 (Step)" else sol.t
r_net = [(rho_ext_func(t) + ( (alpha_f * np.interp(t, sol.t, sol.y[-2]) + alpha_m * np.interp(t, sol.t, sol.y[-1]))*1e-5 if use_fb else 0))*1e5 for t in t_rho_calc]
t_r_f, r_r_f = np.concatenate((t_h, t_rho_calc)), np.concatenate((np.zeros_like(t_h), r_net))

# ==========================================
# 5. UI 布局与增强大图展示 (1:5 比例)
# ==========================================
st.markdown("---")
c_metrics, c_plot = st.columns([1, 5])

with c_metrics:
    st.subheader("📊 瞬态特征分析")
    st.metric("峰值中子密度 n_max", f"{n_max_g:.4f}")
    st.caption(f"发生时间: {t_max_g:.3f} s")
    
    with st.expander("📍 局部极值点清单", expanded=True):
        if len(peaks_idx) > 0 or len(valleys_idx) > 0:
            extrema = []
            for i in peaks_idx: extrema.append({"类型": "极大值", "时间(s)": round(t_results[i],3), "数值": round(n_results[i],5)})
            for i in valleys_idx: extrema.append({"类型": "极小值", "时间(s)": round(t_results[i],3), "数值": round(n_results[i],5)})
            st.dataframe(pd.DataFrame(extrema).sort_values(by="时间(s)"), use_container_width=True, hide_index=True)
        else: st.write("当前量程无显著波动")

    st.metric("最终密度 n_end", f"{n_results[-1]:.4f}")
    if use_fb:
        st.metric("最高燃料温升", f"{np.max(sol.y[-2]):.1f} ℃")
        st.metric("最高慢化剂温升", f"{np.max(sol.y[-1]):.1f} ℃")
    st.markdown("---")
    st.caption(f"采样点数: {len(sol.t)}")
    st.caption(f"求解器: Radau IIA")

with c_plot:
    n_rows = 2 if use_fb else 1
    # 尺寸设定为 16x11
    fig, axes = plt.subplots(n_rows, 1, figsize=(16, 11 if use_fb else 8), sharex=True, gridspec_kw={'height_ratios': [1.3, 1] if use_fb else [1]})
    ax_main = axes[0] if use_fb else axes
    
    # 功率曲线 + 特征点
    ax_main.plot(t_f, n_f, color='royalblue', lw=3, label='相对中子密度 $n/n_0$')
    if len(peaks_idx) > 0: ax_main.scatter(t_results[peaks_idx], n_results[peaks_idx], color='red', s=100, zorder=5, label='局部峰值')
    if len(valleys_idx) > 0: ax_main.scatter(t_results[valleys_idx], n_results[valleys_idx], color='green', s=100, zorder=5, label='局部谷值')

    ax_main.set_ylabel('相对中子密度 $n(t)/n_0$', fontsize=14, fontweight='bold', color='royalblue')
    ax_main.tick_params(axis='y', labelsize=12)
    ax_main.grid(True, ls=':', alpha=0.6)
    
    ax_rho = ax_main.twinx()
    ax_rho.plot(t_r_f, r_r_f, color='crimson', lw=2.5, ls='--', label='净反应性 ρ_net')
    ax_rho.set_ylabel('反应性 (pcm)', fontsize=14, fontweight='bold', color='crimson')
    ax_rho.tick_params(axis='y', labelsize=12)
    ax_rho.axhline(0, color='black', lw=1, alpha=0.3)
    ax_main.set_title(f"动态响应演化图 (工况: {rho_type})", fontsize=22, pad=25)

    if use_fb:
        axes[1].plot(t_f, Tf_f, color='firebrick', lw=2.5, label='燃料温升 $\Delta T_f$ (Doppler)')
        axes[1].plot(t_f, Tm_f, color='darkblue', lw=2.5, label='慢化剂温升 $\Delta T_m$ (MTC)')
        axes[1].set_ylabel('温升 (℃)', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('时间 Time (s)', fontsize=14)
        axes[1].grid(True, ls=':', alpha=0.6)
        axes[1].legend(loc='upper right', fontsize=12)
    else:
        ax_main.set_xlabel('时间 Time (s)', fontsize=14)

    # 图例汇总处理
    h1, l1 = ax_main.get_legend_handles_labels()
    h2, l2 = ax_rho.get_legend_handles_labels()
    if legend_pos == "Outside Top": 
        ax_main.legend(h1+h2, l1+l2, loc='lower center', bbox_to_anchor=(0.5, 1.05), ncol=3, fontsize=12, frameon=False)
    else: 
        ax_main.legend(h1+h2, l1+l2, loc=legend_pos.lower().replace(" ",""), fontsize=12)
    
    plt.tight_layout()
    st.pyplot(fig)

# ==========================================
# 6. 报告素材参考 (LaTeX)
# ==========================================
st.markdown("---")
with st.expander("📝 报告参考：物理模型与数值解法 (LaTeX)"):
    st.markdown("### 1. 点堆动力学模型 (Point Reactor Kinetics)")
    st.latex(r"\begin{cases} \frac{dn(t)}{dt} = \frac{\rho(t) - \beta}{\Lambda} n(t) + \sum_{i=1}^{m} \lambda_i C_i(t) \\ \frac{dC_i(t)}{dt} = \frac{\beta_i}{\Lambda} n(t) - \lambda_i C_i(t) \end{cases}")
    st.write("其中 $n(t)/n_0$ 定义为**相对中子密度**。")
    
    if use_fb:
        st.markdown("### 2. 双节点热工反馈模型 (Dual-node Model)")
        st.write("考虑燃料与慢化剂的时间响应差异及反馈机制：")
        st.latex(r"""
        \begin{cases} 
        \frac{dT_f(t)}{dt} = K_f [n(t) - 1] - \gamma_{fm} [T_f(t) - T_m(t)] \\ 
        \frac{dT_m(t)}{dt} = \gamma_{fm} [T_f(t) - T_m(t)] - \gamma_{out} T_m(t) \\
        \rho(t) = \rho_{ext}(t) + \alpha_f T_f(t) + \alpha_m T_m(t)
        \end{cases}
        """)
        st.write(f"当前反馈配置：燃料(Doppler)系数 $\\alpha_f = {alpha_f}$, 慢化剂系数 $\\alpha_m = {alpha_m}$。")
    st.markdown("### 3. 数值解法说明")
    st.write("本仿真平台采用工业级五阶全隐式龙格库塔法 Radau IIA。该算法具备 L-稳定性，能够有效处理具有高度刚性的点堆动力学方程组，并能精确模拟燃料发热与慢化剂反馈之间的相位延迟现象。")