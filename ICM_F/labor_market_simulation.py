"""
第一问: Gen-AI对劳动力市场的影响仿真系统
使用幂函数生产函数和真实数据参数

作者: ICM 2026 参赛队
日期: 2024年
"""

import sys
sys.path.append('/home/claude/MCM_Project/config')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import fsolve, brentq
from scipy.stats import norm
from config_final import *

# 设置绘图风格
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11
plt.rcParams['figure.dpi'] = 300


# ============================================================================
# 模块1: AI赋能矩阵引擎
# ============================================================================

class EmpowermentMatrix:
    """计算AI赋能对角矩阵 G(t)"""
    
    @staticmethod
    def compute_delta(delta_A, lambda_vec, t, ai_start=AI_START):
        """
        计算赋能系数向量
        δ_Ak = 1 + ΔA · λk · (1 - e^(-0.3(t-2023)))
        """
        if t < ai_start:
            return np.ones(10)
        
        time_factor = 1 - np.exp(-0.3 * (t - ai_start))
        delta = 1 + delta_A * lambda_vec * time_factor
        return delta
    
    @staticmethod
    def get_matrix(delta_A, lambda_vec, t):
        """返回对角矩阵 G"""
        delta = EmpowermentMatrix.compute_delta(delta_A, lambda_vec, t)
        return np.diag(delta)


# ============================================================================
# 模块2: 能力分布引擎
# ============================================================================

class DistributionEngine:
    """计算能力投影后的产出分布"""
    
    def __init__(self, alpha, importance, std_error):
        self.alpha = alpha
        self.w = importance
        self.sigma = std_error
        self.y_max = Y_MAX_SCALE * np.sum(self.w)
        self.y_min = 0
        
    def compute_y_distribution(self, G=None):
        """计算 y = w^T (G · h) 的分布参数"""
        if G is None:
            G = np.eye(10)
        
        mu_y = self.w @ (G @ self.alpha)
        delta_diag = np.diag(G)
        var_y = np.sum((self.w ** 2) * (delta_diag ** 2) * (self.sigma ** 2))
        sigma_y = np.sqrt(var_y)
        
        return mu_y, sigma_y
    
    def pdf(self, y, G=None):
        """概率密度函数"""
        mu_y, sigma_y = self.compute_y_distribution(G)
        return norm.pdf(y, mu_y, sigma_y)
    
    def cdf(self, y, G=None):
        """累积分布函数"""
        mu_y, sigma_y = self.compute_y_distribution(G)
        return norm.cdf(y, mu_y, sigma_y)


# ============================================================================
# 模块3: 生产积分器 (幂函数版本)
# ============================================================================

class ProductionIntegrator:
    """幂函数生产积分 f(y) = a · y^b"""
    
    def __init__(self, a, b, dist_engine):
        self.a = a
        self.b = b
        self.dist = dist_engine
    
    def f(self, y):
        """幂函数生产函数"""
        if y <= 0:
            return 0
        return self.a * (y ** self.b)
    
    def integrate_production(self, lower, upper, G=None, verbose=False):
        """计算 ∫[lower, upper] f(y) · p(y) dy"""
        effective_lower = max(0.1, lower)  # 避免y=0导致幂函数问题
        effective_upper = min(self.dist.y_max, upper)
        
        if effective_lower >= effective_upper:
            return 0.0
        
        def integrand(y):
            return self.f(y) * self.dist.pdf(y, G)
        
        try:
            result, error = quad(integrand, effective_lower, effective_upper,
                               limit=100, epsabs=1e-10, epsrel=1e-8)
        except Exception as e:
            if verbose:
                print(f"    [ERROR] 积分失败: {e}")
            result = 0.0
        
        if verbose:
            status = "AI-Post" if G is not None else "AI-Pre"
            print(f"    [Integration-{status}] Range=[{effective_lower:.2f}, {effective_upper:.2f}], Result={result:.4e}")
        
        return result


# ============================================================================
# 模块4: 均衡求解器
# ============================================================================

class EquilibriumSolver:
    """双路径均衡策略求解"""
    
    def __init__(self, profession_name, profession_config):
        self.name = profession_name
        self.config = profession_config
        
        # 初始化分布引擎
        self.dist = DistributionEngine(
            profession_config["alpha"],
            profession_config["importance"],
            profession_config["std_error"]
        )
        
        # 初始化生产积分器
        self.integrator = ProductionIntegrator(
            profession_config["production_a"],
            profession_config["production_b"],
            self.dist
        )
        
        # 计算初始门槛
        self.c1 = self._compute_initial_threshold()
        self.results = []
    
    def _compute_initial_threshold(self):
        """通过就业率反推能力门槛 c1"""
        eta = self.config["eta"]
        mu_y, sigma_y = self.dist.compute_y_distribution(G=None)
        c1 = norm.ppf(1 - eta, mu_y, sigma_y)
        
        print(f"\n{'='*70}")
        print(f"[INIT - {self.name}] 初始门槛计算")
        print(f"{'='*70}")
        print(f"  就业率 η = {eta:.2%}")
        print(f"  AI前分布: μ_y = {mu_y:.4f}, σ_y = {sigma_y:.4f}")
        print(f"  计算得 c1 = {c1:.4f}")
        print(f"  生产函数: f(y) = {self.integrator.a:.4f} · y^{self.integrator.b:.4f}")
        
        return c1
    
    def solve_undersupply(self, t):
        """供不应求模型:计算人才缺口"""
        G = EmpowermentMatrix.get_matrix(self.config["delta_A"], LAMBDA, t)
        
        # AI前总供给
        D1 = self.integrator.integrate_production(self.c1, self.dist.y_max, G=None)
        
        # 锚定总需求
        M1_M2 = self.config["M1_M2_ratio"]
        D_prime_1 = D1 / M1_M2
        
        # AI后总供给
        P2 = self.integrator.integrate_production(self.c1, self.dist.y_max, G=G)
        
        # 计算缺口
        gap_ratio = (D_prime_1 - P2) / D_prime_1
        
        # 记录结果
        mu_pre, sigma_pre = self.dist.compute_y_distribution(G=None)
        mu_post, sigma_post = self.dist.compute_y_distribution(G=G)
        
        return {
            "year": t,
            "c1": self.c1,
            "mu_pre": mu_pre,
            "mu_post": mu_post,
            "sigma_post": sigma_post,
            "mean_shift": mu_post - mu_pre,
            "D1": D1,
            "D_prime_1": D_prime_1,
            "P2": P2,
            "gap_ratio": gap_ratio
        }
    
    def solve_oversupply(self, t):
        """供大于求模型:计算失业率"""
        G = EmpowermentMatrix.get_matrix(self.config["delta_A"], LAMBDA, t)
        
        # AI前总产出
        D_pre = self.integrator.integrate_production(0, self.dist.y_max, G=None)
        
        # 求解新门槛 c2
        def equation(c2):
            if c2 <= 0:
                c2 = 1e-6
            if c2 >= self.dist.y_max:
                c2 = self.dist.y_max - 1e-6
            
            integral = self.integrator.integrate_production(c2, self.dist.y_max, G=G)
            return integral - D_pre
        
        eq_at_0 = equation(0.1)
        eq_at_ymax = equation(self.dist.y_max - 1)
        
        if eq_at_0 < 0:
            c2_solution = 0
            unemployment_rate = 0
        elif eq_at_ymax > 0:
            c2_solution = self.dist.y_max
            unemployment_rate = 1.0
        else:
            try:
                c2_solution = brentq(equation, 0.1, self.dist.y_max, xtol=1e-6)
            except:
                c2_raw = fsolve(equation, self.c1)[0]
                c2_solution = np.clip(c2_raw, 0, self.dist.y_max)
            
            unemployment_rate = self.dist.cdf(c2_solution, G=G)
        
        mu_pre, sigma_pre = self.dist.compute_y_distribution(G=None)
        mu_post, sigma_post = self.dist.compute_y_distribution(G=G)
        
        return {
            "year": t,
            "c1": self.c1,
            "c2": c2_solution,
            "mu_pre": mu_pre,
            "mu_post": mu_post,
            "sigma_post": sigma_post,
            "mean_shift": mu_post - mu_pre,
            "D_pre": D_pre,
            "unemployment_rate": unemployment_rate
        }
    
    def run_simulation(self, years):
        """运行时间序列仿真"""
        eq_type = self.config["equilibrium_type"]
        
        print(f"\n{'='*70}")
        print(f"[SIMULATION - {self.name}] 开始仿真 ({eq_type.upper()})")
        print(f"{'='*70}")
        
        for t in years:
            if eq_type == "undersupply":
                result = self.solve_undersupply(t)
                print(f"  [{t}] Δ={result['gap_ratio']:>7.2%} | "
                      f"D'1={result['D_prime_1']:.2e} | P2={result['P2']:.2e} | "
                      f"μ_shift={result['mean_shift']:+.4f}")
            else:
                result = self.solve_oversupply(t)
                print(f"  [{t}] U={result['unemployment_rate']:>7.2%} | "
                      f"c2={result['c2']:.4f} | "
                      f"μ_shift={result['mean_shift']:+.4f}")
            
            self.results.append(result)
        
        return self.results


# ============================================================================
# 模块5: 可视化器
# ============================================================================

class Visualizer:
    """生成核心可视化图表"""
    
    @staticmethod
    def plot_gap_evolution(results_dict, save_path):
        """图1: 人才缺口演化曲线"""
        plt.figure(figsize=(10, 6))
        
        for name in ["Physician", "Chef"]:
            if name in results_dict:
                df = pd.DataFrame(results_dict[name])
                plt.plot(df["year"], df["gap_ratio"] * 100,
                        marker='o', linewidth=2.5, label=name, markersize=8)
        
        plt.axhline(0, color='red', linestyle='--', linewidth=2, alpha=0.7,
                   label='Zero Gap (Supply Meets Demand)')
        plt.xlabel("Year", fontsize=12, fontweight='bold')
        plt.ylabel("Talent Gap Ratio (%)", fontsize=12, fontweight='bold')
        plt.title("AI-Driven Talent Gap Evolution (Undersupply Professions)",
                 fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ 图1已保存: {save_path}")
    
    @staticmethod
    def plot_threshold_unemployment(results_dict, save_path):
        """图2: 就业门槛/失业率曲线"""
        if "Graphic_Designer" not in results_dict:
            return
        
        df = pd.DataFrame(results_dict["Graphic_Designer"])
        
        fig, ax1 = plt.subplots(figsize=(10, 6))
        
        color1 = 'tab:blue'
        ax1.set_xlabel("Year", fontsize=12, fontweight='bold')
        ax1.set_ylabel("Threshold c2", color=color1, fontsize=12, fontweight='bold')
        ax1.plot(df["year"], df["c2"], marker='s', color=color1,
                linewidth=2.5, label="Threshold c2", markersize=8)
        ax1.tick_params(axis='y', labelcolor=color1)
        ax1.axhline(y=df["c1"].iloc[0], color='gray', linestyle='--',
                   label=f"Initial c1={df['c1'].iloc[0]:.2f}")
        
        ax2 = ax1.twinx()
        color2 = 'tab:red'
        ax2.set_ylabel("Unemployment Rate (%)", color=color2, fontsize=12, fontweight='bold')
        ax2.plot(df["year"], df["unemployment_rate"] * 100, marker='^',
                color=color2, linewidth=2.5, label="Unemployment Rate", markersize=8)
        ax2.tick_params(axis='y', labelcolor=color2)
        
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=10)
        
        plt.title("AI Impact on Graphic Designer: Threshold & Unemployment",
                 fontsize=14, fontweight='bold')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ 图2已保存: {save_path}")
    
    @staticmethod
    def plot_distribution_shift(profession_name, solver, years_to_plot, save_path):
        """图3: 能力分布平移对比图"""
        plt.figure(figsize=(12, 6))
        
        mu_pre, sigma_pre = solver.dist.compute_y_distribution(G=None)
        y_range = np.linspace(mu_pre - 4*sigma_pre, mu_pre + 6*sigma_pre, 500)
        plt.plot(y_range, solver.dist.pdf(y_range, G=None),
                linewidth=2.5, label=f"{BASE_YEAR} (AI-Pre)", color='black', linestyle='--')
        
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(years_to_plot)))
        for idx, t in enumerate(years_to_plot):
            G = EmpowermentMatrix.get_matrix(solver.config["delta_A"], LAMBDA, t)
            mu_post, sigma_post = solver.dist.compute_y_distribution(G=G)
            y_range_post = np.linspace(mu_post - 4*sigma_post, mu_post + 6*sigma_post, 500)
            plt.plot(y_range_post, solver.dist.pdf(y_range_post, G=G),
                    linewidth=2, label=f"{t} (μ={mu_post:.2f})", color=colors[idx])
        
        plt.xlabel("Productivity Score (y)", fontsize=12, fontweight='bold')
        plt.ylabel("Probability Density", fontsize=12, fontweight='bold')
        plt.title(f"Ability Distribution Evolution: {profession_name}",
                 fontsize=14, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ 图3已保存: {save_path}")


# ============================================================================
# 主程序
# ============================================================================

def main():
    print("\n" + "="*70)
    print(" "*15 + "第一问: Gen-AI劳动力市场仿真系统")
    print("="*70)
    
    # 初始化求解器
    solvers = {}
    for prof_name in get_profession_list():
        solvers[prof_name] = EquilibriumSolver(prof_name, PROFESSION_CONFIG[prof_name])
    
    # 运行仿真
    years = list(range(SIM_START, SIM_END + 1))
    results = {}
    
    for name, solver in solvers.items():
        results[name] = solver.run_simulation(years)
    
    # 导出CSV
    all_data = []
    for name, res_list in results.items():
        for r in res_list:
            row = {"Profession": name, **r}
            all_data.append(row)
    
    df = pd.DataFrame(all_data)
    csv_path = "/home/claude/MCM_Project/results/question1_simulation_results.csv"
    df.to_csv(csv_path, index=False)
    
    print(f"\n{'='*70}")
    print(f"[EXPORT] CSV文件已保存: {csv_path}")
    print(f"{'='*70}")
    
    # 生成可视化
    print(f"\n{'='*70}")
    print("[VISUALIZATION] 开始生成图表")
    print(f"{'='*70}")
    
    Visualizer.plot_gap_evolution(
        results,
        "/home/claude/MCM_Project/figures/fig1_talent_gap.png"
    )
    
    Visualizer.plot_threshold_unemployment(
        results,
        "/home/claude/MCM_Project/figures/fig2_threshold_unemployment.png"
    )
    
    Visualizer.plot_distribution_shift(
        "Physician",
        solvers["Physician"],
        [2024, 2029, 2035],
        "/home/claude/MCM_Project/figures/fig3_distribution_shift.png"
    )
    
    # 打印核心发现
    print(f"\n{'='*70}")
    print(" "*20 + "核心发现摘要")
    print(f"{'='*70}")
    
    for name, res_list in results.items():
        print(f"\n【{name}】")
        df_prof = pd.DataFrame(res_list)
        
        if "gap_ratio" in df_prof.columns:
            print(f"  • 2024年人才缺口: {df_prof.iloc[0]['gap_ratio']:.2%}")
            print(f"  • 2035年人才缺口: {df_prof.iloc[-1]['gap_ratio']:.2%}")
            print(f"  • 缺口变化: {df_prof.iloc[-1]['gap_ratio'] - df_prof.iloc[0]['gap_ratio']:+.2%}")
        else:
            print(f"  • 2024年失业率: {df_prof.iloc[0]['unemployment_rate']:.2%}")
            print(f"  • 2035年失业率: {df_prof.iloc[-1]['unemployment_rate']:.2%}")
            print(f"  • 门槛提升: c1={df_prof.iloc[0]['c1']:.2f} → c2={df_prof.iloc[-1]['c2']:.2f}")
    
    print(f"\n{'='*70}")
    print(" "*20 + "仿真完成! ✓")
    print(f"{'='*70}\n")
    
    return results, solvers


if __name__ == "__main__":
    results, solvers = main()
