"""
第二问: AI时代教育政策改革决策支持系统

包含两大模块:
1. EnrollmentSolver - 招生规模动态调节
2. CurriculumRecommender - 基于人类杠杆率的课程改革
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple

# 设置美赛论文风格
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 11
plt.rcParams['figure.dpi'] = 300

# ============================================================================
# 全局配置
# ============================================================================

TARGET_ABILITIES = [
    "Oral Comprehension", "Written Comprehension", "Oral Expression",
    "Problem Sensitivity", "Deductive Reasoning", "Inductive Reasoning",
    "Fluency of Ideas", "Visual Color Discrimination", 
    "Finger Dexterity", "Originality"
]

# 缩写版(用于可视化)
ABILITY_ABBR = [
    "Oral Comp.", "Written Comp.", "Oral Expr.",
    "Problem Sens.", "Deductive", "Inductive",
    "Fluency", "Visual Color", "Finger Dex.", "Originality"
]

LAMBDA = np.array([0.67, 0.64, 0.64, 0.64, 0.73, 0.71, 0.61, 0.62, 0.35, 0.52])

# 职业数据
PROFESSION_CONFIG = {
    "Physician": {
        "alpha": np.array([4.88, 5.0, 5.0, 5.62, 5.0, 5.38, 3.88, 2.62, 3.0, 3.62]),
        "importance": np.array([4.25, 4.12, 4.25, 4.38, 4.12, 4.25, 3.25, 2.38, 2.88, 3.0]),
        "delta_A": 0.32,
        "training_years": 8,  # 医学培养周期
        "institution": "Medical School",
        "equilibrium_type": "undersupply"
    },
    "Chef": {
        "alpha": np.array([4.0, 3.25, 4.0, 4.12, 4.12, 3.38, 3.75, 3.12, 3.0, 3.88]),
        "importance": np.array([4.0, 3.5, 4.12, 4.12, 3.88, 3.75, 3.25, 3.0, 3.12, 3.38]),
        "delta_A": 0.05,
        "training_years": 2,  # 烹饪学校培养周期
        "institution": "Culinary School",
        "equilibrium_type": "undersupply"
    },
    "Graphic_Designer": {
        "alpha": np.array([4.0, 3.38, 3.88, 3.38, 3.38, 3.12, 4.0, 3.75, 2.38, 4.0]),
        "importance": np.array([3.62, 3.75, 3.5, 3.12, 3.25, 3.12, 3.88, 3.25, 2.38, 4.0]),
        "delta_A": 0.49,
        "training_years": 4,  # 设计学院培养周期
        "institution": "Art & Design School",
        "equilibrium_type": "oversupply"
    }
}


# ============================================================================
# 模块1: 招生规模动态调节器 (EnrollmentSolver)
# ============================================================================

class EnrollmentSolver:
    """
    招生规模调节决策系统
    
    基于第一问的人才缺口/失业率结果,计算动态招生调整方案
    """
    
    def __init__(self, alpha=1.0, beta=0.5, target_unemployment=0.05):
        """
        初始化招生调节器
        
        参数:
            alpha: 基础调节系数 (控制调整强度)
            beta: AI效率偏置系数 (0-1之间)
            target_unemployment: 目标失业率 (如5%)
        """
        self.alpha = alpha
        self.beta = beta
        self.u_target = target_unemployment
    
    def compute_expansion(self, gap_ratio: float, ai_exposure: float, 
                         training_years: int, current_enrollment: int = 10000) -> Dict:
        """
        计算扩招方案 (供不应求职业)
        
        公式: Δ_add = α · (G_gap + u_target) · (1 - β · K_AI/100) · e^(-T/10)
        
        参数:
            gap_ratio: 人才缺口比例 (如0.10表示10%缺口)
            ai_exposure: AI暴露度 K_AI (0-100)
            training_years: 培养周期 T (年)
            current_enrollment: 当前招生人数
        
        返回:
            包含调整方案的字典
        """
        # AI效率偏置 (AI越强,扩招需求越小)
        ai_efficiency_factor = 1 - self.beta * (ai_exposure * 100) / 100
        
        # 时间惯性因子 (培养周期越长,短期扩招越困难)
        time_inertia = np.exp(-training_years / 10)
        
        # 扩招比例
        expansion_ratio = self.alpha * (gap_ratio + self.u_target) * \
                         ai_efficiency_factor * time_inertia
        
        # 扩招人数
        new_students = int(current_enrollment * expansion_ratio)
        
        return {
            "adjustment_type": "Expansion",
            "gap_ratio": gap_ratio,
            "expansion_ratio": expansion_ratio,
            "new_enrollment": current_enrollment + new_students,
            "added_students": new_students,
            "ai_efficiency_factor": ai_efficiency_factor,
            "time_inertia": time_inertia,
            "recommendation": self._generate_expansion_recommendation(
                new_students, training_years, ai_efficiency_factor
            )
        }
    
    def compute_reduction(self, unemployment_rate: float, ai_exposure: float,
                         training_years: int, current_enrollment: int = 10000) -> Dict:
        """
        计算缩招方案 (供大于求职业)
        
        公式: Δ_cut = α · (u_curr - u_target) · (1 + β · K_AI/100) · e^(-T/10)
        
        参数:
            unemployment_rate: 当前失业率
            ai_exposure: AI暴露度
            training_years: 培养周期
            current_enrollment: 当前招生人数
        
        返回:
            包含调整方案的字典
        """
        # 失业压力
        unemployment_pressure = max(0, unemployment_rate - self.u_target)
        
        # AI加速因子 (AI越强,缩招越果断)
        ai_acceleration = 1 + self.beta * (ai_exposure * 100) / 100
        
        # 时间惯性因子
        time_inertia = np.exp(-training_years / 10)
        
        # 缩招比例
        reduction_ratio = self.alpha * unemployment_pressure * \
                         ai_acceleration * time_inertia
        
        # 缩招人数
        reduced_students = int(current_enrollment * reduction_ratio)
        
        return {
            "adjustment_type": "Reduction",
            "unemployment_rate": unemployment_rate,
            "reduction_ratio": reduction_ratio,
            "new_enrollment": current_enrollment - reduced_students,
            "reduced_students": reduced_students,
            "ai_acceleration": ai_acceleration,
            "time_inertia": time_inertia,
            "recommendation": self._generate_reduction_recommendation(
                reduced_students, unemployment_pressure, ai_acceleration
            )
        }
    
    def _generate_expansion_recommendation(self, added_students, training_years, 
                                          ai_factor) -> str:
        """生成扩招建议文本"""
        if added_students < 500:
            intensity = "moderate"
        elif added_students < 2000:
            intensity = "significant"
        else:
            intensity = "aggressive"
        
        rec = f"Recommend {intensity} expansion (+{added_students} students). "
        
        if training_years > 5:
            rec += "Given long training cycle, consider: "
            rec += "(1) Fast-track programs, (2) International recruitment, "
            rec += "(3) Transitional training for related professions. "
        
        if ai_factor < 0.7:
            rec += "AI's high efficiency gain reduces urgency; "
            rec += "focus on quality over quantity in expansion."
        
        return rec
    
    def _generate_reduction_recommendation(self, reduced_students, 
                                          unemployment_pressure, ai_accel) -> str:
        """生成缩招建议文本"""
        if reduced_students < 500:
            intensity = "mild"
        elif reduced_students < 2000:
            intensity = "moderate"
        else:
            intensity = "substantial"
        
        rec = f"Recommend {intensity} reduction (-{reduced_students} students). "
        
        if unemployment_pressure > 0.15:
            rec += "High unemployment risk detected. "
            rec += "Consider: (1) Career transition programs, "
            rec += "(2) Upskilling to AI-complementary roles. "
        
        if ai_accel > 1.5:
            rec += "AI disruption accelerating; decisive action needed to prevent oversupply."
        
        return rec


# ============================================================================
# 模块2: 课程改革推荐器 (CurriculumRecommender)
# ============================================================================

class CurriculumRecommender:
    """
    基于人类杠杆率的课程能力重组推荐系统
    
    核心逻辑: 识别"重要但AI难以替代"的能力,针对性强化
    """
    
    def __init__(self, profession_name: str, profession_data: Dict):
        """
        初始化课程推荐器
        
        参数:
            profession_name: 职业名称
            profession_data: 职业配置数据
        """
        self.name = profession_name
        self.data = profession_data
        self.importance = profession_data["importance"]
        self.delta_A = profession_data["delta_A"]
    
    def compute_human_leverage(self, year: int = 2035) -> np.ndarray:
        """
        计算人类杠杆率
        
        公式: Lev_j = w_j × (1 - A_jj / A_max)
        
        其中 A_jj 是AI赋能系数 δ_Ak
        
        参数:
            year: 计算年份 (影响AI技术成熟度)
        
        返回:
            10维杠杆率向量
        """
        # 计算AI赋能系数
        time_factor = 1 - np.exp(-0.3 * (year - 2023))
        delta = 1 + self.delta_A * LAMBDA * time_factor
        
        # A_jj 就是 delta (AI对该能力的增强程度)
        A_jj = delta
        A_max = delta.max()
        
        # 人类杠杆率
        leverage = self.importance * (1 - A_jj / A_max)
        
        return leverage
    
    def get_top_abilities(self, n: int = 3, year: int = 2035) -> List[Dict]:
        """
        获取Top-N核心强化能力
        
        参数:
            n: 返回前N项能力
            year: 计算年份
        
        返回:
            排序后的能力列表,每项包含名称、杠杆率、重要性等
        """
        leverage = self.compute_human_leverage(year)
        
        # 排序索引 (从高到低)
        sorted_indices = np.argsort(leverage)[::-1]
        
        top_abilities = []
        for i in range(min(n, 10)):
            idx = sorted_indices[i]
            top_abilities.append({
                "rank": i + 1,
                "ability": TARGET_ABILITIES[idx],
                "leverage_score": leverage[idx],
                "importance": self.importance[idx],
                "ai_empowerment": 1 + self.delta_A * LAMBDA[idx] * \
                                 (1 - np.exp(-0.3 * (year - 2023))),
                "recommendation": self._generate_curriculum_advice(
                    TARGET_ABILITIES[idx], self.name
                )
            })
        
        return top_abilities
    
    def _generate_curriculum_advice(self, ability: str, profession: str) -> str:
        """
        为特定能力生成课程强化建议
        """
        advice_map = {
            "Oral Comprehension": {
                "Physician": "Enhance medical communication courses with simulated patient interviews and cross-cultural health literacy modules.",
                "Chef": "Introduce kitchen communication workshops focusing on order clarification and team coordination under pressure.",
                "Graphic_Designer": "Develop client briefing simulation labs to improve requirement gathering and expectation management."
            },
            "Written Comprehension": {
                "Physician": "Integrate medical literature critical reading into core curriculum; mandate research paper analysis.",
                "Chef": "Add recipe interpretation and culinary research reading assignments to elevate literacy.",
                "Graphic_Designer": "Require design brief analysis projects and creative proposal writing exercises."
            },
            "Oral Expression": {
                "Physician": "Mandatory presentation skills training for case discussions and patient counseling.",
                "Chef": "Implement team leadership and kitchen command voice training modules.",
                "Graphic_Designer": "Establish design pitch workshops with real client presentations and peer critiques."
            },
            "Problem Sensitivity": {
                "Physician": "Expand differential diagnosis training with ambiguous case studies and early symptom recognition drills.",
                "Chef": "Develop quality control problem-spotting exercises and ingredient substitution decision trees.",
                "Graphic_Designer": "Create UX problem identification labs using real-world user testing scenarios."
            },
            "Deductive Reasoning": {
                "Physician": "Strengthen clinical reasoning curriculum with evidence-based medicine frameworks.",
                "Chef": "Integrate systematic troubleshooting for recipe failures and kitchen equipment issues.",
                "Graphic_Designer": "Teach design systems thinking and constraint-based creative problem solving."
            },
            "Inductive Reasoning": {
                "Physician": "Add pattern recognition modules for epidemiology and diagnostic clustering.",
                "Chef": "Develop flavor pairing theory and trend analysis from customer feedback data.",
                "Graphic_Designer": "Introduce design trend forecasting and user behavior pattern analysis courses."
            },
            "Fluency of Ideas": {
                "Physician": "Implement medical innovation workshops and treatment alternative brainstorming sessions.",
                "Chef": "Establish creative recipe development labs with constraint-based challenges.",
                "Graphic_Designer": "Mandate ideation marathons and divergent thinking exercises in conceptual design."
            },
            "Visual Color Discrimination": {
                "Physician": "Enhance diagnostic imaging interpretation training with edge case visual analysis.",
                "Chef": "Add advanced plating aesthetics and visual presentation technique courses.",
                "Graphic_Designer": "Expand color theory to include accessibility, cultural contexts, and brand psychology."
            },
            "Finger Dexterity": {
                "Physician": "Increase surgical simulation hours and fine motor skill precision drills.",
                "Chef": "Intensive knife skills bootcamp and intricate garnishing technique practices.",
                "Graphic_Designer": "Traditional hand-drawing and physical prototyping to maintain tactile creativity."
            },
            "Originality": {
                "Physician": "Foster medical humanities and innovation labs for unconventional treatment approaches.",
                "Chef": "Encourage experimental cuisine and fusion technique exploration projects.",
                "Graphic_Designer": "Implement cross-media creativity workshops and avant-garde design challenges."
            }
        }
        
        # 获取建议,如果没有则返回通用建议
        return advice_map.get(ability, {}).get(
            profession, 
            f"Strengthen {ability} through interdisciplinary projects and real-world case studies."
        )
    
    def generate_curriculum_report(self, year: int = 2035) -> pd.DataFrame:
        """
        生成完整的课程改革报告
        
        返回:
            包含所有10项能力的排序表格
        """
        leverage = self.compute_human_leverage(year)
        
        # 计算AI赋能系数
        time_factor = 1 - np.exp(-0.3 * (year - 2023))
        delta = 1 + self.delta_A * LAMBDA * time_factor
        
        df = pd.DataFrame({
            "Ability": TARGET_ABILITIES,
            "Importance (w_j)": self.importance,
            "AI Empowerment (δ_j)": delta,
            "Human Leverage": leverage,
            "AI Substitution Rate (%)": (delta / delta.max() * 100).round(1),
            "Priority": ["High" if lev > leverage.mean() else "Medium" 
                        if lev > leverage.mean() * 0.7 else "Low" 
                        for lev in leverage]
        })
        
        # 按杠杆率排序
        df = df.sort_values("Human Leverage", ascending=False).reset_index(drop=True)
        df.index = df.index + 1  # 从1开始编号
        
        return df


# ============================================================================
# 模块3: 综合可视化器 (PolicyVisualizer)
# ============================================================================

class PolicyVisualizer:
    """教育政策改革可视化"""
    
    @staticmethod
    def plot_enrollment_adjustments(adjustments: Dict[str, Dict]):
        """
        可视化三个职业的招生调整方案
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("Educational Enrollment Adjustment Recommendations", 
                     fontsize=14, fontweight='bold')
        
        professions = list(adjustments.keys())
        colors = ['#2E86AB', '#A23B72', '#F18F01']
        
        # 左图: 调整比例对比
        adjustments_list = []
        types = []
        for prof in professions:
            adj = adjustments[prof]
            if adj["adjustment_type"] == "Expansion":
                adjustments_list.append(adj["expansion_ratio"] * 100)
                types.append("Expand")
            else:
                adjustments_list.append(-adj["reduction_ratio"] * 100)
                types.append("Reduce")
        
        bars = ax1.barh(professions, adjustments_list, color=colors, 
                       edgecolor='black', linewidth=2)
        ax1.axvline(0, color='red', linestyle='--', linewidth=2, alpha=0.7)
        ax1.set_xlabel('Enrollment Adjustment (%)', fontsize=11, fontweight='bold')
        ax1.set_title('Adjustment Ratio', fontsize=12, fontweight='bold')
        ax1.grid(alpha=0.3, axis='x')
        
        for i, (v, t) in enumerate(zip(adjustments_list, types)):
            ax1.text(v + (2 if v > 0 else -2), i, f'{abs(v):.1f}% ({t})', 
                    va='center', ha='left' if v > 0 else 'right', fontweight='bold')
        
        # 右图: 新招生人数
        current = [10000] * 3  # 假设当前都是10000
        new_enrollment = []
        for prof in professions:
            adj = adjustments[prof]
            if adj["adjustment_type"] == "Expansion":
                new_enrollment.append(adj["new_enrollment"])
            else:
                new_enrollment.append(adj["new_enrollment"])
        
        x = np.arange(len(professions))
        width = 0.35
        
        ax2.bar(x - width/2, current, width, label='Current (2024)', 
               color='gray', edgecolor='black', linewidth=1.5, alpha=0.7)
        ax2.bar(x + width/2, new_enrollment, width, label='Recommended (2035)',
               color=colors, edgecolor='black', linewidth=1.5)
        
        ax2.set_xlabel('Profession', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Enrollment (students)', fontsize=11, fontweight='bold')
        ax2.set_title('Enrollment Comparison', fontsize=12, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels([p.replace("_", "\n") for p in professions])
        ax2.legend(fontsize=10)
        ax2.grid(alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('/home/claude/fig11_enrollment_adjustments.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  ✓ 图11: 招生调整方案已保存")
    
    @staticmethod
    def plot_leverage_heatmap(leverage_data: Dict[str, np.ndarray]):
        """
        绘制人类杠杆率热图
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        
        professions = list(leverage_data.keys())
        data_matrix = np.array([leverage_data[p] for p in professions])
        
        # 绘制热图
        im = ax.imshow(data_matrix, cmap='RdYlGn', aspect='auto')
        
        # 设置刻度
        ax.set_xticks(np.arange(10))
        ax.set_yticks(np.arange(len(professions)))
        ax.set_xticklabels(ABILITY_ABBR, rotation=45, ha='right')
        ax.set_yticklabels([p.replace("_", " ") for p in professions])
        
        # 在每个格子中显示数值
        for i in range(len(professions)):
            for j in range(10):
                value = data_matrix[i, j]
                text_color = 'white' if value < data_matrix.mean() else 'black'
                ax.text(j, i, f'{value:.2f}', ha='center', va='center',
                       fontsize=9, color=text_color, fontweight='bold')
        
        # 标题和颜色条
        ax.set_title("Human Leverage Score: w_j × (1 - A_jj/A_max)\n" + 
                    "Higher = More Important & Less AI-Substitutable",
                    fontsize=13, fontweight='bold', pad=15)
        
        cbar = plt.colorbar(im, ax=ax, orientation='vertical', pad=0.02)
        cbar.set_label('Leverage Score', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('/home/claude/fig12_leverage_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  ✓ 图12: 人类杠杆率热图已保存")
    
    @staticmethod
    def plot_curriculum_priorities(top_abilities_data: Dict[str, List[Dict]]):
        """
        可视化各职业的课程改革优先级
        """
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        fig.suptitle("Curriculum Reform Priorities (Top 3 Abilities per Profession)",
                     fontsize=14, fontweight='bold')
        
        professions = list(top_abilities_data.keys())
        colors = ['#2E86AB', '#A23B72', '#F18F01']
        
        for idx, prof in enumerate(professions):
            ax = axes[idx]
            top3 = top_abilities_data[prof][:3]
            
            abilities = [item["ability"] for item in top3]
            scores = [item["leverage_score"] for item in top3]
            
            bars = ax.barh(range(3), scores, color=colors[idx], 
                          edgecolor='black', linewidth=2)
            
            ax.set_yticks(range(3))
            ax.set_yticklabels([f"#{i+1}: {abilities[i]}" for i in range(3)])
            ax.set_xlabel('Leverage Score', fontsize=10, fontweight='bold')
            ax.set_title(prof.replace("_", " "), fontsize=11, fontweight='bold')
            ax.grid(alpha=0.3, axis='x')
            
            for i, (score, item) in enumerate(zip(scores, top3)):
                ax.text(score + 0.05, i, f'{score:.2f}', va='center', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('/home/claude/fig13_curriculum_priorities.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  ✓ 图13: 课程改革优先级已保存")


# ============================================================================
# 主程序: 综合决策流程
# ============================================================================

def main():
    print("\n" + "="*70)
    print(" "*10 + "第二问: 教育政策改革决策支持系统")
    print("="*70 + "\n")
    
    # 读取第一问的仿真结果
    df_results = pd.read_csv('/home/claude/simulation_results.csv')
    
    # 初始化求解器
    enrollment_solver = EnrollmentSolver(alpha=1.0, beta=0.5, target_unemployment=0.05)
    
    # === 第1步: 招生规模调节 ===
    print("【第1步】招生规模动态调节分析\n")
    
    adjustments = {}
    
    for prof_name, config in PROFESSION_CONFIG.items():
        print(f"{'='*70}")
        print(f"{config['institution']} - {prof_name}")
        print(f"{'='*70}")
        
        # 获取2035年的数据
        prof_data = df_results[
            (df_results['Profession'] == prof_name) & 
            (df_results['year'] == 2035)
        ].iloc[0]
        
        if config["equilibrium_type"] == "undersupply":
            # 供不应求: 扩招
            gap_ratio = prof_data['gap_ratio']
            adjustment = enrollment_solver.compute_expansion(
                gap_ratio=gap_ratio,
                ai_exposure=config["delta_A"],
                training_years=config["training_years"],
                current_enrollment=10000
            )
        else:
            # 供大于求: 缩招
            unemployment = prof_data['unemployment_rate']
            adjustment = enrollment_solver.compute_reduction(
                unemployment_rate=unemployment,
                ai_exposure=config["delta_A"],
                training_years=config["training_years"],
                current_enrollment=10000
            )
        
        adjustments[prof_name] = adjustment
        
        # 打印结果
        print(f"\n调整类型: {adjustment['adjustment_type']}")
        if adjustment['adjustment_type'] == 'Expansion':
            print(f"  人才缺口率: {adjustment['gap_ratio']:.2%}")
            print(f"  AI效率因子: {adjustment['ai_efficiency_factor']:.3f}")
            print(f"  扩招比例: {adjustment['expansion_ratio']:.2%}")
            print(f"  新增学生: {adjustment['added_students']:,} 人")
        else:
            print(f"  失业率: {adjustment['unemployment_rate']:.2%}")
            print(f"  AI加速因子: {adjustment['ai_acceleration']:.3f}")
            print(f"  缩招比例: {adjustment['reduction_ratio']:.2%}")
            print(f"  减少学生: {adjustment['reduced_students']:,} 人")
        
        print(f"  时间惯性: {adjustment['time_inertia']:.3f}")
        print(f"  新招生规模: {adjustment['new_enrollment']:,} 人")
        print(f"\n建议:")
        print(f"  {adjustment['recommendation']}")
        print()
    
    # === 第2步: 课程能力重组 ===
    print(f"\n{'='*70}")
    print("【第2步】基于人类杠杆率的课程改革")
    print(f"{'='*70}\n")
    
    curriculum_reports = {}
    top_abilities_all = {}
    leverage_scores = {}
    
    for prof_name, config in PROFESSION_CONFIG.items():
        print(f"\n{'='*70}")
        print(f"{config['institution']} - {prof_name}")
        print(f"{'='*70}\n")
        
        recommender = CurriculumRecommender(prof_name, config)
        
        # 生成完整报告
        report_df = recommender.generate_curriculum_report(year=2035)
        curriculum_reports[prof_name] = report_df
        
        # 获取Top 3能力
        top3 = recommender.get_top_abilities(n=3, year=2035)
        top_abilities_all[prof_name] = top3
        
        # 保存杠杆率用于可视化
        leverage_scores[prof_name] = recommender.compute_human_leverage(year=2035)
        
        print("Top 3 核心强化能力:\n")
        for item in top3:
            print(f"  【第{item['rank']}名】{item['ability']}")
            print(f"    杠杆得分: {item['leverage_score']:.3f}")
            print(f"    重要性: {item['importance']:.2f}")
            print(f"    AI赋能: {item['ai_empowerment']:.3f}")
            print(f"    课程建议:")
            print(f"      {item['recommendation']}")
            print()
        
        # 导出完整报告
        report_path = f"/home/claude/curriculum_report_{prof_name}.csv"
        report_df.to_csv(report_path, index=True)
        print(f"✓ 完整报告已保存: {report_path}\n")
    
    # === 第3步: 生成可视化 ===
    print(f"\n{'='*70}")
    print("【第3步】生成政策可视化")
    print(f"{'='*70}\n")
    
    PolicyVisualizer.plot_enrollment_adjustments(adjustments)
    PolicyVisualizer.plot_leverage_heatmap(leverage_scores)
    PolicyVisualizer.plot_curriculum_priorities(top_abilities_all)
    
    # === 导出综合决策报告 ===
    print(f"\n{'='*70}")
    print("【导出】综合决策报告")
    print(f"{'='*70}\n")
    
    # 招生调整汇总
    enrollment_summary = []
    for prof_name, adj in adjustments.items():
        enrollment_summary.append({
            "Profession": prof_name,
            "Institution": PROFESSION_CONFIG[prof_name]["institution"],
            "Adjustment_Type": adj["adjustment_type"],
            "Current_Enrollment": 10000,
            "New_Enrollment": adj["new_enrollment"],
            "Change": adj.get("added_students", 0) - adj.get("reduced_students", 0),
            "Recommendation": adj["recommendation"]
        })
    
    df_enrollment = pd.DataFrame(enrollment_summary)
    df_enrollment.to_csv('/home/claude/enrollment_decisions.csv', index=False)
    print("✓ 招生决策汇总: enrollment_decisions.csv")
    
    # 课程改革汇总
    curriculum_summary = []
    for prof_name, top3 in top_abilities_all.items():
        for item in top3:
            curriculum_summary.append({
                "Profession": prof_name,
                "Institution": PROFESSION_CONFIG[prof_name]["institution"],
                "Rank": item["rank"],
                "Ability": item["ability"],
                "Leverage_Score": item["leverage_score"],
                "Recommendation": item["recommendation"]
            })
    
    df_curriculum = pd.DataFrame(curriculum_summary)
    df_curriculum.to_csv('/home/claude/curriculum_decisions.csv', index=False)
    print("✓ 课程改革汇总: curriculum_decisions.csv")
    
    print("\n" + "="*70)
    print(" "*15 + "教育决策支持系统运行完成! ✓")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
