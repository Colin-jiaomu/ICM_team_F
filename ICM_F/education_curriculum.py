import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt

# =============================================================================
# 🌈【全局图表美化设置（仅影响显示）】
# =============================================================================

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "figure.figsize": (10, 6)
})

# =============================================================================
# 1. 基础配置
# =============================================================================

ABILITIES = [
    'Oral Comprehension',
    'Written Comprehension',
    'Oral Expression',
    'Problem Sensitivity',
    'Deductive Reasoning',
    'Inductive Reasoning',
    'Fluency of Ideas',
    'Originality',
    'Visualization',
    'Finger Dexterity'
]

AI_START = 2023
AI_YEAR = 2030

MODEL_GROWTH_FACTOR = 1.5
MIN_DEMAND_ALPHA = 0.30
STRUCTURE_LAMBDA = 0.15

# =============================================================================
# 2. 职业数据（完全不变）
# =============================================================================

PROFESSION_DATA = {
    "Physician": {
        "id": "29-1216.00",
        "alpha": np.array([4.88, 5.0, 5.0, 5.62, 5.0, 5.38, 3.88, 2.62, 3.0, 3.62]),
        "importance": np.array([4.25, 4.12, 4.25, 4.38, 4.12, 4.25, 3.25, 2.38, 2.88, 3.0]),
        "std_error": np.array([0.16, 0.12, 0.16, 0.18, 0.12, 0.16, 0.16, 0.18, 0.12, 0.05]),
        "delta_A": 0.32,
        "formation_factor": 1.6
    },
    "Chef": {
        "id": "35-1011.00",
        "alpha": np.array([4.0, 3.25, 4.0, 4.12, 4.12, 3.38, 3.75, 3.12, 3.0, 3.88]),
        "importance": np.array([4.0, 3.5, 4.12, 4.12, 3.88, 3.75, 3.25, 3.0, 3.12, 3.38]),
        "std_error": np.array([0.19, 0.19, 0.12, 0.12, 0.12, 0.16, 0.16, 0.05, 0.12, 0.18]),
        "delta_A": 0.05,
        "formation_factor": 1.35
    },
    "Graphic_Designer": {
        "id": "27-1024.00",
        "alpha": np.array([4.0, 3.38, 3.88, 3.38, 3.38, 3.12, 4.0, 3.75, 2.38, 4.0]),
        "importance": np.array([3.62, 3.75, 3.5, 3.12, 3.25, 3.12, 3.88, 3.25, 2.38, 4.0]),
        "std_error": np.array([0.18, 0.16, 0.19, 0.12, 0.16, 0.12, 0.12, 0.25, 0.18, 0.05]),
        "delta_A": 0.49,
        "formation_factor": 1.5
    }
}

PROFESSION_DISPLAY_NAME = {
    "Physician": "General Internal Medicine Physicians",
    "Chef": "Chefs and Head Cooks",
    "Graphic_Designer": "Graphic Designers"
}

# =============================================================================
# 3–6. 建模与优化（完全不变）
# =============================================================================

class EmpowermentMatrix:
    @staticmethod
    def compute_delta(delta_A, lambda_vec, t, ai_start=AI_START):
        if t < ai_start:
            return np.ones(10)
        time_factor = 1 - np.exp(-0.3 * (t - ai_start))
        return 1 + delta_A * lambda_vec * time_factor

    @staticmethod
    def get_matrix(delta_A, lambda_vec, t):
        return np.diag(EmpowermentMatrix.compute_delta(delta_A, lambda_vec, t))


def infer_student_ability(profession):
    data = PROFESSION_DATA[profession]
    lambda_vec = data["importance"] / data["importance"].sum()
    G = EmpowermentMatrix.get_matrix(data["delta_A"], lambda_vec, AI_YEAR)
    alpha_ai = np.clip(G @ data["alpha"], 1.0, 6.5)
    student = alpha_ai / data["formation_factor"]
    return np.clip(student, 1.0, 6.5), data["importance"]


def apply_education(student, ratio):
    growth = ratio * (MODEL_GROWTH_FACTOR - 1)
    return np.clip(student * (1 + growth), 1.0, 6.5)


def optimize_education(student, importance):
    w = importance / importance.sum()
    demand_min = w * MIN_DEMAND_ALPHA
    remaining = 1 - MIN_DEMAND_ALPHA
    uniform = np.ones(len(student)) / len(student)

    def objective(x):
        x = x / x.sum()
        ratio = demand_min + remaining * x
        educated = apply_education(student, ratio)
        score = np.dot(educated, w)
        penalty = STRUCTURE_LAMBDA * np.sum((ratio - uniform) ** 2)
        return -(score - penalty)

    res = minimize(
        objective,
        np.ones(len(student)) / len(student),
        method="SLSQP",
        bounds=[(0.01, 1)] * len(student),
        constraints={"type": "eq", "fun": lambda x: np.sum(x) - 1}
    )

    return (demand_min + remaining * res.x / res.x.sum()) * 100

# =============================================================================
# 7. 原始课程能力比例（仅用于对比）
# =============================================================================

CURRICULUM_RATIOS = {
    "Chef": np.array([10, 12, 8, 15, 10, 12, 10, 11, 10, 12]),
    "Physician": np.array([13, 15, 12, 14, 13, 12, 5, 12, 8, 6]),
    "Graphic_Designer": np.array([9, 10, 10, 8, 8, 10, 15, 14, 16, 10])
}

# =============================================================================
# 8. 原比例 vs 最优比例 —— 柱状对比图（仅展示）
# =============================================================================

def plot_bar_comparison(original_ratio, optimal_ratio, profession_key):
    display_name = PROFESSION_DISPLAY_NAME.get(profession_key, profession_key)

    x = np.arange(len(ABILITIES))
    width = 0.38

    fig, ax = plt.subplots()

    bars1 = ax.bar(
        x - width / 2,
        original_ratio,
        width,
        label="Curriculum Allocation",
        color="#4E79A7"
    )

    bars2 = ax.bar(
        x + width / 2,
        optimal_ratio,
        width,
        label="AI-Optimized Allocation",
        color="#E15759"
    )

    ax.set_ylabel("Percentage (%)")
    ax.set_title(
        f"{display_name}\nCurriculum vs AI-Optimized Ability Allocation ({AI_YEAR})",
        pad=15
    )

    ax.set_xticks(x)
    ax.set_xticklabels(ABILITIES, rotation=35, ha="right")

    ax.legend(frameon=False)
    ax.set_ylim(0, max(original_ratio.max(), optimal_ratio.max()) + 6)

    plt.tight_layout()
    plt.show()

# =============================================================================
# 9. 程序入口
# =============================================================================

if __name__ == "__main__":

    print("\n请选择职业进行能力结构对比：")
    keys = list(PROFESSION_DATA.keys())

    for i, k in enumerate(keys, 1):
        print(f"{i}. {PROFESSION_DISPLAY_NAME[k]}")

    choice = int(input("请输入编号（1-3）：").strip())
    profession = keys[choice - 1]

    curriculum_ratio = CURRICULUM_RATIOS[profession]
    student, importance = infer_student_ability(profession)
    optimal_ratio = optimize_education(student, importance)

    plot_bar_comparison(curriculum_ratio, optimal_ratio, profession)

