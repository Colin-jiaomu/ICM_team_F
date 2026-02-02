"""
完整参数配置文件
基于真实数据整理 - 2024年美赛ICM准备
"""

import numpy as np

# ============================================================================
# 时间参数
# ============================================================================

BASE_YEAR = 2019      # 能力数据基准年(AI前)
AI_START = 2023       # AI技术爆发年
SIM_START = 2024      # 仿真起始年
SIM_END = 2035        # 仿真结束年

# ============================================================================
# 十维能力配置
# ============================================================================

TARGET_ABILITIES = [
    "Oral Comprehension", "Written Comprehension", "Oral Expression",
    "Problem Sensitivity", "Deductive Reasoning", "Inductive Reasoning",
    "Fluency of Ideas", "Visual Color Discrimination", 
    "Finger Dexterity", "Originality"
]

# AI敏感度向量 (对所有职业通用)
LAMBDA = np.array([0.67, 0.64, 0.64, 0.64, 0.73, 0.71, 0.61, 0.62, 0.35, 0.52])

# 能力评分上限
Y_MAX_SCALE = 7

# ============================================================================
# 职业核心数据
# ============================================================================

PROFESSION_CONFIG = {
    "Physician": {
        # O*NET能力数据
        "alpha": np.array([4.88, 5.0, 5.0, 5.62, 5.0, 5.38, 3.88, 2.62, 3.0, 3.62]),
        "importance": np.array([4.25, 4.12, 4.25, 4.38, 4.12, 4.25, 3.25, 2.38, 2.88, 3.0]),
        "std_error": np.array([0.16, 0.12, 0.16, 0.18, 0.12, 0.16, 0.16, 0.18, 0.12, 0.05]),
        
        # AI参数
        "delta_A": 0.32,  # AI暴露度
        
        # 经济参数
        "wages": {10: 103885, 25: 134693, 50: 233890, 75: 239200, 90: 239200},
        "phi": 0.585,  # 劳动分配率
        "target_avg_output": 147660,
        
        # 生产函数参数 (幂函数 f(y) = a·y^b)
        "production_a": 1.5265,
        "production_b": 2.3283,
        
        # 供需参数
        "M1_M2_ratio": 0.7678,  # 校准为2024年缺口10%
        "eta": 0.96,  # 初始就业率 (TODO: 可能需调整)
        "equilibrium_type": "undersupply",
        
        # 教育参数
        "training_years": 4,  # 医学博士学制 (MD项目,分三阶段)
        "institution": "University of Illinois Chicago (UIC)",
        "institution_abbr": "UIC",
        "program": "Doctor of Medicine (MD)",
        
        # 招生数据 (来自表格)
        "enrollment_history": {
            2019: 4146, 2020: 4155, 2021: 4223,
            2022: 4142, 2023: 4100, 2024: 4159
        },
        "enrollment_2025_forecast": 4268  # 预测值
    },
    
    "Chef": {
        # O*NET能力数据
        "alpha": np.array([4.0, 3.25, 4.0, 4.12, 4.12, 3.38, 3.75, 3.12, 3.0, 3.88]),
        "importance": np.array([4.0, 3.5, 4.12, 4.12, 3.88, 3.75, 3.25, 3.0, 3.12, 3.38]),
        "std_error": np.array([0.19, 0.19, 0.12, 0.12, 0.12, 0.16, 0.16, 0.05, 0.12, 0.18]),
        
        # AI参数
        "delta_A": 0.05,
        
        # 经济参数
        "wages": {10: 32260, 25: 44400, 50: 58920, 75: 76170, 90: 89190},
        "phi": 0.612,
        "target_avg_output": 101312,
        
        # 生产函数参数
        "production_a": 1.0226,
        "production_b": 2.3105,
        
        # 供需参数
        "M1_M2_ratio": 0.90,  # TODO: 需要替换
        "eta": 0.99,
        "equilibrium_type": "undersupply",
        
        # 教育参数
        "training_years": 1.5,  # 15-19个月 ≈ 1.5年
        "institution": "Culinary Institute of America (CIA)",
        "institution_abbr": "CIA",
        "program": "Associate in Occupational Studies (AOS)",
        
        # 招生数据
        "enrollment_history": {
            2019: 3099, 2020: 3231, 2021: 2965,
            2022: 3124, 2023: 3104, 2024: 3147
        },
        "enrollment_2025_forecast": 3180
    },
    
    "Graphic_Designer": {
        # O*NET能力数据
        "alpha": np.array([4.0, 3.38, 3.88, 3.38, 3.38, 3.12, 4.0, 3.75, 2.38, 4.0]),
        "importance": np.array([3.62, 3.75, 3.5, 3.12, 3.25, 3.12, 3.88, 3.25, 2.38, 4.0]),
        "std_error": np.array([0.18, 0.16, 0.19, 0.12, 0.16, 0.12, 0.12, 0.25, 0.18, 0.05]),
        
        # AI参数
        "delta_A": 0.49,
        
        # 经济参数
        "wages": {10: 38376, 25: 42348, 50: 55224, 75: 75600, 90: 94452},
        "phi": 0.648,
        "target_avg_output": 241759,
        
        # 生产函数参数
        "production_a": 41.6334,
        "production_b": 1.5794,
        
        # 供需参数
        "eta": 0.8,
        "equilibrium_type": "oversupply",
        
        # 教育参数
        "training_years": 4,  # 4年制 (180学分)
        "institution": "Savannah College of Art and Design (SCAD)",
        "institution_abbr": "SCAD",
        "program": "Bachelor of Fine Arts (BFA) in Graphic Design",
        
        # 招生数据
        "enrollment_history": {
            2019: 14875, 2020: 15300, 2021: 16000,
            2022: 16689, 2023: 17575, 2024: 18550
        },
        "enrollment_2025_forecast": 19200
    }
}


# ============================================================================
# 教育政策参数
# ============================================================================

ENROLLMENT_POLICY_PARAMS = {
    # 招生调节参数
    "alpha": 1.0,  # 基础调节系数
    "beta": 0.5,   # AI效率偏置系数
    "target_unemployment": 0.05,  # 目标失业率5%
    
    # 当前基准招生规模 (使用2024年数据)
    "baseline_enrollment": {
        "Physician": 4159,
        "Chef": 3147,
        "Graphic_Designer": 18550
    }
}


# ============================================================================
# 课程结构数据 (来自表格)
# ============================================================================

CURRICULUM_STRUCTURE = {
    "UIC": {
        "foundation_theory": 0.46,  # 基础理论课
        "practice_technique": 0.41,  # 实践技能课
        "humanities": 0.08,          # 人文素养课
        "computing_tools": 0.05      # 计算机/数字化工具课
    },
    "CIA": {
        "foundation_theory": 0.05,
        "practice_technique": 0.79,
        "humanities": 0.09,
        "computing_tools": 0.07
    },
    "SCAD": {
        "foundation_theory": 0.17,
        "practice_technique": 0.47,
        "humanities": 0.25,
        "computing_tools": 0.11
    }
}


# ============================================================================
# 辅助函数
# ============================================================================

def get_profession_list():
    """返回职业名称列表"""
    return list(PROFESSION_CONFIG.keys())


def get_institution_mapping():
    """返回职业→学校的映射"""
    return {
        "Physician": "UIC",
        "Chef": "CIA",
        "Graphic_Designer": "SCAD"
    }


def get_enrollment_baseline(year=2024):
    """
    获取基准年招生人数
    
    参数:
        year: 基准年份 (默认2024)
    
    返回:
        字典: {职业: 招生人数}
    """
    baseline = {}
    for prof, config in PROFESSION_CONFIG.items():
        if year in config["enrollment_history"]:
            baseline[prof] = config["enrollment_history"][year]
        else:
            # 使用最接近的年份
            years = sorted(config["enrollment_history"].keys())
            closest_year = min(years, key=lambda y: abs(y - year))
            baseline[prof] = config["enrollment_history"][closest_year]
    
    return baseline


if __name__ == "__main__":
    print("\n" + "="*70)
    print(" "*20 + "参数配置文件加载测试")
    print("="*70 + "\n")
    
    print("职业列表:", get_profession_list())
    print("\n学校映射:", get_institution_mapping())
    print("\n2024年招生基准:", get_enrollment_baseline(2024))
    
    print("\n生产函数参数:")
    for prof in get_profession_list():
        config = PROFESSION_CONFIG[prof]
        print(f"  {prof}: f(y) = {config['production_a']:.4f} · y^{config['production_b']:.4f}")
    
    print("\n课程结构:")
    for inst, structure in CURRICULUM_STRUCTURE.items():
        print(f"  {inst}:")
        for cat, pct in structure.items():
            print(f"    {cat}: {pct:.0%}")
    
    print("\n" + "="*70)
    print("✓ 配置文件加载成功!")
    print("="*70 + "\n")
