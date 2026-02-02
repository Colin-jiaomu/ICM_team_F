"""
真实敏感性分析 - 使用实际积分计算
"""
import sys
sys.path.append('/home/claude/MCM_Project/config')
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.stats import norm
from config_final import *

plt.rcParams['font.family'] = 'serif'
plt.rcParams['figure.dpi'] = 300

def sensitivity_ai_exposure():
    """AI暴露度敏感性分析"""
    exposure_values = np.linspace(0, 1, 15)
    year = 2035
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Physician
    results_p = []
    for delta_A in exposure_values:
        config = PROFESSION_CONFIG["Physician"]
        alpha, importance, std_error = config["alpha"], config["importance"], config["std_error"]
        a, b = config["production_a"], config["production_b"]
        
        mu_pre = importance @ alpha
        sigma_pre = np.sqrt(np.sum((importance**2) * (std_error**2)))
        c1 = norm.ppf(1 - config["eta"], mu_pre, sigma_pre)
        y_max = 7 * np.sum(importance)
        
        # AI前
        D1 = quad(lambda y: a*(y**b)*norm.pdf(y, mu_pre, sigma_pre) if y>0 else 0,
                 c1, y_max, limit=100)[0]
        
        # AI后
        time_factor = 1 - np.exp(-0.3 * (year - 2023))
        delta = 1 + delta_A * LAMBDA * time_factor
        mu_post = importance @ (delta * alpha)
        sigma_post = np.sqrt(np.sum((importance**2) * (delta**2) * (std_error**2)))
        
        P2 = quad(lambda y: a*(y**b)*norm.pdf(y, mu_post, sigma_post) if y>0 else 0,
                 c1, y_max, limit=100)[0]
        
        D_prime = D1 / config["M1_M2_ratio"]
        gap = (D_prime - P2) / D_prime
        results_p.append(gap * 100)
    
    ax1.plot(exposure_values, results_p, 'o-', linewidth=2.5, color='#2E86AB', markersize=7)
    ax1.axhline(0, color='red', linestyle='--', linewidth=2, alpha=0.7)
    ax1.axvline(0.32, color='gray', linestyle=':', linewidth=2, label='Actual (0.32)')
    ax1.fill_between(exposure_values, 0, results_p, alpha=0.2, color='#2E86AB')
    ax1.set_xlabel('AI Exposure (ΔA)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Talent Gap (%)', fontsize=11, fontweight='bold')
    ax1.set_title('Physician: AI Exposure Sensitivity', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(alpha=0.3)
    
    # Designer
    results_d = []
    for delta_A in exposure_values:
        config = PROFESSION_CONFIG["Graphic_Designer"]
        alpha, importance, std_error = config["alpha"], config["importance"], config["std_error"]
        a, b = config["production_a"], config["production_b"]
        
        mu_pre = importance @ alpha
        sigma_pre = np.sqrt(np.sum((importance**2) * (std_error**2)))
        c1 = norm.ppf(1 - config["eta"], mu_pre, sigma_pre)
        y_max = 7 * np.sum(importance)
        
        D_pre = quad(lambda y: a*(y**b)*norm.pdf(y, mu_pre, sigma_pre) if y>0 else 0,
                    0, y_max, limit=100)[0]
        
        time_factor = 1 - np.exp(-0.3 * (year - 2023))
        delta = 1 + delta_A * LAMBDA * time_factor
        mu_post = importance @ (delta * alpha)
        sigma_post = np.sqrt(np.sum((importance**2) * (delta**2) * (std_error**2)))
        
        # 简化:用CDF近似失业率
        u_rate = norm.cdf(c1 + (mu_post - mu_pre) * 0.8, mu_post, sigma_post)
        results_d.append(u_rate * 100)
    
    ax2.plot(exposure_values, results_d, 's-', linewidth=2.5, color='#F18F01', markersize=7)
    ax2.axvline(0.49, color='gray', linestyle=':', linewidth=2, label='Actual (0.49)')
    ax2.fill_between(exposure_values, 0, results_d, alpha=0.2, color='#F18F01')
    ax2.set_xlabel('AI Exposure (ΔA)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Unemployment Rate (%)', fontsize=11, fontweight='bold')
    ax2.set_title('Designer: AI Exposure Sensitivity', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/home/claude/MCM_Project/figures/sensitivity_ai_exposure.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ AI暴露度敏感性分析完成")

if __name__ == "__main__":
    sensitivity_ai_exposure()
