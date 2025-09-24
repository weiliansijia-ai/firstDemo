#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
论文插图生成脚本
2025年中国研究生数学建模竞赛C题 - Problem3

读取 analysis_results.pkl 文件，生成独立的、干净的、适合论文的图表。
"""

import numpy as np
import cv2
import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import warnings
import pickle
from scipy import interpolate # Added import for interpolate

warnings.filterwarnings('ignore')

# --- 全局样式配置 ---
plt.rcParams['font.sans-serif'] = ['DengXian', 'Source Han Sans CN', 'Source Han Sans SC', 'Microsoft YaHei UI', 'SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 14
plt.rcParams['figure.titlesize'] = 18
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 14

COLORS = {
    'primary': '#2E86AB', 'secondary': '#A23B72', 'accent': '#F18F01',
    'success': '#10B981', 'warning': '#F59E0B', 'bg_light': '#F8FAFC',
}

SAVE_PATH = "final_result_3/results/paper_figures/"

# --- 绘图辅助函数 ---

def save_plot(fig, ax, image_name, plot_name):
    """保存单个图表"""
    # 检查是否为极坐标图，极坐标图没有常规的spines
    if not isinstance(ax, plt.PolarAxes):
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    fig.tight_layout()
    filename = os.path.join(SAVE_PATH, f"{image_name}_{plot_name}.png")
    fig.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {filename}")

# --- 独立绘图函数 ---

def plot_original_image(result):
    fig, ax = plt.subplots(figsize=(8, 6))
    image_path = result['original_image_path']
    try:
        image_data = np.fromfile(image_path, dtype=np.uint8)
        original_image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
        ax.imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
    except:
        ax.text(0.5, 0.5, 'Image not found', ha='center', va='center')
    ax.set_title(f"Original Image: {result['image_name']}")
    ax.axis('off')
    save_plot(fig, ax, result['image_name'], "01_original_image")

def plot_crack_fit(result, crack, crack_index):
    fig, ax = plt.subplots(figsize=(10, 6))
    x_data, y_data = crack['coords']
    
    # Re-create fitted data if not present
    def sinusoidal_func(x, R, P, beta, C): return R * np.sin(2 * np.pi * x / P + beta) + C
    popt = [crack['R'], crack['P'], crack['beta'], crack['C']]
    y_fitted = sinusoidal_func(x_data, *popt)

    ax.plot(x_data, y_data, 'o', alpha=0.5, markersize=3, color='lightblue', label='Contour Points')
    ax.plot(x_data, y_fitted, '-', linewidth=2.5, color=COLORS['primary'], label='Sinusoidal Fit')
    
    title = f"Crack {crack_index+1} Fit (R²={crack['r_squared']:.3f})"
    ax.set_title(title)
    ax.set_xlabel('Circumferential Position (pixels)')
    ax.set_ylabel('Axial Position (pixels)')
    ax.legend()
    ax.invert_yaxis() # Match image coordinates
    save_plot(fig, ax, result['image_name'], f"02_crack_{crack_index+1}_fit")

def plot_jrc_comparison(result, crack, crack_index):
    fig, ax = plt.subplots(figsize=(8, 6))
    methods = ['uniform_50', 'uniform_100', 'uniform_200', 'adaptive', 'original']
    jrc_values = [crack.get(m, 0) or 0 for m in methods]
    method_labels = ['Uniform (50)', 'Uniform (100)', 'Uniform (200)', 'Adaptive', 'Original']
    
    bars = ax.bar(method_labels, jrc_values, color=[COLORS['primary'], COLORS['accent'], COLORS['success'], COLORS['warning'], COLORS['secondary']], alpha=0.8)
    for bar, value in zip(bars, jrc_values):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1, f'{value:.1f}', ha='center', va='bottom')

    ax.set_ylabel('JRC Value')
    ax.set_title(f"Crack {crack_index+1}: JRC Comparison by Sampling Method")
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    save_plot(fig, ax, result['image_name'], f"03_crack_{crack_index+1}_jrc_comparison")

def plot_density_impact(result, crack, crack_index):
    fig, ax = plt.subplots(figsize=(8, 6))
    x_data, y_data = crack.get('coords', ([], []))
    if len(x_data) == 0: return

    densities = [20, 50, 100, 150, 200, 300, 400]
    jrc_vs_density = []
    # Re-calculate JRC for different densities
    analyzer = SimplifiedComplexCrackAnalyzer() # Create a dummy analyzer to access calculation methods
    for density in densities:
        jrc_val = analyzer._calculate_jrc_uniform_sampling(x_data, y_data, density)
        jrc_vs_density.append(jrc_val if jrc_val is not None else 0)

    ax.plot(densities, jrc_vs_density, 'o-', linewidth=2, color=COLORS['primary'])
    ax.set_xlabel('Number of Sampling Points')
    ax.set_ylabel('JRC Value')
    ax.set_title(f"Crack {crack_index+1}: Impact of Sampling Density on JRC")
    save_plot(fig, ax, result['image_name'], f"04_crack_{crack_index+1}_density_impact")

def plot_radar_chart(result):
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={'projection': 'polar'})
    params = ['Amplitude R', 'Period P', 'Fit Quality R²', 'JRC Value']
    
    for i, crack in enumerate(result['crack_results']):
        r_norm = min(crack['R'] / 100, 1.0)
        p_norm = min(crack['P'] / 300, 1.0)
        rsq_norm = crack['r_squared']
        jrc_norm = min(crack.get('jrc_best', 0) / 20, 1.0)
        values = [r_norm, p_norm, rsq_norm, jrc_norm]
        
        angles = np.linspace(0, 2*np.pi, len(params), endpoint=False).tolist()
        values += values[:1]
        angles += angles[:1]
        
        colors = [COLORS['primary'], COLORS['accent'], COLORS['success']]
        ax.plot(angles, values, 'o-', linewidth=2, label=f'Crack {i+1}', color=colors[i % len(colors)])
        ax.fill(angles, values, alpha=0.1, color=colors[i % len(colors)])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(params)
    ax.set_ylim(0, 1)
    ax.set_title('Crack Parameter Comparison', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    save_plot(fig, ax, result['image_name'], "05_parameter_radar_chart")

# --- 主函数 ---

def main():
    """主函数：加载结果并生成所有图表"""
    print("="*80)
    print("📄 论文插图生成脚本")
    print("="*80)

    pickle_path = "../new_problem3/results/analysis_results.pkl"
    if not os.path.exists(pickle_path):
        print(f"❌ 错误: 未找到分析结果文件 '{pickle_path}'")
        print("请先运行 'simplified_complex_crack_analyzer.py' 脚本进行计算。")
        return

    with open(pickle_path, 'rb') as f:
        all_results = pickle.load(f)
    
    print(f"✅ 成功加载 {len(all_results)} 张图像的分析结果。")
    os.makedirs(SAVE_PATH, exist_ok=True)
    print(f"📂 图表将保存到: {SAVE_PATH}")

    # 为每张图像生成独立的图表
    for image_name, result in all_results.items():
        if not result['success'] or not result['crack_results']:
            print(f"\n⏭️ 跳过图像 {image_name} (无有效裂隙数据)")
            continue
        
        print(f"\n🎨 开始为图像 {image_name} 生成图表...")
        
        # 1. 原始图像
        plot_original_image(result)
        
        # 2. 雷达图 (一张图对比所有裂隙)
        plot_radar_chart(result)

        # 3. 为每条裂隙生成详细图表
        for i, crack in enumerate(result['crack_results']):
            # 裂隙拟合图
            plot_crack_fit(result, crack, i)
            # JRC对比图
            plot_jrc_comparison(result, crack, i)
            # 采样密度影响图
            plot_density_impact(result, crack, i)

    print("\n" + "="*80)
    print("🎉 所有图表生成完毕！")
    print("="*80)

# Re-define the class to access its methods for recalculation
class SimplifiedComplexCrackAnalyzer:
    def _calculate_jrc_uniform_sampling(self, x_data, y_data, n_points):
        try:
            if len(x_data) < 5: return None
            unique_indices = np.unique(x_data, return_index=True)[1]
            x_unique, y_unique = x_data[unique_indices], y_data[unique_indices]
            if len(x_unique) < 5: return None
            sort_indices = np.argsort(x_unique)
            x_sorted, y_sorted = x_data[sort_indices], y_data[sort_indices]
            x_uniform = np.linspace(x_sorted.min(), x_sorted.max(), n_points)
            f = interpolate.interp1d(x_sorted, y_sorted, kind='linear', fill_value='extrapolate')
            y_uniform = f(x_uniform)
            z2 = self._calculate_z2_parameter(x_uniform, y_uniform)
            if z2 > 0: return max(0, 51.85 * (z2 ** 0.6) - 10.37)
        except:
            return None
    def _calculate_z2_parameter(self, x_data, y_data):
        try:
            if len(x_data) < 2: return 0
            slopes = []
            for i in range(len(x_data) - 1):
                dx, dy = x_data[i+1] - x_data[i], y_data[i+1] - y_data[i]
                if abs(dx) > 1e-10: slopes.append((dy / dx) ** 2)
            return np.sqrt(np.mean(slopes)) if slopes else 0
        except:
            return 0

if __name__ == "__main__":
    main()
