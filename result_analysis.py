#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Problem3结果汇总分析
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def analyze_problem3_results():
    """分析Problem3的结果"""
    print("=" * 80)
    print("🎯 Problem3 复杂裂隙定量分析 - 完整结果汇总")
    print("=" * 80)
    
    # 读取结果文件
    df = pd.read_csv('Problem3/results/table2_complex_crack_results.csv')
    
    # 转换数值列
    df['振幅R(mm)'] = df['振幅R(mm)'].astype(float)
    df['周期P(mm)'] = df['周期P(mm)'].astype(float)
    df['JRC值'] = df['JRC值'].astype(float)
    
    # 基本统计
    print("\n📊 总体统计摘要:")
    print(f"✅ 成功处理图像数量: {df['图像编号'].nunique()} 张")
    print(f"🔍 检测到的裂隙总数: {len(df)} 条")
    print(f"📈 平均JRC值: {df['JRC值'].mean():.2f}")
    print(f"🏆 最高JRC值: {df['JRC值'].max():.2f}")
    print(f"📊 JRC值标准差: {df['JRC值'].std():.2f}")
    
    # JRC等级统计
    jrc_ranges = [(0, 10), (10, 20), (20, 40), (40, 60), (60, 80), (80, 100), (100, 120)]
    range_labels = ['极低(0-10)', '低(10-20)', '中低(20-40)', '中等(40-60)', 
                    '中高(60-80)', '高(80-100)', '极高(100+)']
    
    jrc_counts = []
    for low, high in jrc_ranges:
        count = ((df['JRC值'] >= low) & (df['JRC值'] < high)).sum()
        jrc_counts.append(count)
    
    # 最后一个区间包含边界
    jrc_counts[-1] = (df['JRC值'] >= 100).sum()
    
    print(f"\n🎖️ JRC粗糙度等级分布:")
    for label, count in zip(range_labels, jrc_counts):
        percentage = count / len(df) * 100
        print(f"{label}: {count} 条 ({percentage:.1f}%)")
    
    print(f"\n🏆 各图像最佳裂隙详情:")
    print("-" * 80)
    print(f"{'图像':<8} {'振幅R(mm)':<10} {'周期P(mm)':<10} {'JRC值':<8} {'粗糙度等级':<12}")
    print("-" * 80)
    
    for img in sorted(df['图像编号'].unique()):
        img_data = df[df['图像编号'] == img]
        # 找到该图像JRC值最高的裂隙
        best_idx = img_data['JRC值'].idxmax()
        best = df.loc[best_idx]
        
        # 判断粗糙度等级
        jrc_val = best['JRC值']
        if jrc_val >= 100:
            roughness = "极高粗糙度"
        elif jrc_val >= 80:
            roughness = "高粗糙度"
        elif jrc_val >= 60:
            roughness = "中高粗糙度"
        elif jrc_val >= 40:
            roughness = "中等粗糙度"
        elif jrc_val >= 20:
            roughness = "中低粗糙度"
        elif jrc_val >= 10:
            roughness = "低粗糙度"
        else:
            roughness = "极低粗糙度"
        
        print(f"{best['图像编号']:<8} {best['振幅R(mm)']:<10.2f} {best['周期P(mm)']:<10.2f} "
              f"{best['JRC值']:<8.2f} {roughness:<12}")
    
    print("-" * 80)
    
    # 重点图像分析
    key_images = ['图3-1', '图3-2', '图3-3']
    print(f"\n🌟 重点图像分析 (竞赛要求):")
    print("-" * 60)
    
    for img in key_images:
        if img in df['图像编号'].values:
            img_data = df[df['图像编号'] == img]
            best_idx = img_data['JRC值'].idxmax()
            best = df.loc[best_idx]
            
            # 评级
            jrc = best['JRC值']
            if jrc >= 80:
                rating = "⭐⭐⭐⭐⭐ 极高粗糙度"
            elif jrc >= 60:
                rating = "⭐⭐⭐⭐ 高粗糙度"
            elif jrc >= 40:
                rating = "⭐⭐⭐ 中等粗糙度"
            else:
                rating = "⭐⭐ 中低粗糙度"
            
            print(f"🎯 {img}:")
            print(f"   振幅 R = {best['振幅R(mm)']:.2f} mm")
            print(f"   周期 P = {best['周期P(mm)']:.2f} mm")
            print(f"   相位 β = {float(best['相位β(rad)']):.3f} rad")
            print(f"   中心线 C = {float(best['中心线位置C(mm)']):.2f} mm")
            print(f"   JRC粗糙度 = {best['JRC值']:.2f} {rating}")
            print(f"   裂隙编号: {best['裂隙编号']}")
            print()
    
    # 参数相关性分析
    print(f"🔧 参数相关性分析:")
    correlation_R_JRC = df['振幅R(mm)'].corr(df['JRC值'])
    correlation_P_JRC = df['周期P(mm)'].corr(df['JRC值'])
    
    print(f"• 振幅R与JRC的相关性: {correlation_R_JRC:.3f}")
    print(f"• 周期P与JRC的相关性: {correlation_P_JRC:.3f}")
    
    # 采样方法影响分析
    print(f"\n📊 JRC分布特征:")
    print(f"• 平均JRC = {df['JRC值'].mean():.2f}")
    print(f"• 中位数JRC = {df['JRC值'].median():.2f}")
    print(f"• JRC范围: {df['JRC值'].min():.2f} - {df['JRC值'].max():.2f}")
    print(f"• 变异系数: {df['JRC值'].std()/df['JRC值'].mean():.3f}")
    
    # 巴顿标准对比
    barton_ranges = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10), 
                     (10, 12), (12, 14), (14, 16), (16, 18), (18, 20)]
    
    # 由于我们的JRC值较高，需要扩展范围
    extended_ranges = barton_ranges + [(20, 40), (40, 60), (60, 80), (80, 100), (100, 120)]
    extended_labels = [f'{r[0]}-{r[1]}' for r in extended_ranges]
    
    print(f"\n🔬 巴顿标准扩展对比:")
    for i, (low, high) in enumerate(extended_ranges):
        if i < len(extended_ranges) - 1:
            count = ((df['JRC值'] >= low) & (df['JRC值'] < high)).sum()
        else:
            count = (df['JRC值'] >= low).sum()
        
        if count > 0:
            percentage = count / len(df) * 100
            print(f"• JRC {extended_labels[i]}: {count} 条 ({percentage:.1f}%)")
    
    print(f"\n📁 生成文件清单:")
    print("✅ 数据文件:")
    print("   • table2_complex_crack_results.csv - 完整表2结果")
    print("✅ 可视化文件:")
    for i in range(1, 12):
        if i <= 9:
            img_name = f"图3-{i}"
        elif i == 10:
            img_name = f"图3-{i}"
        else:
            img_name = f"图3-{i}"
        print(f"   • beautiful_analysis_{img_name}.png/.pdf - 美观分析图表")
    
    print(f"\n🎊 Problem3 分析完成！")
    print("=" * 80)

if __name__ == "__main__":
    analyze_problem3_results()




