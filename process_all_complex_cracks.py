"""
问题3：处理附件3中的所有复杂裂隙图像
完整的JRC粗糙度分析与采样方法比较
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.interpolate import interp1d, UnivariateSpline
import pandas as pd
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 钻孔参数
BOREHOLE_DIAMETER = 30.0  # mm
BOREHOLE_CIRCUMFERENCE = np.pi * BOREHOLE_DIAMETER  # 约94.25mm

def load_image_safely(image_path):
    """安全地加载图像"""
    try:
        path = Path(image_path)
        if path.exists():
            with open(path, 'rb') as f:
                img_data = f.read()
            img_array = np.frombuffer(img_data, np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            return img
        else:
            return None
    except Exception as e:
        print(f"读取图像失败: {image_path}, 错误: {e}")
        return None

def advanced_preprocessing_for_complex_cracks(img):
    """专门用于复杂裂隙的高级预处理"""
    if img is None:
        return None
    
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    
    # 多尺度高斯模糊去噪
    blur1 = cv2.GaussianBlur(gray, (3, 3), 0.5)
    blur2 = cv2.GaussianBlur(gray, (5, 5), 1.0)
    
    # 多尺度对比度增强
    clahe1 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    clahe2 = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(16,16))
    
    enhanced1 = clahe1.apply(blur1)
    enhanced2 = clahe2.apply(blur2)
    
    # 多种边缘检测方法
    edges_canny1 = cv2.Canny(enhanced1, 20, 60, apertureSize=3)
    edges_canny2 = cv2.Canny(enhanced2, 30, 90, apertureSize=3)
    
    sobelx = cv2.Sobel(enhanced1, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(enhanced1, cv2.CV_64F, 0, 1, ksize=3)
    edges_sobel = np.sqrt(sobelx**2 + sobely**2)
    edges_sobel = np.uint8(edges_sobel / edges_sobel.max() * 255)
    edges_sobel = cv2.threshold(edges_sobel, 40, 255, cv2.THRESH_BINARY)[1]
    
    edges_laplacian = cv2.Laplacian(enhanced1, cv2.CV_64F, ksize=3)
    edges_laplacian = np.uint8(np.absolute(edges_laplacian))
    edges_laplacian = cv2.threshold(edges_laplacian, 30, 255, cv2.THRESH_BINARY)[1]
    
    # 组合所有边缘
    combined_edges = cv2.bitwise_or(edges_canny1, edges_canny2)
    combined_edges = cv2.bitwise_or(combined_edges, edges_sobel)
    combined_edges = cv2.bitwise_or(combined_edges, edges_laplacian)
    
    # 形态学操作优化
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 5))
    combined_edges = cv2.morphologyEx(combined_edges, cv2.MORPH_CLOSE, kernel_close)
    
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    combined_edges = cv2.morphologyEx(combined_edges, cv2.MORPH_OPEN, kernel_open)
    
    return combined_edges, enhanced1

def extract_complex_crack_contours(edges_img, min_length=15):
    """提取复杂裂隙轮廓"""
    contours, hierarchy = cv2.findContours(edges_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    
    valid_contours = []
    for contour in contours:
        arc_length = cv2.arcLength(contour, False)
        
        if arc_length > min_length:
            contour_points = contour.reshape(-1, 2)
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = max(w, h) / max(min(w, h), 1)
            
            if aspect_ratio > 1.1 and len(contour_points) > 8:
                valid_contours.append({
                    'points': contour_points,
                    'length': arc_length,
                    'bbox': (x, y, w, h),
                    'aspect_ratio': aspect_ratio
                })
    
    return valid_contours

def sinusoidal_function(x, R, P, beta, C):
    """正弦函数模型"""
    return R * np.sin(2 * np.pi * x / P + beta) + C

def fit_sinusoidal_to_complex_crack(contour_data, image_width=None):
    """为复杂裂隙拟合正弦模型"""
    points = contour_data['points']
    
    if len(points) < 10:
        return None
    
    points = points[np.argsort(points[:, 0])]
    x_data = points[:, 0]
    y_data = points[:, 1]
    
    try:
        y_center = np.median(y_data)
        y_range = np.max(y_data) - np.min(y_data)
        y_amplitude = y_range / 2
        
        x_range = np.max(x_data) - np.min(x_data)
        estimated_period = max(x_range, BOREHOLE_CIRCUMFERENCE * 0.3)
        
        initial_guesses = [
            [y_amplitude, estimated_period, 0, y_center],
            [y_amplitude * 0.5, estimated_period * 2, np.pi, y_center],
            [y_amplitude * 1.5, estimated_period * 0.7, np.pi/2, y_center]
        ]
        
        best_result = None
        best_r2 = -1
        
        for initial_guess in initial_guesses:
            try:
                bounds = (
                    [0.1, 20, -2*np.pi, np.min(y_data) - y_range],
                    [y_range * 5, image_width * 3 if image_width else 1000, 2*np.pi, np.max(y_data) + y_range]
                )
                
                popt, pcov = curve_fit(
                    sinusoidal_function,
                    x_data,
                    y_data,
                    p0=initial_guess,
                    bounds=bounds,
                    maxfev=5000
                )
                
                y_pred = sinusoidal_function(x_data, *popt)
                ss_res = np.sum((y_data - y_pred) ** 2)
                ss_tot = np.sum((y_data - np.mean(y_data)) ** 2)
                
                if ss_tot > 0:
                    r_squared = 1 - (ss_res / ss_tot)
                    if r_squared > best_r2:
                        best_r2 = r_squared
                        rmse = np.sqrt(np.mean((y_data - y_pred) ** 2))
                        best_result = {
                            'R': abs(popt[0]),
                            'P': abs(popt[1]),
                            'beta': popt[2] % (2*np.pi),
                            'C': popt[3],
                            'r_squared': r_squared,
                            'rmse': rmse,
                            'fitted_points': (x_data, y_pred)
                        }
            except:
                continue
        
        if best_result:
            return best_result
    except:
        pass
    
    # 如果拟合失败，返回基础几何参数
    return {
        'R': y_range / 2,
        'P': x_range,
        'beta': 0,
        'C': y_center,
        'r_squared': 0,
        'rmse': float('inf'),
        'fitted_points': (x_data, np.full_like(x_data, y_center))
    }

def calculate_z2_parameter(points_x, points_y):
    """计算Z2参数"""
    if len(points_x) < 2:
        return 0
    
    N = len(points_x) - 1
    gradient_squares = []
    
    for i in range(N):
        dx = points_x[i+1] - points_x[i]
        dy = points_y[i+1] - points_y[i]
        
        if abs(dx) > 1e-10:
            gradient = dy / dx
            gradient_squares.append(gradient**2)
    
    if len(gradient_squares) == 0:
        return 0
    
    z2 = np.sqrt(np.mean(gradient_squares))
    return z2

def calculate_jrc_from_z2(z2):
    """根据公式计算JRC"""
    if z2 <= 0:
        return 0
    
    jrc = 51.85 * (z2 ** 0.6) - 10.37
    return max(0, jrc)

def uniform_sampling(points, n_samples):
    """等间距采样"""
    if len(points) <= n_samples:
        return points
    
    points = points[np.argsort(points[:, 0])]
    indices = np.linspace(0, len(points)-1, n_samples, dtype=int)
    return points[indices]

def adaptive_sampling(points, n_samples):
    """自适应采样"""
    if len(points) <= n_samples:
        return points
    
    points = points[np.argsort(points[:, 0])]
    
    if len(points) < 5:
        return points
    
    curvatures = []
    for i in range(1, len(points)-1):
        p1, p2, p3 = points[i-1], points[i], points[i+1]
        
        dx1, dy1 = p2[0] - p1[0], p2[1] - p1[1]
        dx2, dy2 = p3[0] - p2[0], p3[1] - p2[1]
        
        cross_product = dx1 * dy2 - dy1 * dx2
        norm1 = np.sqrt(dx1**2 + dy1**2)
        norm2 = np.sqrt(dx2**2 + dy2**2)
        
        if norm1 > 0 and norm2 > 0:
            curvature = abs(cross_product) / (norm1 * norm2)
        else:
            curvature = 0
        
        curvatures.append(curvature)
    
    curvatures = np.array(curvatures)
    
    selected_indices = [0, len(points)-1]
    
    if len(curvatures) > 0 and n_samples > 2:
        high_curvature_indices = np.argsort(curvatures)[::-1]
        
        for idx in high_curvature_indices:
            if len(selected_indices) >= n_samples:
                break
            actual_idx = idx + 1
            if actual_idx not in selected_indices:
                selected_indices.append(actual_idx)
    
    if len(selected_indices) < n_samples:
        remaining = n_samples - len(selected_indices)
        all_indices = set(range(len(points)))
        available_indices = list(all_indices - set(selected_indices))
        
        if available_indices:
            step = max(1, len(available_indices) // remaining)
            for i in range(0, len(available_indices), step):
                if len(selected_indices) >= n_samples:
                    break
                selected_indices.append(available_indices[i])
    
    selected_indices = sorted(list(set(selected_indices)))[:n_samples]
    return points[selected_indices]

def analyze_jrc_with_different_sampling(contour_data, sampling_counts=[20, 50, 100]):
    """使用不同采样方法和点数分析JRC"""
    points = contour_data['points']
    results = {}
    
    for n_samples in sampling_counts:
        if n_samples >= len(points):
            continue
            
        # 等间距采样
        uniform_points = uniform_sampling(points, n_samples)
        z2_uniform = calculate_z2_parameter(uniform_points[:, 0], uniform_points[:, 1])
        jrc_uniform = calculate_jrc_from_z2(z2_uniform)
        
        # 自适应采样
        adaptive_points = adaptive_sampling(points, n_samples)
        z2_adaptive = calculate_z2_parameter(adaptive_points[:, 0], adaptive_points[:, 1])
        jrc_adaptive = calculate_jrc_from_z2(z2_adaptive)
        
        results[n_samples] = {
            'uniform': {'z2': z2_uniform, 'jrc': jrc_uniform, 'points': uniform_points},
            'adaptive': {'z2': z2_adaptive, 'jrc': jrc_adaptive, 'points': adaptive_points}
        }
    
    return results

def calculate_crack_area_approximation(contour_points):
    """近似计算裂隙面积"""
    try:
        area = cv2.contourArea(contour_points.reshape(-1, 1, 2))
        return area
    except:
        return 0

def analyze_single_image_all_attachment3(image_path):
    """分析单个图像中的所有复杂裂隙"""
    
    print(f"分析图像: {Path(image_path).name}")
    
    img = load_image_safely(image_path)
    if img is None:
        print("  ❌ 无法读取图像")
        return None
    
    edges, enhanced = advanced_preprocessing_for_complex_cracks(img)
    contours = extract_complex_crack_contours(edges)
    
    print(f"  检测到 {len(contours)} 个候选复杂裂隙轮廓")
    
    if len(contours) == 0:
        print("  ❌ 未检测到任何复杂裂隙")
        return None
    
    crack_results = []
    image_width = img.shape[1]
    
    for i, contour_data in enumerate(contours):
        sinusoidal_fit = fit_sinusoidal_to_complex_crack(contour_data, image_width)
        
        if sinusoidal_fit is None:
            continue
        
        jrc_analysis = analyze_jrc_with_different_sampling(contour_data)
        
        if not jrc_analysis:
            continue
        
        area = calculate_crack_area_approximation(contour_data['points'])
        
        # 选择最佳采样结果
        best_sampling = 50 if 50 in jrc_analysis else max(jrc_analysis.keys())
        best_result = jrc_analysis[best_sampling]['uniform']
        
        crack_result = {
            'contour_id': i,
            'original_contour': contour_data,
            'sinusoidal_params': sinusoidal_fit,
            'jrc_analysis': jrc_analysis,
            'best_jrc': best_result['jrc'],
            'best_z2': best_result['z2'],
            'crack_area': area,
            'points_count': len(contour_data['points'])
        }
        
        crack_results.append(crack_result)
    
    print(f"  成功分析 {len(crack_results)} 条复杂裂隙")
    
    if crack_results:
        avg_jrc = np.mean([c['best_jrc'] for c in crack_results])
        print(f"  平均JRC值: {avg_jrc:.3f}")
        
        return {
            'image_path': image_path,
            'image_name': Path(image_path).name,
            'image_shape': img.shape,
            'original_image': img,
            'processed_edges': edges,
            'crack_results': crack_results
        }
    else:
        print("  ❌ 没有成功分析的复杂裂隙")
        return None

def process_all_attachment3_images():
    """处理附件3中的所有图像"""
    
    print("=" * 70)
    print("问题3：复杂裂隙定量分析建模 - 完整附件3处理")
    print("=" * 70)
    
    image_dir = Path("../附件3")
    image_files = sorted([f for f in image_dir.glob("*.jpg")])
    
    print(f"\n发现 {len(image_files)} 张图像，开始处理...\n")
    
    all_results = []
    results_dir = Path("results_all")
    results_dir.mkdir(exist_ok=True)
    
    for i, img_file in enumerate(image_files, 1):
        print(f"[{i:2d}/{len(image_files)}] ", end="")
        
        result = analyze_single_image_all_attachment3(str(img_file))
        
        if result:
            all_results.append(result)
        
        print()
    
    # 生成完整报告
    if all_results:
        create_complete_attachment3_report(all_results, results_dir)
    else:
        print("❌ 没有检测到任何复杂裂隙")
    
    return all_results

def create_complete_attachment3_report(results, save_dir):
    """创建附件3完整报告"""
    
    table_data = []
    
    for result in results:
        image_name = result['image_name']
        cracks = result['crack_results']
        
        for i, crack in enumerate(cracks, 1):
            sin_params = crack['sinusoidal_params']
            
            row = {
                '图像编号': image_name,
                '裂隙编号': f"裂隙-{i}",
                '振幅R (mm)': f"{sin_params['R']:.3f}",
                '周期P (mm)': f"{sin_params['P']:.3f}",
                '相位β (rad)': f"{sin_params['beta']:.3f}",
                '中心线位置C (mm)': f"{sin_params['C']:.3f}",
                'JRC值': f"{crack['best_jrc']:.3f}",
                '裂隙面积 (像素²)': f"{crack['crack_area']:.1f}",
                'Z2参数': f"{crack['best_z2']:.6f}",
                '拟合质量R²': f"{sin_params['r_squared']:.3f}",
                '原始点数': crack['points_count']
            }
            table_data.append(row)
    
    df = pd.DataFrame(table_data)
    
    # 保存完整CSV
    csv_path = save_dir / "complete_attachment3_analysis.csv"
    df.to_csv(str(csv_path), index=False, encoding='utf-8-sig')
    
    # 打印汇总
    print("\n" + "=" * 100)
    print("附件3完整分析结果汇总")
    print("=" * 100)
    
    display_cols = ['图像编号', '裂隙编号', '振幅R (mm)', '周期P (mm)', 'JRC值']
    if len(df) > 20:
        print("前20条记录：")
        print(df[display_cols].head(20).to_string(index=False))
        print(f"\n... 共{len(df)}条记录")
    else:
        print(df[display_cols].to_string(index=False))
    
    print(f"\n完整结果已保存至: {csv_path}")
    
    # 统计分析
    print(f"\n" + "=" * 60)
    print("综合统计分析")
    print("=" * 60)
    print(f"成功处理图像数量: {len(results)}")
    print(f"总检测裂隙数量: {len(df)}")
    
    # JRC统计
    jrc_vals = df['JRC值'].astype(str).str.extract('([0-9.]+)').astype(float).iloc[:, 0]
    print(f"平均JRC值: {jrc_vals.mean():.3f}")
    print(f"JRC中位数: {jrc_vals.median():.3f}")
    print(f"JRC值范围: {jrc_vals.min():.3f} - {jrc_vals.max():.3f}")
    print(f"JRC标准差: {jrc_vals.std():.3f}")
    
    # 粗糙度等级分布
    jrc_categories = []
    for jrc in jrc_vals:
        if jrc < 2:
            jrc_categories.append("非常光滑 (0-2)")
        elif jrc < 4:
            jrc_categories.append("光滑 (2-4)")
        elif jrc < 6:
            jrc_categories.append("轻微粗糙 (4-6)")
        elif jrc < 10:
            jrc_categories.append("粗糙 (6-10)")
        elif jrc < 15:
            jrc_categories.append("很粗糙 (10-15)")
        else:
            jrc_categories.append("极粗糙 (15-20)")
    
    category_counts = pd.Series(jrc_categories).value_counts()
    print(f"\n粗糙度等级分布:")
    for category, count in category_counts.items():
        print(f"  {category}: {count}条 ({count/len(df)*100:.1f}%)")
    
    # 按图像统计
    print(f"\n按图像统计:")
    image_stats = df.groupby('图像编号').agg({
        '裂隙编号': 'count',
        'JRC值': lambda x: pd.to_numeric(x.astype(str).str.extract('([0-9.]+)').iloc[:, 0]).mean()
    }).round(3)
    image_stats.columns = ['裂隙数量', '平均JRC']
    image_stats = image_stats.sort_values('裂隙数量', ascending=False)
    print(image_stats.to_string())

def main():
    """主函数"""
    results = process_all_attachment3_images()
    
    print("\n" + "=" * 70)
    print("问题3 - 复杂裂隙定量分析建模（完整版）完成")
    print("=" * 70)

if __name__ == "__main__":
    main()

