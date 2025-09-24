#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最终版 - 复杂裂隙定量分析建模系统 (Problem 3)
集成了四方法检测引擎和专业级可视化报告引擎
"""

import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPRegressor
from scipy import optimize, interpolate, ndimage
from skimage import morphology, measure, feature
import pandas as pd
import seaborn as sns
import warnings
import glob

warnings.filterwarnings('ignore')

# --- 全局设置 ---

# 设置专业图表样式和中文字体
plt.rcParams['font.sans-serif'] = ['DengXian', 'SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 12
plt.rcParams['figure.titlesize'] = 16

# 专业配色
COLORS = {
    'primary': '#2E86AB',     # 主蓝色
    'secondary': '#A23B72',   # 紫红色  
    'accent': '#F18F01',      # 橙色
    'success': '#10B981',     # 翠绿
    'warning': '#F59E0B',     # 警告橙
    'bg_light': '#F8FAFC',    # 浅背景
}

class FinalCrackAnalyzer:
    """
    最终版复杂裂隙分析器
    集成了强大的检测引擎和可视化引擎
    """
    
    def __init__(self, input_dir, output_dir):
        """初始化系统"""
        self.input_dir = os.path.abspath(input_dir)
        self.output_dir = output_dir
        self.bore_diameter = 30  # mm
        self.bore_circumference = np.pi * self.bore_diameter
        self.dpi = 300

        # 新增：像素到毫米的转换比例尺 (针对附件3)
        self.px_to_mm_x = self.bore_circumference / 244  # 周向
        self.px_to_mm_y = 500 / 1350  # 轴向
        
        # 确保输出目录存在
        os.makedirs(self.output_dir, exist_ok=True)

        print("="*80)
        print("🎯 最终版复杂裂隙定量分析系统初始化完成")
        print(f"比例尺 (mm/px): X-axis={self.px_to_mm_x:.4f}, Y-axis={self.px_to_mm_y:.4f}")
        print(f"输入目录: {self.input_dir}")
        print(f"输出目录: {self.output_dir}")
        print("="*80)

    # --- 图像加载与预处理 (来自修复后的版本) ---
    def load_and_preprocess_image(self, image_path):
        """加载和预处理图像，支持中文路径"""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图像文件不存在: {image_path}")
        
        with open(image_path, "rb") as stream:
            bytes_data = bytearray(stream.read())
            numpy_array = np.asarray(bytes_data, dtype=np.uint8)
        
        original_image = cv2.imdecode(numpy_array, cv2.IMREAD_COLOR)
        if original_image is None:
            raise ValueError(f"无法加载图像: {image_path}")
        
        gray_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
        
        # 预处理
        denoised = ndimage.gaussian_filter(gray_image.astype(np.float32), sigma=1.0)
        
        return original_image, gray_image, denoised

    # --- 四方法集成检测引擎 (来自 complex_crack_analysis.py) ---

    def mathematical_crack_detection(self, gray_image):
        """数学建模方法 - 增强的裂隙检测"""
        edges_1 = cv2.Canny(gray_image, 30, 100)
        edges_2 = cv2.Canny(gray_image, 50, 150)
        edges_3 = cv2.Canny(gray_image, 70, 200)
        combined_edges = edges_1 | edges_2 | edges_3
        
        grad_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(grad_x**2 + grad_y**2)
        
        grad_threshold = np.percentile(gradient_mag, 82)
        grad_binary = gradient_mag > grad_threshold
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        combined = combined_edges | grad_binary.astype(np.uint8)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
        
        return combined.astype(bool)

    def statistical_crack_detection(self, gray_image):
        """统计建模方法 - 基于多种统计特征"""
        stat_masks = []
        for ws in [3, 5, 7]:
            kernel = np.ones((ws, ws)) / (ws**2)
            local_mean = cv2.filter2D(gray_image.astype(np.float32), -1, kernel)
            local_sq_mean = cv2.filter2D((gray_image.astype(np.float32))**2, -1, kernel)
            local_std = np.sqrt(np.maximum(local_sq_mean - local_mean**2, 0))
            std_threshold = np.percentile(local_std, 85)
            stat_masks.append(local_std > std_threshold)
        
        intensity_threshold = np.percentile(gray_image, 25)
        dark_mask = gray_image < intensity_threshold
        
        lbp = feature.local_binary_pattern(gray_image, 8, 1, method='uniform')
        lbp_var = ndimage.generic_filter(lbp, np.var, size=5)
        lbp_threshold = np.percentile(lbp_var, 80)
        lbp_mask = lbp_var > lbp_threshold
        
        combined_stat = np.zeros_like(gray_image, dtype=bool)
        for stat_mask in stat_masks:
            combined_stat |= stat_mask
        
        return combined_stat & dark_mask & lbp_mask

    def extract_ml_features(self, gray_image):
        """提取机器学习特征"""
        intensity = gray_image.astype(np.float32) / 255.0
        grad_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)
        grad_dir = np.arctan2(grad_y, grad_x)
        grad_mag = grad_mag / (np.max(grad_mag) + 1e-8)
        grad_dir = (grad_dir + np.pi) / (2 * np.pi)
        blurred_1 = cv2.GaussianBlur(intensity, (3, 3), 1)
        blurred_2 = cv2.GaussianBlur(intensity, (5, 5), 2)
        edges = cv2.Canny(gray_image, 50, 150) / 255.0
        kernel = np.ones((5, 5)) / 25
        local_mean = cv2.filter2D(intensity, -1, kernel)
        local_var = cv2.filter2D(intensity**2, -1, kernel) - local_mean**2
        return np.stack([intensity, grad_mag, grad_dir, blurred_1, blurred_2, edges, local_mean, local_var], axis=-1)

    def machine_learning_crack_detection(self, gray_image, features):
        """机器学习方法 - 基于特征的分类"""
        h, w, n_features = features.shape
        math_result = self.mathematical_crack_detection(gray_image)
        stat_result = self.statistical_crack_detection(gray_image)
        pseudo_labels = math_result | stat_result
        
        n_samples = min(5000, h * w // 20)
        y_idx, x_idx = np.random.randint(0, h, n_samples), np.random.randint(0, w, n_samples)
        X_train, y_train = features[y_idx, x_idx], pseudo_labels[y_idx, x_idx]
        
        rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1, max_depth=10)
        rf.fit(X_train, y_train)
        
        predictions = rf.predict(features.reshape(-1, n_features))
        return predictions.reshape(h, w).astype(bool)

    def extract_deep_features(self, gray_image):
        """提取深度特征 (修复后)"""
        kernels = [
            np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]]), np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]),
            np.array([[-1, -1, 0], [-1, 0, 1], [0, 1, 1]]), np.array([[0, -1, -1], [1, 0, -1], [1, 1, 0]]),
            np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]), np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
        ]
        edge_responses = [cv2.filter2D(gray_image.astype(np.float32), -1, k) for k in kernels]
        
        scale_features = []
        for sigma in [0.5, 1.0, 2.0, 4.0]:
            ksize = int(6 * sigma + 1) | 1
            blurred = cv2.GaussianBlur(gray_image.astype(np.float32), (ksize, ksize), sigma)
            laplacian = cv2.Laplacian(blurred, cv2.CV_32F) # 使用修复后的CV_32F
            scale_features.append(laplacian)
        
        features = np.stack(edge_responses + scale_features, axis=-1)
        return (features - np.mean(features, axis=(0, 1))) / (np.std(features, axis=(0, 1)) + 1e-8)

    def deep_learning_crack_detection(self, gray_image, deep_features):
        """深度学习方法 - 基于MLP的像素分类"""
        h, w, n_features = deep_features.shape
        math_result = self.mathematical_crack_detection(gray_image)
        stat_result = self.statistical_crack_detection(gray_image)
        combined_labels = math_result | stat_result
        
        n_samples = min(3000, h * w // 30)
        y_idx, x_idx = np.random.randint(0, h, n_samples), np.random.randint(0, w, n_samples)
        X_train, y_train = deep_features[y_idx, x_idx], combined_labels[y_idx, x_idx]
        
        mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42, early_stopping=True)
        mlp.fit(X_train, y_train.astype(float))
        
        predictions = mlp.predict(deep_features.reshape(-1, n_features))
        return (predictions > 0.5).reshape(h, w)

    # --- 核心分析引擎 (来自修复和整合后的版本) ---

    def extract_crack_contours(self, binary_mask):
        """提取裂隙轮廓"""
        labeled = measure.label(binary_mask)
        regions = measure.regionprops(labeled)
        contours = []
        for region in regions:
            if region.area >= 50:
                contour_coords = measure.find_contours(region.image, 0.5)
                if contour_coords:
                    longest_contour = max(contour_coords, key=len)
                    if len(longest_contour) >= 20:
                        min_row, min_col, _, _ = region.bbox
                        global_contour = longest_contour + [min_row, min_col]
                        contours.append(global_contour)
        return contours

    def fit_sinusoidal_parameters(self, contour):
        """拟合正弦参数并返回R² (修复后)"""
        try:
            y_coords, x_coords = contour[:, 0], contour[:, 1]
            unique_x, unique_idx = np.unique(x_coords, return_index=True)
            unique_y = y_coords[unique_idx]
            
            if len(unique_x) < 10: return None
            
            y_mean, y_range = np.mean(unique_y), np.max(unique_y) - np.min(unique_y)
            x_range = np.max(unique_x) - np.min(unique_x)
            
            def sinusoidal_func(x, R, P, beta, C): return R * np.sin(2 * np.pi * x / P + beta) + C
            
            best_result, best_r_squared = None, -1
            for P_init in [x_range, x_range/2, self.bore_circumference]:
                try:
                    p0 = [y_range/2, P_init, 0, y_mean]
                    bounds = ([0.1, 20, -2*np.pi, y_mean-y_range*2], [y_range*3, 300, 2*np.pi, y_mean+y_range*2])
                    popt, _ = optimize.curve_fit(sinusoidal_func, unique_x, unique_y, p0=p0, bounds=bounds, maxfev=2000)
                    
                    y_fitted = sinusoidal_func(unique_x, *popt)
                    ss_res = np.sum((unique_y - y_fitted) ** 2)
                    ss_tot = np.sum((unique_y - np.mean(unique_y)) ** 2)
                    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 1e-6 else 0
                    
                    if r_squared > best_r_squared:
                        best_r_squared = r_squared
                        best_result = {'popt': popt, 'r_squared': r_squared, 'y_fitted': y_fitted}
                except: continue
            return best_result
        except: return None

    def _calculate_z2_parameter(self, x_data, y_data):
        """
        计算Z2参数（已进行物理尺度校正）- 借鉴自 simplified_complex_crack_analyzer.py
        Z₂ = sqrt( (1/L) * integral( (dy/dx)² dx ) )
        """
        try:
            if len(x_data) < 2:
                return 0

            # 注意：此处的 x_data, y_data 已经是物理单位 (mm)
            # L 也是物理单位 (mm)

            # 离散积分项的累加和: sum( (dy/dx)² * dx )
            integral_sum = 0.0
            
            # 遍历所有数据点段
            for i in range(len(x_data) - 1):
                dx_mm = x_data[i+1] - x_data[i]
                dy_mm = y_data[i+1] - y_data[i]

                if abs(dx_mm) > 1e-9:
                    # 斜率是无量纲的
                    physical_slope = dy_mm / dx_mm
                    
                    # 累加积分项 (slope^2 * dx)
                    integral_sum += (physical_slope ** 2) * dx_mm

            # 根据赛题定义，L为钻孔周长
            L = self.bore_circumference
            if L == 0:
                return 0
            
            # 计算 Z₂^2 = (1/L) * integral(...)
            z2_squared = integral_sum / L
            
            # Z₂ 是 Z₂^2 的平方根
            z2 = np.sqrt(z2_squared)

            return z2

        except Exception as e:
            print(f"Z2参数计算失败: {e}")
            return 0

    def _calculate_jrc_from_coords(self, x_data, y_data, n_points=None):
        """从坐标计算JRC (可带采样)"""
        try:
            if n_points: # 如果需要采样
                unique_x, unique_idx = np.unique(x_data, return_index=True)
                if len(unique_x) < 2: return 0
                f = interpolate.interp1d(unique_x, y_data[unique_idx], kind='linear', fill_value='extrapolate')
                x_sampled = np.linspace(unique_x.min(), unique_x.max(), n_points)
                y_sampled = f(x_sampled)
                x_proc, y_proc = x_sampled, y_sampled
            else: # 使用原始点
                # 修正：在使用原始点前，必须按x坐标排序，以确保Z2积分计算的正确性
                sort_indices = np.argsort(x_data)
                x_proc = x_data[sort_indices]
                y_proc = y_data[sort_indices]

            z2 = self._calculate_z2_parameter(x_proc, y_proc)
            if z2 > 0:
                jrc = 51.85 * (z2 ** 0.6) - 10.37
                return np.clip(jrc, 0, 20) # 严格遵守0-20范围
        except: return 0
        return 0

    def _calculate_jrc_spline(self, x_data, y_data, n_points):
        """使用样条插值计算JRC"""
        try:
            if len(x_data) <= n_points:
                return self._calculate_jrc_from_coords(x_data, y_data, n_points)

            sort_idx = np.argsort(x_data)
            x_sorted, y_sorted = x_data[sort_idx], y_data[sort_idx]

            unique_x, unique_idx = np.unique(x_sorted, return_index=True)
            if len(unique_x) < 5:
                 return self._calculate_jrc_from_coords(x_data, y_data, n_points)

            spline = UnivariateSpline(unique_x, y_sorted[unique_idx], s=len(unique_x)*0.1)
            x_new = np.linspace(unique_x[0], unique_x[-1], n_points)
            y_new = spline(x_new)

            z2 = self._calculate_z2_parameter(x_new, y_new)
            if z2 > 0:
                jrc = 51.85 * (z2 ** 0.6) - 10.37
                return np.clip(jrc, 0, 20)
        except:
            return self._calculate_jrc_from_coords(x_data, y_data, n_points)
        return 0

    def _calculate_jrc_multiple_methods(self, x_data, y_data):
        """使用多种方法计算JRC值"""
        return {
            'jrc_uniform_50': self._calculate_jrc_from_coords(x_data, y_data, 50),
            'jrc_uniform_100': self._calculate_jrc_from_coords(x_data, y_data, 100),
            'jrc_spline_100': self._calculate_jrc_spline(x_data, y_data, 100),
            'jrc_original': self._calculate_jrc_from_coords(x_data, y_data),
        }

    def _select_best_cracks(self, all_cracks):
        """根据R²值选择最佳的3条裂隙 (修复后)"""
        valid_cracks = [c for c in all_cracks if c and c.get('sinusoidal_analysis') and c['sinusoidal_analysis'].get('r_squared', 0) > 0.3]
        if not valid_cracks:
            all_cracks_filtered = [c for c in all_cracks if c]
            all_cracks_filtered.sort(key=lambda x: x.get('area', 0), reverse=True)
            return all_cracks_filtered[:3]
        valid_cracks.sort(key=lambda x: x['sinusoidal_analysis'].get('r_squared', 0), reverse=True)
        return valid_cracks[:3]

    # --- 编排与执行引擎 (新) ---
    
    def process_single_image(self, image_path):
        """处理单张图像的完整流程"""
        image_name = os.path.splitext(os.path.basename(image_path))[0]
        print(f"\n🔍 开始分析: {image_name}")
        
        try:
            original_image, gray_image, processed_image = self.load_and_preprocess_image(image_path)
            
            # 1. 四方法检测
            ml_features = self.extract_ml_features(gray_image)
            deep_features = self.extract_deep_features(gray_image)
            
            math_result = self.mathematical_crack_detection(gray_image)
            stat_result = self.statistical_crack_detection(gray_image)
            ml_result = self.machine_learning_crack_detection(gray_image, ml_features)
            dl_result = self.deep_learning_crack_detection(gray_image, deep_features)
            
            # 2. 集成投票
            vote_count = math_result.astype(int) + stat_result.astype(int) + ml_result.astype(int) + dl_result.astype(int)
            final_mask = vote_count >= 2
            
            # 3. 提取与分析所有轮廓
            contours = self.extract_crack_contours(final_mask)
            print(f"  检测到 {len(contours)} 条候选裂隙轮廓")
            if not contours: return None

            all_crack_results = []
            for i, contour in enumerate(contours):
                # 正弦拟合在像素坐标系下进行，因为它关系到图像形态
                sin_analysis = self.fit_sinusoidal_parameters(contour)
                if not sin_analysis: continue

                coords = contour[:, [1, 0]] # y,x -> x,y
                x_data_px, y_data_px = coords[:, 1], coords[:, 0]
                
                # JRC计算前，将坐标转换为毫米
                x_data_mm = x_data_px * self.px_to_mm_x
                y_data_mm = y_data_px * self.px_to_mm_y
                jrc_results = self._calculate_jrc_multiple_methods(x_data_mm, y_data_mm)
                
                all_crack_results.append({
                    'crack_id': i + 1,
                    'sinusoidal_analysis': sin_analysis,
                    'jrc_results': jrc_results,
                    'jrc_best': jrc_results.get('jrc_uniform_100', 0),
                    'coords': (x_data_px, y_data_px), # 存储像素坐标用于绘图
                    'area': cv2.contourArea(contour.astype(np.float32)) * self.px_to_mm_x * self.px_to_mm_y # 面积也转换为mm²
                })

            # 4. 筛选最佳裂隙
            best_cracks = self._select_best_cracks(all_crack_results)
            print(f"  筛选出 {len(best_cracks)} 条最重要裂隙进行分析")
            if not best_cracks: return None

            return {
                'image_name': image_name,
                'original_image': original_image,
                'processed_image': processed_image,
                'crack_results': best_cracks,
                'success': True
            }
            
        except Exception as e:
            print(f"❌ 处理失败: {e}")
            return {'image_name': image_name, 'success': False, 'error': str(e)}

    def run_analysis(self):
        """运行完整分析"""
        image_files = glob.glob(os.path.join(self.input_dir, '*.jpg'))
        if not image_files:
            print(f"❌ 在目录 {self.input_dir} 中未找到.jpg文件")
            return

        print(f"📁 找到 {len(image_files)} 个图像文件，开始处理...")
        all_results = []
        for image_file in sorted(image_files):
            result = self.process_single_image(image_file)
            if result and result['success']:
                all_results.append(result)
                self.create_per_image_report(result) # 调用新的单图报告函数
        
        if all_results:
            self.create_summary_discussion_plot(all_results) # 新增：调用汇总报告函数
            self.create_summary_table(all_results)
            print("\n" + "="*80)
            print("🎉 所有图像分析完成！")
            successful_detections = sum(1 for r in all_results if r['crack_results'])
            total_cracks = sum(len(r['crack_results']) for r in all_results)
            print(f"✅ 成功处理图像: {len(all_results)} 张")
            print(f"🔍 检测到裂隙的图像: {successful_detections} 张")
            print(f"📊 检测到的总裂隙数: {total_cracks} 条")
        else:
            print("\n" + "="*80)
            print("❌ 未能成功处理任何图像。")
        
        print("="*80)

    # --- 专业级可视化报告引擎 (来自 simplified_complex_crack_analyzer.py) ---

    def create_per_image_report(self, result):
        """为单张图像创建清晰、专注的分析报告"""
        image_name = result['image_name']
        original_image = result['original_image']
        processed_image = result['processed_image']
        crack_results = result['crack_results']

        save_path = self.output_dir
        
        # 调整画布大小和布局以容纳新图
        fig = plt.figure(figsize=(20, 18), facecolor='white')
        gs = GridSpec(3, 3, height_ratios=[0.8, 1.2, 1.0], hspace=0.4, wspace=0.3)
        
        fig.suptitle(f'复杂裂隙定量分析报告 • {image_name}', fontsize=20, fontweight='bold', y=0.98)
        
        # --- Top Row: Image and Summary ---
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
        ax1.set_title('原始图像\nOriginal Image', fontsize=14, fontweight='bold')
        ax1.axis('off')
        
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(processed_image, cmap='gray')
        ax2.set_title('预处理图像\nPreprocessed Image', fontsize=14, fontweight='bold')
        ax2.axis('off')
        
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.axis('off')
        if crack_results:
            best_crack = crack_results[0]
            popt = best_crack['sinusoidal_analysis']['popt']
            result_text = f"""🎯 检测结果摘要

✅ 检测到裂隙: {len(crack_results)} 条
🏆 最佳拟合 R²: {best_crack['sinusoidal_analysis']['r_squared']:.3f}
📈 平均JRC: {np.mean([c['jrc_best'] for c in crack_results]):.2f}

🔬 最佳裂隙参数:
• 振幅 R = {abs(popt[0]):.2f} mm
• 周期 P = {abs(popt[1]):.2f} mm
• JRC = {best_crack['jrc_best']:.2f}"""
        else:
            result_text = "❌ 未检测到符合条件的复杂裂隙"
        ax3.text(0.0, 0.95, result_text, transform=ax3.transAxes, verticalalignment='top', fontsize=12, bbox=dict(boxstyle='round,pad=0.4', facecolor=COLORS['bg_light'], alpha=0.9))
        
        # --- Middle Row: Crack Fit Plots ---
        for i, crack in enumerate(crack_results[:3]):
            ax = fig.add_subplot(gs[1, i])
            x_data, y_data = crack['coords']
            popt = crack['sinusoidal_analysis']['popt']
            
            def sinusoidal_func(x, R, P, beta, C): return R * np.sin(2 * np.pi * x / P + beta) + C

            x_fit = np.linspace(x_data.min(), x_data.max(), 200)
            y_fit = sinusoidal_func(x_fit, *popt)

            ax.plot(x_data, y_data, 'o', alpha=0.5, markersize=2, color='lightblue', label='原始轮廓点')
            ax.plot(x_fit, y_fit, '-', linewidth=2, color=COLORS['primary'], label='正弦拟合曲线')
            ax.set_title(f"裂隙 {crack['crack_id']} | JRC={crack['jrc_best']:.1f}, R²={crack['sinusoidal_analysis']['r_squared']:.3f}", fontsize=12)
            ax.set_xlabel('周向位置 (pixels)')
            ax.set_ylabel('轴向位置 (pixels)')
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)

        # --- Bottom Row: Sampling Method Discussion ---
        if crack_results:
            ax_sampling = fig.add_subplot(gs[2, :]) # Span across the bottom row
            representative_crack = crack_results[0] # Use the best crack for this image
            methods = ['jrc_uniform_100', 'jrc_spline_100', 'jrc_original']
            method_labels = ['Uniform', 'Spline', 'Original'] # 用于图表显示
            jrc_values = [representative_crack['jrc_results'].get(m, 0) for m in methods]
            bars = ax_sampling.bar(method_labels, jrc_values, color=[COLORS['primary'], COLORS['accent'], COLORS['success']], alpha=0.8)
            for bar, value in zip(bars, jrc_values):
                ax_sampling.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1, f'{value:.1f}', ha='center', va='bottom', fontweight='bold')
            ax_sampling.set_ylabel('JRC值')
            ax_sampling.set_title(f'采样方法对裂隙 {representative_crack["crack_id"]} JRC计算结果的影响', fontweight='bold')
            ax_sampling.grid(True, alpha=0.3, axis='y')

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        filename_png = os.path.join(save_path, f"analysis_report_{image_name}.png")
        plt.savefig(filename_png, dpi=self.dpi, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  🎨 单张图像分析报告已保存: {filename_png}")

    def create_summary_discussion_plot(self, all_results):
        """创建包含六个高级分析图表的“超级”汇总报告 (2x3布局)"""
        if not all_results:
            print("无结果可用于生成汇总报告。")
            return

        save_path = self.output_dir
        fig = plt.figure(figsize=(24, 14), facecolor='white')
        gs = GridSpec(2, 3, wspace=0.3, hspace=0.4)
        fig.suptitle('复杂裂隙定量分析 • 综合汇总报告', fontsize=24, fontweight='bold', y=0.98)

        # --- 准备数据 ---
        plot_data = []
        for result in all_results:
            for crack in result['crack_results']:
                popt = crack['sinusoidal_analysis']['popt']
                # 数据用于热力图和散点图
                plot_data.append({
                    'image_name': result['image_name'],
                    'jrc': crack['jrc_best'],
                    'area': crack['area'],
                    'amplitude': abs(popt[0]),
                    'period': abs(popt[1]),
                    # 数据用于箱线图
                    'jrc_uniform': crack['jrc_results'].get('jrc_uniform_100', 0),
                    'jrc_spline': crack['jrc_results'].get('jrc_spline_100', 0),
                    'jrc_original': crack['jrc_results'].get('jrc_original', 0),
                })
        df = pd.DataFrame(plot_data)

        # --- 1. JRC分布直方图 ---
        ax1 = fig.add_subplot(gs[0, 0])
        sns.histplot(data=df, x='jrc', bins=15, kde=True, ax=ax1, color=COLORS['primary'])
        ax1.set_title('1. JRC值分布直方图', fontsize=16, fontweight='bold')
        ax1.set_xlabel('JRC值 (基于Uniform-100)')
        ax1.set_ylabel('频数')
        ax1.grid(True, alpha=0.3)
        ax1.axvline(df['jrc'].mean(), color='red', linestyle='--', label=f"平均值: {df['jrc'].mean():.2f}")
        ax1.legend()

        # --- 2. JRC粗糙度等级饼图 ---
        ax2 = fig.add_subplot(gs[0, 1])
        def get_jrc_category(jrc):
            if jrc < 4: return '光滑 (0-4)'
            if jrc < 8: return '微糙 (4-8)'
            if jrc < 12: return '粗糙 (8-12)'
            if jrc < 16: return '很粗糙 (12-16)'
            return '极粗糙 (16-20)'
        df['jrc_category'] = df['jrc'].apply(get_jrc_category)
        category_counts = df['jrc_category'].value_counts()
        ax2.pie(category_counts.values, labels=category_counts.index, autopct='%1.1f%%', startangle=90, 
                colors=[COLORS.get(c, 'gray') for c in ['primary', 'success', 'accent', 'secondary', 'warning']])
        ax2.set_title('2. JRC粗糙度等级分布', fontsize=16, fontweight='bold')
        ax2.axis('equal')

        # --- 3. 采样方法对比箱线图 (新) ---
        ax3 = fig.add_subplot(gs[0, 2])
        box_df = df[['jrc_uniform', 'jrc_spline', 'jrc_original']].copy()
        box_df.columns = ['等间距-100', '样条-100', '原始点']
        print("--- 箱线图数据调试 ---")
        print(box_df.describe())
        sns.boxplot(data=box_df, ax=ax3, palette=['skyblue', 'lightgreen', 'lightcoral'])
        ax3.set_title('3. 不同采样方法的JRC结果对比', fontsize=16, fontweight='bold')
        ax3.set_ylabel('JRC值')
        ax3.grid(True, alpha=0.3, axis='y')

        # --- 4. JRC与裂隙面积的关系 ---
        ax4 = fig.add_subplot(gs[1, 0])
        sns.scatterplot(data=df, x='area', y='jrc', ax=ax4, color=COLORS['accent'])
        ax4.set_title('4. JRC与裂隙面积的关系', fontsize=16, fontweight='bold')
        ax4.set_xlabel('裂隙面积 (mm²)')
        ax4.set_ylabel('JRC值')
        ax4.grid(True, alpha=0.3)
        correlation = df['area'].corr(df['jrc'])
        ax4.text(0.05, 0.95, f'相关系数: {correlation:.3f}', transform=ax4.transAxes, fontsize=12,
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))

        # --- 5. 参数相关性热力图 ---
        ax5 = fig.add_subplot(gs[1, 1])
        corr_df = df[['amplitude', 'period', 'area', 'jrc']]
        corr_df.columns = ['振幅 R', '周期 P', '面积 Area', 'JRC']
        correlation_matrix = corr_df.corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', ax=ax5, fmt='.2f', linewidths=.5)
        ax5.set_title('5. 关键参数相关性热力图', fontsize=16, fontweight='bold')

        # --- 6. JRC累积分布函数(CDF) ---
        ax6 = fig.add_subplot(gs[1, 2])
        sns.ecdfplot(data=df, x='jrc', ax=ax6, color=COLORS['secondary'])
        ax6.set_title('6. JRC累积分布(CDF)', fontsize=16, fontweight='bold')
        ax6.set_xlabel('JRC值')
        ax6.set_ylabel('累积概率')
        ax6.grid(True, linestyle='--', alpha=0.5)

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        filename_png = os.path.join(save_path, "summary_discussion_super_report.png")
        plt.savefig(filename_png, dpi=self.dpi, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  💎 超级汇总报告已保存: {filename_png}")

    def create_summary_table(self, all_results):
        """创建表2汇总结果"""
        table_data = []
        for result in all_results:
            if result['success'] and result['crack_results']:
                for crack in result['crack_results']:
                    popt = crack['sinusoidal_analysis']['popt']
                    table_data.append({
                        '图像编号': result['image_name'],
                        '裂隙编号': crack['crack_id'],
                        '振幅R(mm)': f"{abs(popt[0]):.2f}",
                        '周期P(mm)': f"{abs(popt[1]):.2f}",
                        '相位β(rad)': f"{popt[2]:.3f}",
                        '中心线位置C(mm)': f"{popt[3]:.2f}",
                        'JRC值': f"{crack.get('jrc_best', 0):.2f}"
                    })
        
        df = pd.DataFrame(table_data)
        csv_path = os.path.join(self.output_dir, "table2_complex_crack_results.csv")
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"📊 表2结果已保存: {csv_path}")

if __name__ == "__main__":
    # 初始化并运行最终版分析器
    final_analyzer = FinalCrackAnalyzer(
        input_dir="附件3",
        output_dir="main"
    )
    final_analyzer.run_analysis()
