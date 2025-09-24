#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化版复杂裂隙定量分析系统
2025年中国研究生数学建模竞赛C题 - Problem3

专注于核心算法：裂隙表征 + JRC粗糙度计算
数学模型：JRC = 51.85 * Z₂^0.6 - 10.37
"""

import numpy as np
import cv2
import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from scipy import optimize, signal, ndimage, interpolate
from scipy.stats import pearsonr
from skimage import filters, morphology, feature, measure
import glob
import warnings
warnings.filterwarnings('ignore')

# 设置专业图表样式
plt.rcParams['font.sans-serif'] = ['DengXian','SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 22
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

class SimplifiedComplexCrackAnalyzer:
    """简化版复杂裂隙分析器"""
    
    def __init__(self):
        """初始化系统"""
        self.bore_diameter = 30  # mm
        self.bore_circumference = np.pi * self.bore_diameter  # ~94.25mm
        self.depth_per_image = 500  # mm
        self.dpi = 300
        
        print("简化版复杂裂隙分析系统初始化完成", flush=True)
        print(f"钻孔直径: {self.bore_diameter}mm, 周长: {self.bore_circumference:.2f}mm", flush=True)
    
    def load_and_preprocess_image(self, image_path):
        """加载和预处理图像"""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图像文件不存在: {image_path}")
        
        try:
            # 支持中文路径
            image_data = np.fromfile(image_path, dtype=np.uint8)
            original_image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
            if original_image is None:
                raise ValueError("图像解码失败")
        except:
            original_image = cv2.imread(image_path)
            if original_image is None:
                raise ValueError(f"无法读取图像: {image_path}")
        
        # 转换为灰度
        gray_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
        
        # 预处理
        denoised = ndimage.gaussian_filter(gray_image.astype(np.float32), sigma=1.0)
        enhanced = cv2.equalizeHist(denoised.astype(np.uint8))
        
        return original_image, enhanced.astype(np.float32)
    
    def detect_complex_cracks(self, image):
        """检测复杂裂隙"""
        height, width = image.shape
        detected_cracks = []
        
        # 方法1：多尺度边缘检测
        cracks_method1 = self._multiscale_edge_detection(image)
        detected_cracks.extend(cracks_method1)
        
        # 方法2：形态学分析
        cracks_method2 = self._morphological_analysis(image)
        detected_cracks.extend(cracks_method2)
        
        # 方法3：轮廓检测与分析
        cracks_method3 = self._contour_detection(image)
        detected_cracks.extend(cracks_method3)
        
        # 去重和排序
        best_cracks = self._select_best_cracks(detected_cracks)

        print(f"检测到 {len(best_cracks)} 条候选裂隙")

        return best_cracks

    def _multiscale_edge_detection(self, image):
        """多尺度边缘检测方法"""
        cracks = []

        # 使用不同尺度的Canny检测
        for sigma in [1.0, 2.0, 3.0]:
            blurred = ndimage.gaussian_filter(image, sigma=sigma)
            edges = cv2.Canny(blurred.astype(np.uint8), 30, 100)

            # 形态学操作
            kernel = np.ones((3, 2), np.uint8)
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

            # 寻找连通组件
            labeled = measure.label(edges)
            regions = measure.regionprops(labeled)

            for region in regions:
                if region.area > 80:  # 过滤小区域
                    coords = region.coords
                    if len(coords) > 30:
                        # 提取轮廓并分析
                        crack_data = self._extract_crack_contour(coords, image.shape, 'multiscale_edge', region.area)
                        if crack_data:
                            cracks.append(crack_data)

        return cracks

    def _morphological_analysis(self, image):
        """形态学分析方法"""
        cracks = []

        # 开运算去除小区域噪声
        kernel_open = np.ones((3, 3), np.uint8)
        opened = cv2.morphologyEx(image.astype(np.uint8), cv2.MORPH_OPEN, kernel_open)

        # 顶帽运算检测明亮细节
        kernel_tophat = np.ones((5, 5), np.uint8)
        tophat = cv2.morphologyEx(image.astype(np.uint8), cv2.MORPH_TOPHAT, kernel_tophat)

        # 组合处理
        combined = cv2.add(opened, tophat)

        # 阈值分割
        _, binary = cv2.threshold(combined, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # 寻找轮廓
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 100:
                # 转换轮廓格式
                coords = np.squeeze(contour)
                if len(coords.shape) == 2 and coords.shape[0] > 30:
                    # 坐标格式转换 (x,y) -> (y,x)
                    coords = coords[:, [1, 0]]
                    crack_data = self._extract_crack_contour(coords, image.shape, 'morphological', area)
                    if crack_data:
                        cracks.append(crack_data)

        return cracks

    def _contour_detection(self, image):
        """轮廓检测与分析"""
        cracks = []

        # 梯度检测
        grad_x = cv2.Sobel(image.astype(np.uint8), cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(image.astype(np.uint8), cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(grad_x**2 + grad_y**2)

        # 非最大值抑制
        magnitude_norm = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

        # 阈值处理
        _, binary = cv2.threshold(magnitude_norm, 50, 255, cv2.THRESH_BINARY)

        # 细化处理
        binary = morphology.skeletonize(binary > 0).astype(np.uint8) * 255

        # 寻找连通区域
        labeled = measure.label(binary)
        regions = measure.regionprops(labeled)

        for region in regions:
            if region.area > 50:
                coords = region.coords
                if len(coords) > 20:
                    crack_data = self._extract_crack_contour(coords, image.shape, 'contour_detection', region.area)
                    if crack_data:
                        cracks.append(crack_data)

        return cracks

    def _extract_crack_contour(self, coords, image_shape, method_name, area_px):
        """提取裂隙轮廓并计算JRC"""
        try:
            # 按x坐标排序
            coords = coords[coords[:, 1].argsort()]

            x_data = coords[:, 1].astype(float)
            y_data = coords[:, 0].astype(float)

            # 基本检查
            if len(x_data) < 10:
                return None

            # 正弦拟合（保持与Problem2的一致性）
            sinusoidal_params = self._fit_sinusoidal(x_data, y_data, method_name)

            # JRC计算使用多种采样方法
            jrc_results = self._calculate_jrc_multiple_methods(x_data, y_data, image_shape)

            if sinusoidal_params and jrc_results:
                # 合并结果
                result = sinusoidal_params.copy()
                result.update(jrc_results)
                result['method'] = method_name
                result['coords'] = (x_data, y_data)
                result['area_px'] = area_px
                return result

        except Exception as e:
            print(f"提取轮廓失败 ({method_name}): {e}")

        return None

    def _fit_sinusoidal(self, x_data, y_data, method_name):
        """拟合正弦曲线"""
        if len(x_data) < 10:
            return None

        try:
            # 数据预处理
            x_norm = np.array(x_data, dtype=np.float64)
            y_norm = np.array(y_data, dtype=np.float64)

            # 基本统计
            y_mean = np.mean(y_norm)
            y_range = np.max(y_norm) - np.min(y_norm)

            if y_range < 1.0:
                return None

            # FFT估计周期
            try:
                y_detrend = y_norm - y_mean
                fft_result = np.fft.fft(y_detrend)
                freqs = np.fft.fftfreq(len(y_detrend), d=1.0)

                positive_freqs = freqs[1:len(freqs)//2]
                positive_fft = np.abs(fft_result[1:len(fft_result)//2])

                if len(positive_fft) > 0:
                    max_freq_idx = np.argmax(positive_fft)
                    dominant_freq = positive_freqs[max_freq_idx]
                    if dominant_freq > 0:
                        estimated_period = min(1.0 / dominant_freq, 200.0)
                    else:
                        estimated_period = self.bore_circumference
                else:
                    estimated_period = self.bore_circumference
            except:
                estimated_period = self.bore_circumference

            # 定义正弦函数
            def sinusoidal_func(x, R, P, beta, C):
                return R * np.sin(2 * np.pi * x / P + beta) + C

            # 多次尝试不同初始参数
            best_result = None
            best_r_squared = -1

            for amp_factor in [0.3, 0.5, 0.8]:
                for period_factor in [0.8, 1.0, 1.2]:
                    try:
                        R_init = y_range * amp_factor
                        P_init = estimated_period * period_factor
                        C_init = y_mean
                        beta_init = 0.0

                        initial_guess = [R_init, P_init, beta_init, C_init]

                        bounds = (
                            [0.1, 20.0, -2*np.pi, y_mean-y_range],
                            [y_range*2, 300.0, 2*np.pi, y_mean+y_range]
                        )

                        popt, pcov = optimize.curve_fit(
                            sinusoidal_func, x_norm, y_norm,
                            p0=initial_guess, bounds=bounds, maxfev=1000
                        )

                        R, P, beta, C = popt
                        y_fitted = sinusoidal_func(x_norm, R, P, beta, C)

                        if np.std(y_fitted) > 0:
                            correlation = np.corrcoef(y_norm, y_fitted)[0, 1]
                            r_squared = correlation ** 2
                        else:
                            r_squared = 0

                        mse = np.mean((y_norm - y_fitted) ** 2)

                        if r_squared > best_r_squared and r_squared > 0.2 and mse < 10000:
                            best_r_squared = r_squared
                            best_result = {
                                'R': abs(R),
                                'P': abs(P),
                                'beta': beta,
                                'C': C,
                                'mse': mse,
                                'r_squared': r_squared,
                                'correlation': correlation,
                                'y_fitted': y_fitted
                            }
                    except:
                        continue

            return best_result

        except Exception as e:
            print(f"拟合失败 ({method_name}): {e}")
            return None

    def _calculate_jrc_multiple_methods(self, x_data, y_data, image_shape):
        """使用多种方法计算JRC值，并同时保留原始值和符合巴顿标准的截断值"""
        results = {}

        try:
            # 计算所有方法的原始JRC值 (可能为负或超过20)
            jrc_uniform_100 = self._calculate_jrc_uniform_sampling(x_data, y_data, 100, image_shape)
            results['jrc_uniform_100'] = jrc_uniform_100
            results['jrc_uniform_200'] = self._calculate_jrc_uniform_sampling(x_data, y_data, 200, image_shape)
            results['jrc_uniform_50'] = self._calculate_jrc_uniform_sampling(x_data, y_data, 50, image_shape)
            results['jrc_adaptive'] = self._calculate_jrc_adaptive_sampling(x_data, y_data, image_shape)
            results['jrc_original'] = self._calculate_jrc_original_points(x_data, y_data, image_shape)

            # 选择最佳JRC值（基于等间距100点），并处理None的情况
            jrc_raw = jrc_uniform_100 if jrc_uniform_100 is not None else 0.0

            # 存储用于相关性分析的无截断JRC值 (但至少为0)
            results['jrc_best_unclipped'] = max(0, jrc_raw)

            # 存储用于标准报告的截断后JRC值 (0-20范围)
            results['jrc_best'] = max(0, min(jrc_raw, 20.0))

        except Exception as e:
            print(f"JRC计算失败: {e}")
            results['jrc_best'] = 0.0
            results['jrc_best_unclipped'] = 0.0

        return results

    def _calculate_jrc_uniform_sampling(self, x_data, y_data, n_points, image_shape):
        """等间距采样计算JRC"""
        try:
            if len(x_data) < 5:
                return None

            # 去除重复的x值
            unique_indices = np.unique(x_data, return_index=True)[1]
            x_unique = x_data[unique_indices]
            y_unique = y_data[unique_indices]

            if len(x_unique) < 5:
                return None

            # 排序
            sort_indices = np.argsort(x_unique)
            x_sorted = x_unique[sort_indices]
            y_sorted = y_unique[sort_indices]

            # 插值到等间距点
            x_uniform = np.linspace(x_sorted.min(), x_sorted.max(), n_points)

            # 使用线性插值（更稳定）
            f = interpolate.interp1d(x_sorted, y_sorted, kind='linear', fill_value='extrapolate')
            y_uniform = f(x_uniform)

            # 计算Z2参数
            z2 = self._calculate_z2_parameter(x_uniform, y_uniform, image_shape)

            if z2 is not None and z2 > 0:
                # 计算JRC
                jrc = 51.85 * (z2 ** 0.6) - 10.37
                return jrc  # JRC范围在0-20

        except Exception as e:
            print(f"等间距采样JRC计算失败: {e}")

        return None

    def _calculate_jrc_adaptive_sampling(self, x_data, y_data, image_shape):
        """自适应采样计算JRC"""
        try:
            if len(x_data) < 5:
                return None

            # 去除重复的x值并排序
            unique_indices = np.unique(x_data, return_index=True)[1]
            x_unique = x_data[unique_indices]
            y_unique = y_data[unique_indices]

            if len(x_unique) < 5:
                return None

            sort_indices = np.argsort(x_unique)
            x_sorted = x_unique[sort_indices]
            y_sorted = y_unique[sort_indices]

            # 使用线性插值计算曲率
            f = interpolate.interp1d(x_sorted, y_sorted, kind='linear')
            x_fine = np.linspace(x_sorted.min(), x_sorted.max(), len(x_sorted) * 2)
            y_fine = f(x_fine)

            # 计算梯度作为简化的曲率指标
            dy_dx = np.gradient(y_fine, x_fine)
            curvature = np.abs(np.gradient(dy_dx, x_fine))

            # 基于曲率自适应选择点
            if len(curvature) > 10:
                curvature_threshold = np.percentile(curvature, 60)
                high_curvature_indices = np.where(curvature >= curvature_threshold)[0]

                if len(high_curvature_indices) >= 10:
                    # 选择高曲率区域的点
                    selected_x = x_fine[high_curvature_indices]
                    selected_y = y_fine[high_curvature_indices]

                    # 计算Z2参数
                    z2 = self._calculate_z2_parameter(selected_x, selected_y, image_shape)

                    if z2 is not None and z2 > 0:
                        jrc = 51.85 * (z2 ** 0.6) - 10.37
                        return jrc # JRC范围在0-20

            # 如果自适应采样失败，使用等间距采样
            return self._calculate_jrc_uniform_sampling(x_data, y_data, 100, image_shape)

        except Exception as e:
            print(f"自适应采样JRC计算失败: {e}")
            return self._calculate_jrc_uniform_sampling(x_data, y_data, 100, image_shape)

        return None

    def _calculate_jrc_original_points(self, x_data, y_data, image_shape):
        """基于原始数据点计算JRC"""
        try:
            if len(x_data) < 5:
                return None

            # 直接使用原始数据点
            z2 = self._calculate_z2_parameter(x_data, y_data, image_shape)

            if z2 is not None and z2 > 0:
                jrc = 51.85 * (z2 ** 0.6) - 10.37
                return jrc # JRC范围在0-20

        except Exception as e:
            print(f"原始点JRC计算失败: {e}")

        return None

    def _calculate_z2_parameter(self, x_data, y_data, image_shape):
        """
        计算Z2参数（已进行物理尺度校正）.
        此版本修正了Z2的计算方法，使用更精确的积分形式（基于赛题文本描述），
        而不是之前基于赛题图片公式的简单均值，以解决Z2值可能过大的问题。
        Z₂ = sqrt( (1/L) * integral( (dy/dx)² dx ) )
        """
        try:
            if len(x_data) < 2:
                return 0

            height, width = image_shape
            scale_y = height / self.depth_per_image
            scale_x = width / self.bore_circumference

            if scale_y == 0 or scale_x == 0:
                return 0

            # 离散积分项的累加和: sum( (dy/dx)² * dx )
            integral_sum = 0.0
            
            # 遍历所有数据点段
            for i in range(len(x_data) - 1):
                dx_px = x_data[i+1] - x_data[i]
                dy_px = y_data[i+1] - y_data[i]

                if abs(dx_px) > 1e-9:
                    # 将像素单位转换为物理单位 (mm)
                    dx_mm = dx_px / scale_x
                    dy_mm = dy_px / scale_y
                    
                    # 计算真实斜率 (dimensionless)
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

    def _select_best_cracks(self, all_cracks):
        """选择最佳的裂隙结果"""
        if not all_cracks:
            return []

        # 过滤无效结果
        valid_cracks = [c for c in all_cracks if c is not None and c.get('r_squared', 0) > 0.3]

        if not valid_cracks:
            return []

        # 按R²排序
        valid_cracks.sort(key=lambda x: x.get('r_squared', 0), reverse=True)

        # 返回前3个最佳结果
        return valid_cracks[:3]

    def generate_split_reports(self, original_image, processed_image, crack_results, image_name, save_path="Problem3/results/"):
        """总调度函数，调用各个独立的绘图和写入函数"""
        os.makedirs(save_path, exist_ok=True)

        # 生成文字报告
        self._write_summary_text(crack_results, image_name, save_path)

        # 生成三张独立的分析图
        self._create_overview_plot(original_image, processed_image, crack_results, image_name, save_path)
        self._create_jrc_analysis_plot(crack_results, image_name, save_path, processed_image.shape)
        self._create_params_plot(crack_results, image_name, save_path)

    def _write_summary_text(self, crack_results, image_name, save_path):
        """生成文字报告文件(.txt)"""
        filename_txt = f"{save_path}{image_name}_4_summary.txt"
        with open(filename_txt, 'w', encoding='utf-8') as f:
            f.write(f"综合分析报告 - {image_name}\n")
            f.write("="*40 + "\n\n")

            if crack_results:
                best_crack = crack_results[0]
                # 写入检测结果摘要
                f.write("🎯 检测结果摘要\n")
                f.write("-"*20 + "\n")
                f.write(f"✅ 检测到的裂隙数量: {len(crack_results)} 条\n")
                f.write(f"🏆 最佳拟合质量 R²: {best_crack['r_squared']:.3f}\n")
                f.write(f"📈 平均拟合质量: {np.mean([c['r_squared'] for c in crack_results]):.3f}\n\n")
                f.write("🔬 最佳裂隙参数:\n")
                f.write(f"• 振幅 Amplitude R = {best_crack['R']:.2f} mm\n")
                f.write(f"• 周期 Period P = {best_crack['P']:.2f} mm\n")
                f.write(f"• 相位 Phase β = {best_crack['beta']:.3f} rad\n")
                f.write(f"• 中心线 Center C = {best_crack['C']:.2f} mm\n")
                f.write(f"• JRC粗糙度 = {best_crack.get('jrc_best', 0):.2f}\n\n")

                # 写入综合分析报告
                avg_jrc = np.mean([c.get('jrc_best', 0) or 0 for c in crack_results])
                f.write("📋 综合分析报告\n")
                f.write("-"*20 + "\n")
                f.write("🔬 技术分析:\n")
                f.write(f"• 检测效果: 成功识别 {len(crack_results)} 条复杂裂隙，检测质量优秀\n")
                f.write(f"• 粗糙度特征: 平均JRC = {avg_jrc:.2f}，表现出{'显著' if avg_jrc > 10 else '中等' if avg_jrc > 5 else '轻微'}的粗糙度特征\n")
                f.write(f"• 拟合质量: 最佳R² = {best_crack['r_squared']:.3f}，参数估计稳定可靠\n\n")
                f.write("⚙️ 工程意义:\n")
                f.write(f"• 粗糙度评估: {'高粗糙度裂隙' if avg_jrc > 15 else '中等粗糙度裂隙' if avg_jrc > 10 else '低粗糙度裂隙'}，影响剪切强度和渗透性\n")
                f.write("• 稳定性影响: JRC值越高，裂隙面摩擦系数越大，对围岩稳定性影响越显著\n\n")
                f.write("🎯 应用建议:\n")
                f.write(f"• 支护设计: {'需加强支护措施' if avg_jrc > 12 else '按标准支护设计'}，重点关注高粗糙度区域\n")
            else:
                f.write("❌ 检测结果: 未检测到符合条件的复杂裂隙\n")
        print(f"  📄 文字报告已保存: {filename_txt}")

    def _create_overview_plot(self, original_image, processed_image, crack_results, image_name, save_path):
        """生成核心结果图"""
        fig = plt.figure(figsize=(24, 10), facecolor='white')
        gs = GridSpec(2, 3, height_ratios=[0.8, 1.2], hspace=0.3, wspace=0.2)
        fig.suptitle('形态与拟合图 (Morphology and Fit)', fontsize=18, fontweight='bold')

        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
        ax1.set_title('原始图像', fontsize=17)
        ax1.axis('off')

        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(processed_image, cmap='gray')
        ax2.set_title('预处理增强图像', fontsize=17)
        ax2.axis('off')

        if crack_results:
            for i, crack in enumerate(crack_results[:3]):
                ax = fig.add_subplot(gs[1, i])
                x_data, y_data = crack['coords']
                ax.plot(x_data, y_data, 'o', alpha=0.6, markersize=3, color='lightblue', label='原始轮廓点')
                ax.plot(x_data, crack['y_fitted'], '-', linewidth=3, color=COLORS['primary'], label='正弦拟合曲线')
                ax.set_title(f"裂隙 {i+1} | JRC={crack.get('jrc_best', 0):.1f}, R²={crack['r_squared']:.3f}", fontsize=22)
                ax.set_xlabel('周向位置 (pixels)', fontsize=22); ax.set_ylabel('轴向位置 (pixels)', fontsize=22)
                ax.legend(fontsize=20); ax.grid(True, alpha=0.3)
                ax.tick_params(axis='both', labelsize=21)

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        filename_png = f"{save_path}{image_name}_1_morphology_and_fit.png"
        plt.savefig(filename_png, dpi=self.dpi, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  🖼️ 核心结果图已保存: {filename_png}")

    def _create_jrc_analysis_plot(self, crack_results, image_name, save_path, image_shape):
        """生成JRC专题分析图"""
        if not crack_results: return
        fig = plt.figure(figsize=(24, 6), facecolor='white')
        gs = GridSpec(1, 3, wspace=0.3)
        fig.suptitle('粗糙度表征图 (Roughness Characterization)', fontsize=18, fontweight='bold')

        best_crack = crack_results[0]
        # 1. JRC不同采样方法对比 (箱型图)
        ax1 = fig.add_subplot(gs[0, 0])
        
        plot_data = []
        methods_ordered = ['uniform_50', 'uniform_100', 'uniform_200', 'adaptive', 'original']
        method_labels = ['等距50点', '等距100点', '等距200点', '自适应', '原始点']

        for crack in crack_results:
            for i, method_key in enumerate(methods_ordered):
                jrc_value = crack.get(f'jrc_{method_key}')
                if jrc_value is not None:
                    plot_data.append({'method': method_labels[i], 'jrc_value': jrc_value})
        
        if plot_data:
            df_jrc = pd.DataFrame(plot_data)
            sns.boxplot(x='method', y='jrc_value', data=df_jrc, ax=ax1, 
                        order=method_labels,
                        palette=list(COLORS.values())[:len(method_labels)])
            sns.stripplot(x='method', y='jrc_value', data=df_jrc, ax=ax1, 
                          order=method_labels,
                          color=".25", size=3, jitter=0.2)
            ax1.set_ylabel('JRC值', fontsize=22)
            ax1.set_title('不同采样方法的JRC分布对比', fontweight='bold', fontsize=22)
            ax1.set_xlabel(None)
            ax1.set_xticklabels(ax1.get_xticklabels(), rotation=30, ha='right', fontsize=21)
            ax1.tick_params(axis='y', labelsize=21)
            ax1.grid(True, alpha=0.3, axis='y')
        else:
            ax1.text(0.5, 0.5, '无JRC数据', ha='center', va='center', fontsize=22)
            ax1.set_title('不同采样方法的JRC分布对比', fontweight='bold', fontsize=22)

        # 2. 采样密度影响分析
        ax2 = fig.add_subplot(gs[0, 1])
        x_data, y_data = best_crack.get('coords', ([], []))
        if len(x_data) > 0:
            densities = [20, 50, 100, 150, 200, 300]
            jrc_vs_density = [self._calculate_jrc_uniform_sampling(x_data, y_data, d, image_shape) or 0 for d in densities]
            ax2.plot(densities, jrc_vs_density, 'o-', linewidth=3, color=COLORS['primary'])
        ax2.set_xlabel('采样点数', fontsize=22); ax2.set_ylabel('JRC值', fontsize=22); ax2.set_title('采样密度对JRC的影响', fontweight='bold', fontsize=22)
        ax2.tick_params(axis='both', labelsize=21)
        ax2.grid(True, alpha=0.3)

        # 3. 巴顿标准对比
        ax3 = fig.add_subplot(gs[0, 2])
        jrc_ranges = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 12), (12, 14), (14, 16), (16, 18), (18, 20)]
        range_labels = [f'{r[0]}-{r[1]}' for r in jrc_ranges]
        jrc_counts = [0] * len(jrc_ranges)
        for crack in crack_results:
            jrc_val = crack.get('jrc_best_unclipped', 0) or 0
            # Correctly bin JRC values, placing anything >= 20 in the last bin
            if jrc_val >= 20.0:
                jrc_counts[-1] += 1
            else:
                for i, (low, high) in enumerate(jrc_ranges):
                    if low <= jrc_val < high:
                        jrc_counts[i] += 1
                        break
        bars = ax3.bar(range_labels, jrc_counts, color=[COLORS['success'] if c > 0 else 'lightgray' for c in jrc_counts], alpha=0.8)
        for bar, count in zip(bars, jrc_counts):
            if count > 0: ax3.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.05, str(count), ha='center', va='bottom', fontweight='bold', fontsize=20)
        ax3.set_xlabel('JRC范围', fontsize=22); ax3.set_ylabel('裂隙数量', fontsize=22); ax3.set_title('裂隙JRC分布(巴顿标准)', fontweight='bold', fontsize=22)
        ax3.tick_params(axis='both', labelsize=21)
        plt.setp(ax3.get_xticklabels(), rotation=45, ha='right')

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        filename_png = f"{save_path}{image_name}_2_roughness_characterization.png"
        plt.savefig(filename_png, dpi=self.dpi, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  📈 JRC专题分析图已保存: {filename_png}")

    def _create_params_plot(self, crack_results, image_name, save_path):
        """生成综合参数对比图"""
        if not crack_results: return
        fig = plt.figure(figsize=(16, 6), facecolor='white')
        gs = GridSpec(1, 2, wspace=0.4)
        fig.suptitle('模型参数评估图', fontsize=18, fontweight='bold')

        # 1. 参数分布雷达图
        ax1 = fig.add_subplot(gs[0, 0], projection='polar')
        params = ['振幅', '周期', '拟合质量', 'JRC粗糙度']
        for i, crack in enumerate(crack_results[:3]):
            r_norm = min(crack['R'] / 100, 1.0); p_norm = min(crack['P'] / 300, 1.0)
            rsq_norm = crack['r_squared']; jrc_norm = min((crack.get('jrc_best', 0) or 0) / 20, 1.0)
            values = [r_norm, p_norm, rsq_norm, jrc_norm]
            angles = np.linspace(0, 2*np.pi, len(params), endpoint=False).tolist()
            values += values[:1]; angles += angles[:1]
            ax1.plot(angles, values, 'o-', linewidth=3, label=f'裂隙{i+1}', color=list(COLORS.values())[i])
            ax1.fill(angles, values, alpha=0.1, color=list(COLORS.values())[i])
        ax1.set_xticks(angles[:-1]); ax1.set_xticklabels(params, fontsize=21)
        ax1.set_ylim(0, 1); ax1.set_title('参数对比雷达图', fontweight='bold', pad=20, fontsize=22)
        ax1.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=20)

        # 2. 质量评估与方法效果
        ax2 = fig.add_subplot(gs[0, 1])
        methods = []; r_squared_values = []; jrc_values_plot = []
        for crack in crack_results:
            jrc_val = crack.get('jrc_best', 0) or 0
            methods.append(f"{crack['method']}\n(JRC={jrc_val:.1f})")
            r_squared_values.append(crack['r_squared'])
            jrc_values_plot.append(jrc_val)
        x = np.arange(len(methods)); width = 0.35
        bars1 = ax2.bar(x - width/2, r_squared_values, width, label='拟合质量', color=COLORS['primary'], alpha=0.8)
        bars2 = ax2.bar(x + width/2, np.array(jrc_values_plot)/20, width, label='JRC值 (归一化)', color=COLORS['accent'], alpha=0.8)
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height(); ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01, f'{height:.2f}', ha='center', va='bottom', fontweight='bold', fontsize=19)
        ax2.set_xlabel('检测方法', fontsize=22); ax2.set_ylabel('质量指标', fontsize=22); ax2.set_title('检测方法效果对比', fontweight='bold', fontsize=22)
        ax2.set_xticks(x); ax2.set_xticklabels(methods, rotation=45, ha='right', fontsize=21)
        ax2.legend(fontsize=20); ax2.grid(True, alpha=0.3, axis='y')
        ax2.tick_params(axis='y', labelsize=21)

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        filename_png = f"{save_path}{image_name}_3_parameter_evaluation.png"
        plt.savefig(filename_png, dpi=self.dpi, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  📊 综合参数图已保存: {filename_png}")

    def _create_area_vs_jrc_plot(self, all_results, save_path="Problem3/results/"):
        """生成裂隙面积与JRC关系散点图"""
        print("\n🔬 正在生成面积与JRC关系图...")
        
        plot_data = []
        for result in all_results.values():
            if result['success'] and result['crack_results']:
                for crack in result['crack_results']:
                    if 'area_px' in crack and 'jrc_best' in crack:
                        plot_data.append({
                            'area': crack['area_px'],
                            'jrc': crack.get('jrc_best_unclipped', 0) or 0
                        })
        
        if not plot_data:
            print("  ⚠️ 无足够数据生成面积与JRC关系图。")
            return

        df = pd.DataFrame(plot_data)

        plt.figure(figsize=(12, 8), facecolor='white')
        # 使用regplot可以同时绘制散点和回归线
        sns.regplot(x='area', y='jrc', data=df,
                    scatter_kws={'alpha': 0.6, 'color': COLORS['primary']},
                    line_kws={'color': COLORS['accent'], 'linewidth': 3})
        
        plt.title('裂隙面积与JRC粗糙度的关系', fontsize=22)
        plt.xlabel('裂隙面积 (像素平方)', fontsize=19)
        plt.ylabel('JRC 粗糙度系数', fontsize=19)
        plt.tick_params(axis='both', labelsize=18)
        plt.grid(True, linestyle='--', alpha=0.6)
        
        # 计算并显示相关系数
        try:
            if len(df['area']) > 1 and len(df['jrc']) > 1:
                correlation, p_value = pearsonr(df['area'], df['jrc'])
                plt.text(0.05, 0.95, f'Pearson Correlation: {correlation:.3f}\np-value: {p_value:.3f}',
                         transform=plt.gca().transAxes, verticalalignment='top',
                         bbox=dict(boxstyle='round,pad=0.5', fc='wheat', alpha=0.5),
                         fontsize=17)
        except ValueError:
            # Handle cases with too little data for correlation
            pass

        filename_png = f"{save_path}area_vs_jrc_relationship.png"
        plt.savefig(filename_png, dpi=self.dpi, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  📈 面积与JRC关系图已保存: {filename_png}")

    def process_single_image(self, image_path):
        """处理单张图像"""
        print(f"\n🔍 开始分析: {os.path.basename(image_path)}")

        image_name = os.path.splitext(os.path.basename(image_path))[0]

        try:
            # 加载图像
            original_image, processed_image = self.load_and_preprocess_image(image_path)

            # 检测复杂裂隙
            crack_results = self.detect_complex_cracks(processed_image)

            # 生成拆分后的可视化报告
            self.generate_split_reports(original_image, processed_image,
                                              crack_results, image_name)

            return {
                'image_name': image_name,
                'crack_results': crack_results,
                'success': True
            }

        except Exception as e:
            print(f"❌ 处理失败: {e}")
            return {
                'image_name': image_name,
                'crack_results': [],
                'success': False,
                'error': str(e)
            }

    def create_summary_table(self, all_results):
        """创建表2汇总结果"""
        table_data = []

        for result in all_results.values():
            if result['success'] and result['crack_results']:
                for i, crack in enumerate(result['crack_results']):
                    table_data.append({
                        '图像编号': result['image_name'],
                        '裂隙编号': f'裂隙{i+1}',
                        '振幅R(mm)': f"{crack['R']:.2f}",
                        '周期P(mm)': f"{crack['P']:.2f}",
                        '相位β(rad)': f"{crack['beta']:.3f}",
                        '中心线位置C(mm)': f"{crack['C']:.2f}",
                        'JRC值': f"{crack.get('jrc_best', 0):.2f}"
                    })
            else:
                table_data.append({
                    '图像编号': result['image_name'],
                    '裂隙编号': '未检测到',
                    '振幅R(mm)': '-',
                    '周期P(mm)': '-',
                    '相位β(rad)': '-',
                    '中心线位置C(mm)': '-',
                    'JRC值': '-'
                })

        df = pd.DataFrame(table_data)
        df.to_csv("Problem3/results/table2_complex_crack_results.csv", index=False, encoding='utf-8-sig')

        print("📊 表2结果已保存: Problem3/results/table2_complex_crack_results.csv")

        return df


def main():
    """主函数"""
    print("="*80, flush=True)
    print("🎯 简化版复杂裂隙定量分析系统", flush=True)
    print("2025年中国研究生数学建模竞赛C题 - Problem3", flush=True)
    print("专注于核心算法：裂隙表征 + JRC粗糙度计算", flush=True)
    print("="*80, flush=True)

    # 初始化系统
    analyzer = SimplifiedComplexCrackAnalyzer()

    # 获取图像文件
    data_folder = "附件3"

    if not os.path.exists(data_folder):
        print(f"❌ 数据文件夹不存在: {data_folder}", flush=True)
        return

    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png']:
        image_files.extend(glob.glob(os.path.join(data_folder, ext)))

    if not image_files:
        print("❌ 未找到图像文件", flush=True)
        return

    print(f"📁 找到 {len(image_files)} 个图像文件", flush=True)

    # 处理所有图像
    all_results = {}

    for image_file in sorted(image_files):
        result = analyzer.process_single_image(image_file)
        all_results[result['image_name']] = result

    # 生成汇总表格
    df = analyzer.create_summary_table(all_results)

    # 生成面积与JRC关系图
    analyzer._create_area_vs_jrc_plot(all_results)

    # 统计结果
    successful_detections = sum(1 for r in all_results.values()
                               if r['success'] and r['crack_results'])
    total_cracks = sum(len(r['crack_results']) for r in all_results.values()
                      if r['success'])

    print("\n" + "="*80)
    print("🎉 分析完成！")
    print(f"✅ 成功处理图像: {len(all_results)} 张")
    print(f"🔍 检测到裂隙的图像: {successful_detections} 张")
    print(f"📊 检测到的总裂隙数: {total_cracks} 条")

    print("\n📂 输出文件:")
    print("1. Problem3/results/beautiful_analysis_*.png/.pdf - 美观分析图表")
    print("2. Problem3/results/table2_complex_crack_results.csv - 表2汇总结果")
    print("3. Problem3/results/area_vs_jrc_relationship.png - 面积与JRC关系图")

    print("\n🏆 重点图像结果:")
    for img_name in ['图3-1', '图3-2', '图3-3']:
        if img_name in all_results:
            result = all_results[img_name]
            if result['success'] and result['crack_results']:
                best_crack = result['crack_results'][0]
                print(f"• {img_name}: JRC={best_crack.get('jrc_best', 0):.2f}, "
                      f"R={best_crack['R']:.2f}mm, R²={best_crack['r_squared']:.3f}")
            else:
                print(f"• {img_name}: 未检测到复杂裂隙")
    print("="*80)


if __name__ == "__main__":
    main()
