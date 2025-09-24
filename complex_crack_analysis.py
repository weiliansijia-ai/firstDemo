#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
复杂裂隙的定量分析建模

问题3：基于JRC粗糙度分析的复杂裂隙表征
使用经验公式 JRC = 51.85 * Z2^0.6 - 10.37 计算粗糙度轮廓指数
"""

import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
import matplotlib
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from scipy import optimize, signal, ndimage, interpolate
from scipy.stats import pearsonr
import pandas as pd
from datetime import datetime
import warnings
from skimage import morphology, measure
warnings.filterwarnings('ignore')

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['DengXian','SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False

class ComplexCrackAnalyzer:
    """复杂裂隙分析系统"""
    
    def __init__(self, input_dir="../附件3", output_dir="./"):
        self.input_dir = os.path.abspath(input_dir)
        self.output_dir = output_dir
        self.bore_diameter = 30  # mm
        self.bore_circumference = np.pi * self.bore_diameter  # 钻孔周长
        self.depth_per_image = 500 # mm
        self.results = []
        
    def load_image(self, image_path):
        """加载和预处理图像"""
        with open(image_path, "rb") as stream:
            bytes_data = bytearray(stream.read())
            numpy_array = np.asarray(bytes_data, dtype=np.uint8)
        
        image = cv2.imdecode(numpy_array, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"无法加载图像: {image_path}")
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        return image_rgb, gray
    
    def mathematical_crack_detection(self, gray_image):
        """数学建模方法 - 增强的裂隙检测"""
        
        # 1. 多尺度边缘检测
        edges_1 = cv2.Canny(gray_image, 30, 100)
        edges_2 = cv2.Canny(gray_image, 50, 150)
        edges_3 = cv2.Canny(gray_image, 70, 200)
        
        # 融合不同尺度的边缘
        combined_edges = edges_1 | edges_2 | edges_3
        
        # 2. 梯度幅值检测
        grad_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(grad_x**2 + grad_y**2)
        
        # 自适应阈值
        grad_threshold = np.percentile(gradient_mag, 82)
        grad_binary = gradient_mag > grad_threshold
        
        # 3. 形态学处理
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        combined = combined_edges | grad_binary.astype(np.uint8)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
        
        return combined.astype(bool)
    
    def statistical_crack_detection(self, gray_image):
        """统计建模方法 - 基于多种统计特征"""
        
        h, w = gray_image.shape
        
        # 1. 局部统计特征
        window_sizes = [3, 5, 7]
        stat_masks = []
        
        for ws in window_sizes:
            kernel = np.ones((ws, ws)) / (ws**2)
            local_mean = cv2.filter2D(gray_image.astype(np.float32), -1, kernel)
            local_sq_mean = cv2.filter2D((gray_image.astype(np.float32))**2, -1, kernel)
            local_std = np.sqrt(np.maximum(local_sq_mean - local_mean**2, 0))
            
            # 统计阈值
            std_threshold = np.percentile(local_std, 85)
            stat_mask = local_std > std_threshold
            stat_masks.append(stat_mask)
        
        # 2. 强度特征
        intensity_threshold = np.percentile(gray_image, 25)
        dark_mask = gray_image < intensity_threshold
        
        # 3. 纹理特征 (LBP)
        from skimage.feature import local_binary_pattern
        lbp = local_binary_pattern(gray_image, 8, 1, method='uniform')
        lbp_var = ndimage.generic_filter(lbp, np.var, size=5)
        lbp_threshold = np.percentile(lbp_var, 80)
        lbp_mask = lbp_var > lbp_threshold
        
        # 融合所有特征
        combined_stat = np.zeros_like(gray_image, dtype=bool)
        for stat_mask in stat_masks:
            combined_stat |= stat_mask
        
        combined_stat = combined_stat & dark_mask & lbp_mask
        
        return combined_stat
    
    def machine_learning_crack_detection(self, gray_image):
        """机器学习方法 - 基于特征的分类"""
        
        # 提取特征
        features = self.extract_ml_features(gray_image)
        h, w, n_features = features.shape
        
        # 创建伪标签 (基于统计和数学方法的结果)
        math_result = self.mathematical_crack_detection(gray_image)
        stat_result = self.statistical_crack_detection(gray_image)
        pseudo_labels = math_result | stat_result
        
        # 准备训练数据
        n_samples = min(5000, h * w // 20)
        y_idx, x_idx = np.random.randint(0, h, n_samples), np.random.randint(0, w, n_samples)
        
        X_train = features[y_idx, x_idx]
        y_train = pseudo_labels[y_idx, x_idx]
        
        # 训练随机森林
        from sklearn.ensemble import RandomForestClassifier
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)
        
        # 预测
        features_flat = features.reshape(-1, n_features)
        predictions = rf.predict(features_flat)
        result = predictions.reshape(h, w).astype(bool)
        
        return result
    
    def extract_ml_features(self, gray_image):
        """提取机器学习特征"""
        
        # 1. 强度特征
        intensity = gray_image.astype(np.float32) / 255.0
        
        # 2. 梯度特征
        grad_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)
        grad_dir = np.arctan2(grad_y, grad_x)
        
        # 归一化
        grad_mag = grad_mag / (np.max(grad_mag) + 1e-8)
        grad_dir = (grad_dir + np.pi) / (2 * np.pi)
        
        # 3. 多尺度特征
        blurred_1 = cv2.GaussianBlur(intensity, (3, 3), 1)
        blurred_2 = cv2.GaussianBlur(intensity, (5, 5), 2)
        
        # 4. 边缘特征
        edges = cv2.Canny(gray_image, 50, 150) / 255.0
        
        # 5. 局部统计特征
        kernel = np.ones((5, 5)) / 25
        local_mean = cv2.filter2D(intensity, -1, kernel)
        local_var = cv2.filter2D(intensity**2, -1, kernel) - local_mean**2
        
        # 组合特征
        features = np.stack([
            intensity, grad_mag, grad_dir, 
            blurred_1, blurred_2, edges, 
            local_mean, local_var
        ], axis=-1)
        
        return features
    
    def deep_learning_crack_detection(self, gray_image):
        """深度学习方法 - 基于神经网络的像素分类"""
        
        # 提取深度特征
        deep_features = self.extract_deep_features(gray_image)
        h, w, n_features = deep_features.shape
        
        # 使用多层感知器进行分类
        # 创建训练数据
        math_result = self.mathematical_crack_detection(gray_image)
        stat_result = self.statistical_crack_detection(gray_image)
        combined_labels = math_result | stat_result
        
        # 采样训练数据
        n_samples = min(3000, h * w // 30)
        y_idx, x_idx = np.random.randint(0, h, n_samples), np.random.randint(0, w, n_samples)
        
        X_train = deep_features[y_idx, x_idx]
        y_train = combined_labels[y_idx, x_idx]
        
        # 训练MLP
        mlp = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
        mlp.fit(X_train, y_train.astype(float))
        
        # 预测
        features_flat = deep_features.reshape(-1, n_features)
        predictions = mlp.predict(features_flat)
        result = (predictions > 0.5).reshape(h, w)
        
        return result
    
    def extract_deep_features(self, gray_image):
        """提取深度特征"""
        
        # 多方向边缘检测算子
        kernels = [
            np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]]),  # 水平
            np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]),  # 垂直
            np.array([[-1, -1, 0], [-1, 0, 1], [0, 1, 1]]),  # 对角线1
            np.array([[0, -1, -1], [1, 0, -1], [1, 1, 0]]),   # 对角线2
            np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]),   # Sobel X
            np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])    # Sobel Y
        ]
        
        edge_responses = []
        for kernel in kernels:
            response = cv2.filter2D(gray_image.astype(np.float32), -1, kernel)
            edge_responses.append(response)
        
        # 多尺度高斯滤波
        scales = [0.5, 1.0, 2.0, 4.0]
        scale_features = []
        for sigma in scales:
            if sigma < 1.0:
                ksize = 3
            else:
                ksize = int(6 * sigma + 1)
                if ksize % 2 == 0:
                    ksize += 1
            
            blurred = cv2.GaussianBlur(gray_image.astype(np.float32), (ksize, ksize), sigma)
            laplacian = cv2.Laplacian(blurred, cv2.CV_32F)
            scale_features.append(laplacian)
        
        # 组合所有特征
        all_features = edge_responses + scale_features
        features = np.stack(all_features, axis=-1)
        
        # 归一化
        features = (features - np.mean(features, axis=(0, 1))) / (np.std(features, axis=(0, 1)) + 1e-8)
        
        return features
    
    def extract_crack_contours(self, binary_mask):
        """提取裂隙轮廓"""
        
        # 连通分量分析
        labeled = measure.label(binary_mask)
        regions = measure.regionprops(labeled)
        
        contours = []
        for region in regions:
            if region.area >= 50:  # 最小面积阈值
                # 获取轮廓
                mask = (labeled == region.label)
                contour_coords = measure.find_contours(mask.astype(float), 0.5)
                
                if len(contour_coords) > 0:
                    # 选择最长的轮廓
                    longest_contour = max(contour_coords, key=len)
                    if len(longest_contour) >= 20:  # 最小点数
                        contours.append(longest_contour)
        
        return contours
    
    def fit_sinusoidal_parameters(self, contour):
        """拟合正弦参数并返回R²"""
        
        try:
            # 提取坐标
            y_coords = contour[:, 0]
            x_coords = contour[:, 1]
            
            # 按x坐标排序
            sorted_idx = np.argsort(x_coords)
            x_sorted = x_coords[sorted_idx]
            y_sorted = y_coords[sorted_idx]
            
            # 去除重复的x值
            unique_x, unique_idx = np.unique(x_sorted, return_index=True)
            unique_y = y_sorted[unique_idx]
            
            if len(unique_x) < 10:
                return None
            
            y_mean = np.mean(unique_y)
            y_range = np.max(unique_y) - np.min(unique_y)
            x_range = np.max(unique_x) - np.min(unique_x)
            
            def sinusoidal_func(x, R, P, beta, C):
                return R * np.sin(2 * np.pi * x / P + beta) + C
            
            period_candidates = [x_range, x_range/2, x_range*2, self.bore_circumference]
            best_result = None
            best_r_squared = -1
            
            for P_init in period_candidates:
                try:
                    bounds = (
                        [0.1, P_init*0.3, -2*np.pi, y_mean-y_range],
                        [y_range*3, P_init*3, 2*np.pi, y_mean+y_range]
                    )
                    p0 = [y_range/2, P_init, 0, y_mean]
                    
                    popt, _ = optimize.curve_fit(
                        sinusoidal_func, unique_x, unique_y,
                        p0=p0, bounds=bounds, maxfev=2000
                    )
                    
                    y_fitted = sinusoidal_func(unique_x, *popt)
                    ss_res = np.sum((unique_y - y_fitted) ** 2)
                    ss_tot = np.sum((unique_y - np.mean(unique_y)) ** 2)
                    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
                    
                    if r_squared > best_r_squared:
                        best_r_squared = r_squared
                        best_result = {'popt': popt, 'r_squared': r_squared}
                        
                except:
                    continue
            
            return best_result
            
        except Exception as e:
            return None
    
    def extract_contour_coordinates(self, contour, method='uniform', N=100):
        """提取轮廓线的离散坐标点"""
        
        # 提取坐标
        y_coords = contour[:, 0]
        x_coords = contour[:, 1]
        
        # 按x坐标排序
        sorted_idx = np.argsort(x_coords)
        x_sorted = x_coords[sorted_idx]
        y_sorted = y_coords[sorted_idx]

        # 去除重复的x值，避免插值错误
        unique_x, unique_idx = np.unique(x_sorted, return_index=True)
        unique_y = y_sorted[unique_idx]

        if method == 'uniform':
            # 等间距采样
            x_min, x_max = np.min(unique_x), np.max(unique_x)
            x_uniform = np.linspace(x_min, x_max, N)
            
            # 插值获取对应的y值
            if len(unique_x) > 1:
                f = interpolate.interp1d(unique_x, unique_y, kind='linear', 
                                       bounds_error=False, fill_value='extrapolate')
                y_uniform = f(x_uniform)
                return x_uniform, y_uniform
            else:
                return unique_x, unique_y
                
        elif method == 'adaptive':
            # 自适应采样：在曲率大的地方采样更密
            if len(x_sorted) < 3:
                return x_sorted, y_sorted
            
            # 计算曲率
            dx = np.gradient(x_sorted)
            dy = np.gradient(y_sorted)
            d2x = np.gradient(dx)
            d2y = np.gradient(dy)
            
            curvature = np.abs(dx * d2y - dy * d2x) / (dx**2 + dy**2)**1.5
            curvature = np.nan_to_num(curvature)
            
            # 基于曲率确定采样密度
            curvature_normalized = curvature / (np.max(curvature) + 1e-8)
            sampling_density = 1 + 2 * curvature_normalized  # 1-3倍密度
            
            # 生成自适应采样点
            cumulative_length = np.cumsum(np.sqrt(np.diff(x_sorted)**2 + np.diff(y_sorted)**2))
            cumulative_length = np.insert(cumulative_length, 0, 0)
            
            # 重新采样
            total_length = cumulative_length[-1]
            target_points = []
            current_length = 0
            
            for i in range(len(x_sorted)-1):
                density = sampling_density[i]
                segment_length = cumulative_length[i+1] - cumulative_length[i]
                n_points = max(1, int(density * segment_length / total_length * N))
                
                for j in range(n_points):
                    ratio = j / max(1, n_points-1)
                    length = cumulative_length[i] + ratio * segment_length
                    target_points.append(length)
            
            # 插值获取坐标
            if len(target_points) > 0:
                f_x = interpolate.interp1d(cumulative_length, x_sorted, kind='linear',
                                         bounds_error=False, fill_value='extrapolate')
                f_y = interpolate.interp1d(cumulative_length, y_sorted, kind='linear',
                                         bounds_error=False, fill_value='extrapolate')
                
                x_adaptive = f_x(target_points)
                y_adaptive = f_y(target_points)
                return x_adaptive, y_adaptive
            else:
                return x_sorted, y_sorted
                
        elif method == 'curvature_based':
            # 基于曲率的关键点采样
            if len(x_sorted) < 5:
                return x_sorted, y_sorted
            
            # 计算二阶导数（曲率的近似）
            d2y = np.gradient(np.gradient(y_sorted, x_sorted), x_sorted)
            d2y = np.abs(d2y)
            
            # 找到曲率变化显著的点
            curvature_threshold = np.percentile(d2y, 70)
            key_points = np.where(d2y > curvature_threshold)[0]
            
            # 添加起点和终点
            key_points = np.unique(np.concatenate([[0], key_points, [len(x_sorted)-1]]))
            
            # 如果关键点太少，使用等间距补充
            if len(key_points) < N // 2:
                additional_points = np.linspace(0, len(x_sorted)-1, N-len(key_points), dtype=int)
                key_points = np.unique(np.concatenate([key_points, additional_points]))
            
            return x_sorted[key_points], y_sorted[key_points]
        
        else:
            return x_sorted, y_sorted
    
    def calculate_Z2(self, x_data, y_data, image_shape):
        """
        计算Z2参数（已进行物理尺度校正）.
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
    
    def calculate_JRC(self, Z2):
        """计算JRC值"""
        
        if Z2 <= 0:
            return 0
        
        # 使用经验公式：JRC = 51.85 * Z2^0.6 - 10.37
        JRC = 51.85 * (Z2 ** 0.6) - 10.37
        
        # JRC值应该在0-20范围内
        JRC = np.clip(JRC, 0, 20)
        
        return JRC
    
    def analyze_sampling_methods(self, contour, image_shape):
        """分析不同采样方法对JRC计算的影响"""
        
        sampling_methods = ['uniform', 'adaptive', 'curvature_based']
        N_values = [50, 100, 200, 300]
        
        results = {}
        
        for method in sampling_methods:
            results[method] = {}
            for N in N_values:
                try:
                    x_coords, y_coords = self.extract_contour_coordinates(contour, method, N)
                    Z2 = self.calculate_Z2(x_coords, y_coords, image_shape)
                    JRC = self.calculate_JRC(Z2)
                    results[method][N] = {'Z2': Z2, 'JRC': JRC, 'n_points': len(x_coords)}
                except:
                    results[method][N] = {'Z2': 0, 'JRC': 0, 'n_points': 0}
        
        return results
    
    def calculate_crack_area(self, contour):
        """计算裂隙面积"""
        
        try:
            # 使用Shoelace公式计算多边形面积
            x = contour[:, 1]
            y = contour[:, 0]
            
            area = 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
            return area
        except:
            return 0

    def _select_best_cracks(self, all_cracks):
        """根据拟合的R^2值选择最佳的3条裂隙"""
        # 筛选出有有效拟合结果的裂隙
        valid_cracks = [c for c in all_cracks if c.get('sinusoidal_analysis') and c['sinusoidal_analysis'].get('r_squared', 0) > 0.3]
        
        if not valid_cracks:
            # 如果没有R²>0.3的裂隙，则按面积排序
            all_cracks.sort(key=lambda x: x.get('area', 0), reverse=True)
            return all_cracks[:3]
        
        # 按R²降序排序
        valid_cracks.sort(key=lambda x: x['sinusoidal_analysis'].get('r_squared', 0), reverse=True)
        return valid_cracks[:3]
    
    def analyze_image(self, image_path, image_name):
        """分析单张图像"""
        
        print(f"分析图像: {image_name}")
        
        # 加载图像
        image_rgb, gray_image = self.load_image(image_path)
        h, w = gray_image.shape
        
        # 1. 多方法裂隙检测
        math_result = self.mathematical_crack_detection(gray_image)
        stat_result = self.statistical_crack_detection(gray_image)
        ml_result = self.machine_learning_crack_detection(gray_image)
        dl_result = self.deep_learning_crack_detection(gray_image)
        
        # 2. 集成结果
        vote_count = math_result.astype(int) + stat_result.astype(int) + ml_result.astype(int) + dl_result.astype(int)
        final_result = vote_count >= 2  # 至少两种方法认为是裂隙
        
        # 3. 提取裂隙轮廓
        contours = self.extract_crack_contours(final_result)
        
        print(f"  检测到 {len(contours)} 条候选裂隙轮廓")
        
        if len(contours) == 0:
            print("  未检测到有效裂隙")
            return None
        
        # 4. 分析所有候选裂隙
        all_crack_results = []
        for i, contour in enumerate(contours):
            sin_analysis = self.fit_sinusoidal_parameters(contour)
            area = self.calculate_crack_area(contour)
            x_coords, y_coords = self.extract_contour_coordinates(contour)
            
            Z2 = self.calculate_Z2(x_coords, y_coords, (h, w))
            JRC = self.calculate_JRC(Z2)

            # 修正: 调用并存储采样方法分析的结果
            sampling_analysis = self.analyze_sampling_methods(contour, (h, w))

            popt = sin_analysis['popt'] if sin_analysis else None

            all_crack_results.append({
                'crack_id': i + 1, 'contour': contour, 
                'sinusoidal_params': popt,
                'sinusoidal_analysis': sin_analysis,
                'sampling_analysis': sampling_analysis, # 新增此键
                'area': area, 'Z2': Z2, 'JRC': JRC, 
                'default_coordinates': (x_coords, y_coords)
            })

        # 5. 从所有裂隙中筛选出最重要的三条
        crack_results = self._select_best_cracks(all_crack_results)
        print(f"  筛选出 {len(crack_results)} 条最重要裂隙进行分析")

        # 打印最终选出的裂隙信息
        for crack_result in crack_results:
            print(f"  分析裂隙 {crack_result['crack_id']}")
            if crack_result['sinusoidal_params'] is not None:
                R, P, beta, C = crack_result['sinusoidal_params']
                r_squared = crack_result['sinusoidal_analysis']['r_squared']
                print(f"    正弦参数: R={R:.2f}, P={P:.2f}, β={beta:.3f}, C={C:.2f}, R²={r_squared:.3f}")
            
            print(f"    面积: {crack_result['area']:.1f} 像素²")
            print(f"    Z2: {crack_result['Z2']:.4f}")
            print(f"    JRC: {crack_result['JRC']:.2f}")

        result = {
            'image_name': image_name,
            'image_shape': (h, w),
            'crack_results': crack_results,
            'original_image': image_rgb,
            'detection_results': {
                'mathematical': math_result,
                'statistical': stat_result,
                'machine_learning': ml_result,
                'deep_learning': dl_result,
                'final': final_result
            }
        }
        
        return result
    
    def create_visualization(self, result):
        """创建可视化图表"""
        
        image_name = result['image_name']
        crack_results = result['crack_results']
        original_image = result['original_image']
        detection_results = result['detection_results']
        
        fig, axes = plt.subplots(3, 3, figsize=(18, 16))
        fig.suptitle(f'{image_name} 复杂裂隙分析结果', fontsize=16, fontweight='bold')
        
        # 原始图像
        axes[0, 0].imshow(original_image)
        axes[0, 0].set_title('原始图像', fontsize=14)
        axes[0, 0].axis('off')
        
        # 各种检测方法的结果
        axes[0, 1].imshow(detection_results['mathematical'], cmap='gray')
        axes[0, 1].set_title('数学建模检测', fontsize=14)
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(detection_results['statistical'], cmap='gray')
        axes[0, 2].set_title('统计建模检测', fontsize=14)
        axes[0, 2].axis('off')
        
        axes[1, 0].imshow(detection_results['machine_learning'], cmap='gray')
        axes[1, 0].set_title('机器学习检测', fontsize=14)
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(detection_results['deep_learning'], cmap='gray')
        axes[1, 1].set_title('深度学习检测', fontsize=14)
        axes[1, 1].axis('off')
        
        axes[1, 2].imshow(detection_results['final'], cmap='gray')
        axes[1, 2].set_title('最终集成结果', fontsize=14)
        axes[1, 2].axis('off')
        
        # 裂隙轮廓和拟合结果
        axes[2, 0].imshow(original_image)
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        
        for i, crack_result in enumerate(crack_results):
            contour = crack_result['contour']
            color = colors[i % len(colors)]
            
            # 绘制轮廓
            axes[2, 0].plot(contour[:, 1], contour[:, 0], color=color, linewidth=2, 
                           label=f'裂隙{crack_result["crack_id"]} (JRC={crack_result["JRC"]:.1f})')
            
            # 绘制拟合曲线
            if crack_result['sinusoidal_params'] is not None:
                x_coords, y_coords = crack_result['default_coordinates']
                sin_params = crack_result['sinusoidal_params']
                
                x_fit = np.linspace(np.min(x_coords), np.max(x_coords), 100)
                y_fit = sin_params[0] * np.sin(2 * np.pi * x_fit / sin_params[1] + sin_params[2]) + sin_params[3]
                
                axes[2, 0].plot(x_fit, y_fit, '--', color=color, linewidth=2, alpha=0.7)
        
        axes[2, 0].set_title('裂隙轮廓与拟合', fontsize=14)
        axes[2, 0].legend(fontsize=10)
        axes[2, 0].axis('off')
        
        # JRC值分布
        if len(crack_results) > 0:
            jrc_values = [cr['JRC'] for cr in crack_results]
            crack_ids = [cr['crack_id'] for cr in crack_results]
            
            bars = axes[2, 1].bar(crack_ids, jrc_values, alpha=0.7, color='skyblue', edgecolor='navy')
            axes[2, 1].set_title('JRC粗糙度分布', fontsize=14)
            axes[2, 1].set_xlabel('裂隙编号')
            axes[2, 1].set_ylabel('JRC值')
            axes[2, 1].set_ylim(0, 20)
            axes[2, 1].grid(True, alpha=0.3)
            
            # 添加数值标签
            for bar, jrc in zip(bars, jrc_values):
                height = bar.get_height()
                axes[2, 1].text(bar.get_x() + bar.get_width()/2., height,
                               f'{jrc:.1f}', ha='center', va='bottom', fontsize=10)
        
        # 采样方法比较
        if len(crack_results) > 0:
            # 选择第一条裂隙进行采样分析展示
            first_crack = crack_results[0]
            sampling_analysis = first_crack['sampling_analysis']
            
            methods = list(sampling_analysis.keys())
            N_values = sorted(list(sampling_analysis[methods[0]].keys()))
            
            for method in methods:
                jrc_values = [sampling_analysis[method][N]['JRC'] for N in N_values]
                axes[2, 2].plot(N_values, jrc_values, marker='o', label=f'{method}', linewidth=2)
            
            axes[2, 2].set_title('采样方法对JRC的影响', fontsize=14)
            axes[2, 2].set_xlabel('采样点数')
            axes[2, 2].set_ylabel('JRC值')
            axes[2, 2].legend()
            axes[2, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def save_results(self, result, create_detailed_viz=True):
        """保存结果"""
        
        image_name = result['image_name']
        
        if create_detailed_viz:
            # 创建详细可视化
            fig = self.create_visualization(result)
            
            # 保存图表
            chart_png = os.path.join(self.output_dir, f"problem3_analysis_{image_name.replace('.jpg', '.png')}")
            chart_pdf = os.path.join(self.output_dir, f"problem3_analysis_{image_name.replace('.jpg', '.pdf')}")
            
            fig.savefig(chart_png, dpi=300, bbox_inches='tight', 
                       facecolor='white', edgecolor='none')
            fig.savefig(chart_pdf, dpi=300, bbox_inches='tight', 
                       facecolor='white', edgecolor='none')
            
            plt.close(fig)
            
            print(f"分析图表已保存: {chart_png}, {chart_pdf}")
    
    def run_analysis(self):
        """运行完整分析"""
        
        print("=== 开始复杂裂隙定量分析 ===")
        print(f"输入目录: {self.input_dir}")
        print(f"目录是否存在: {os.path.exists(self.input_dir)}")
        
        if not os.path.exists(self.input_dir):
            print(f"错误：输入目录不存在: {self.input_dir}")
            return []
        
        # 获取所有图像文件
        image_files = [f for f in os.listdir(self.input_dir) if f.endswith('.jpg')]
        image_files.sort()
        print(f"找到 {len(image_files)} 个图像文件")
        
        all_results = []
        focus_images = ['图3-1.jpg', '图3-2.jpg', '图3-3.jpg']
        
        for image_file in image_files:
            image_path = os.path.join(self.input_dir, image_file)
            
            try:
                result = self.analyze_image(image_path, image_file)
                
                if result is not None:
                    all_results.append(result)
                    
                    # 为重点图像创建详细可视化
                    create_detailed = image_file in focus_images
                    self.save_results(result, create_detailed)
                
            except Exception as e:
                print(f"处理图像 {image_file} 时出错: {str(e)}")
                continue
        
        # 保存汇总结果
        self.save_summary_results(all_results)
        
        print("=== 分析完成 ===")
        return all_results

    def save_summary_results(self, all_results):
        """保存汇总结果，并额外生成无JRC上限的对照表"""
        
        summary_data_clipped = []
        summary_data_unclipped = []

        for result in all_results:
            image_name = result['image_name']
            h, w = result['image_shape']
            px_to_mm_x = self.bore_circumference / w
            px_to_mm_y = self.depth_per_image / h
            crack_results = result['crack_results']
            
            for crack_result in crack_results:
                sin_params_px = crack_result['sinusoidal_params']
                
                if sin_params_px is not None:
                    R_px, P_px, beta, C_px = sin_params_px
                    R_mm = R_px * px_to_mm_y
                    P_mm = P_px * px_to_mm_x
                    C_mm = C_px * px_to_mm_y
                else:
                    R_mm, P_mm, beta, C_mm = 0, 0, 0, 0
                
                area_px = crack_result["area"]
                area_mm2 = area_px * px_to_mm_x * px_to_mm_y

                # 添加到标准表
                summary_data_clipped.append({
                    '图像编号': image_name.replace('.jpg', ''),
                    '裂隙编号': crack_result['crack_id'],
                    '振幅R(mm)': f'{R_mm:.2f}',
                    '周期P(mm)': f'{P_mm:.2f}',
                    '相位β(rad)': f'{beta:.3f}',
                    '中心线位置C(mm)': f'{C_mm:.2f}',
                    'JRC值': f'{crack_result["JRC"]:.2f}',
                    'Z2参数': f'{crack_result["Z2"]:.4f}',
                    '裂隙面积(mm²)': f'{area_mm2:.1f}'
                })

                # 计算不封顶的JRC值，并添加到对照表
                z2_val = crack_result.get('Z2', 0)
                if z2_val > 0:
                    jrc_unclipped = 51.85 * (z2_val ** 0.6) - 10.37
                else:
                    jrc_unclipped = 0

                summary_data_unclipped.append({
                    '图像编号': image_name.replace('.jpg', ''),
                    '裂隙编号': crack_result['crack_id'],
                    '振幅R(mm)': f'{R_mm:.2f}',
                    '周期P(mm)': f'{P_mm:.2f}',
                    '相位β(rad)': f'{beta:.3f}',
                    '中心线位置C(mm)': f'{C_mm:.2f}',
                    'JRC值(无上限)': f'{jrc_unclipped:.2f}',
                    'Z2参数': f'{crack_result["Z2"]:.4f}',
                    '裂隙面积(mm²)': f'{area_mm2:.1f}'
                })

        # 保存标准CSV
        df_clipped = pd.DataFrame(summary_data_clipped)
        csv_path_clipped = os.path.join(self.output_dir, "problem3_complex_crack_analysis_results.csv")
        df_clipped.to_csv(csv_path_clipped, index=False, encoding='utf-8-sig')
        print(f"标准汇总结果已保存: {csv_path_clipped}")

        # 保存无上限JRC对照表CSV
        df_unclipped = pd.DataFrame(summary_data_unclipped)
        csv_path_unclipped = os.path.join(self.output_dir, "problem3_complex_crack_analysis_results_unclipped.csv")
        df_unclipped.to_csv(csv_path_unclipped, index=False, encoding='utf-8-sig')
        print(f"无上限JRC对照表已保存: {csv_path_unclipped}")
        
        # 创建汇总可视化 (此图仍基于标准的、0-20范围内的JRC值)
        self.create_summary_visualization(all_results)

    def create_summary_visualization(self, all_results):
        """创建汇总可视化"""
        
        if not all_results:
            print("无有效数据用于汇总可视化")
            return

        # 收集所有数据
        all_jrc_clipped = []
        all_jrc_unclipped = []
        all_z2 = []
        all_areas_mm2 = []

        # 从第一个结果中获取图像尺寸和缩放比例 (假设所有图像尺寸相同)
        h, w = all_results[0]['image_shape']
        px_to_mm_x = self.bore_circumference / w
        px_to_mm_y = self.depth_per_image / h
        
        for result in all_results:
            for crack_result in result['crack_results']:
                # 1. 添加标准的、0-20范围内的JRC
                all_jrc_clipped.append(crack_result['JRC'])
                
                # 2. 计算并添加无上限的JRC
                z2_val = crack_result.get('Z2', 0)
                if z2_val > 0:
                    jrc_unclipped = 51.85 * (z2_val ** 0.6) - 10.37
                else:
                    jrc_unclipped = 0
                all_jrc_unclipped.append(jrc_unclipped)

                # 3. 添加其他参数
                all_z2.append(crack_result['Z2'])
                area_px = crack_result["area"]
                all_areas_mm2.append(area_px * px_to_mm_x * px_to_mm_y)
        
        if len(all_jrc_clipped) == 0:
            print("无有效数据用于汇总可视化")
            return
        
        # 创建图表
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('复杂裂隙JRC粗糙度分析汇总', fontsize=16, fontweight='bold')
        
        # JRC分布直方图 (使用无上限值)
        axes[0, 0].hist(all_jrc_unclipped, bins=15, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 0].set_title(f'JRC值分布 (无上限, 平均值: {np.mean(all_jrc_unclipped):.2f})', fontsize=14)
        axes[0, 0].set_xlabel('JRC值 (无上限)')
        axes[0, 0].set_ylabel('频数')
        axes[0, 0].axvline(x=np.mean(all_jrc_unclipped), color='red', linestyle='--', label='平均值')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Z2参数分布
        axes[0, 1].hist(all_z2, bins=15, alpha=0.7, color='lightcoral', edgecolor='black')
        axes[0, 1].set_title(f'Z2参数分布 (平均值: {np.mean(all_z2):.4f})', fontsize=14)
        axes[0, 1].set_xlabel('Z2值')
        axes[0, 1].set_ylabel('频数')
        axes[0, 1].grid(True, alpha=0.3)
        
        # JRC与面积的关系 (使用无上限JRC 和 mm²面积)
        axes[1, 0].scatter(all_areas_mm2, all_jrc_unclipped, alpha=0.6, s=50, color='green')
        axes[1, 0].set_title('JRC值(无上限)与裂隙面积的关系', fontsize=14)
        axes[1, 0].set_xlabel('裂隙面积 (mm²)')
        axes[1, 0].set_ylabel('JRC值 (无上限)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 计算相关性
        if len(all_areas_mm2) > 1 and np.std(all_areas_mm2) > 0:
            correlation = np.corrcoef(all_areas_mm2, all_jrc_unclipped)[0, 1]
            axes[1, 0].text(0.05, 0.95, f'相关系数: {correlation:.3f}', 
                           transform=axes[1, 0].transAxes, fontsize=12,
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.5))
        
        # JRC标准分类对比 (使用0-20范围内的标准值)
        jrc_ranges = ['0-2', '2-4', '4-6', '6-8', '8-10', '10-12', '12-14', '14-16', '16-18', '18-20']
        jrc_counts = []
        
        for i in range(10):
            lower = i * 2
            upper = (i + 1) * 2
            count = np.sum((np.array(all_jrc_clipped) >= lower) & (np.array(all_jrc_clipped) < upper))
            jrc_counts.append(count)
        
        bars = axes[1, 1].bar(range(len(jrc_ranges)), jrc_counts, alpha=0.7, color='gold', edgecolor='black')
        axes[1, 1].set_title('JRC标准分类统计 (0-20范围)', fontsize=14)
        axes[1, 1].set_xlabel('JRC范围')
        axes[1, 1].set_ylabel('裂隙数量')
        axes[1, 1].set_xticks(range(len(jrc_ranges)))
        axes[1, 1].set_xticklabels(jrc_ranges, rotation=45)
        axes[1, 1].grid(True, alpha=0.3)
        
        # 添加数值标签
        for bar, count in zip(bars, jrc_counts):
            if count > 0:
                height = bar.get_height()
                axes[1, 1].text(bar.get_x() + bar.get_width()/2., height,
                               f'{count}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        
        # 保存图表
        png_path = os.path.join(self.output_dir, "problem3_summary_jrc_analysis.png")
        pdf_path = os.path.join(self.output_dir, "problem3_summary_jrc_analysis.pdf")
        
        fig.savefig(png_path, dpi=300, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        fig.savefig(pdf_path, dpi=300, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        
        plt.close(fig)
        
        print(f"汇总JRC分析图已保存: {png_path}, {pdf_path}")

def main():
    """主函数"""
    
    # 创建分析系统
    analyzer = ComplexCrackAnalyzer(
        input_dir="附件3",
        output_dir="./"
    )
    
    # 运行分析
    results = analyzer.run_analysis()
    
    print(f"共分析 {len(results)} 张图像")
    print("所有结果已保存到当前目录")

if __name__ == "__main__":
    main()


