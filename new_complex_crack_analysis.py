
'''
新版复杂裂隙分析脚本 (带可视化)

直接从预处理好的黑白裂隙蒙版图像进行分析，并生成图表。
'''

import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
import matplotlib
from scipy import optimize, interpolate
import pandas as pd
import warnings
from skimage import measure
import glob

warnings.filterwarnings('ignore')

# 设置中文字体
matplotlib.rcParams['font.sans-serif'] = ['DengXian', 'Source Han Sans CN', 'Source Han Sans SC', 'Microsoft YaHei UI', 'SimHei', 'Microsoft YaHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

class NewComplexCrackAnalyzer:
    """新版复杂裂隙分析系统 (从蒙版)"""
    
    def __init__(self, input_dir, output_dir):
        self.input_dir = os.path.abspath(input_dir)
        self.output_dir = output_dir
        self.bore_diameter = 30
        self.bore_circumference = np.pi * self.bore_diameter
        self.results = []

    def load_mask(self, image_path):
        """加载黑白裂隙蒙版图像"""
        with open(image_path, "rb") as stream:
            bytes_data = bytearray(stream.read())
            numpy_array = np.asarray(bytes_data, dtype=np.uint8)
        
        mask = cv2.imdecode(numpy_array, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"无法加载蒙版图像: {image_path}")
        
        # 原始图像用于背景显示
        original_for_display = cv2.imdecode(numpy_array, cv2.IMREAD_COLOR)

        return original_for_display, mask

    def extract_contours_from_mask(self, mask):
        """从蒙版提取裂隙轮廓"""
        # 反色：黑色(0)是裂隙，白色(255)是背景。算法需要白色目标。
        inverted_mask = cv2.bitwise_not(mask)
        
        labeled = measure.label(inverted_mask)
        regions = measure.regionprops(labeled)
        
        contours = []
        for region in regions:
            if region.area >= 50:
                contour_coords = measure.find_contours(region.image, 0.5)
                if contour_coords:
                    longest_contour = max(contour_coords, key=len)
                    if len(longest_contour) >= 20:
                        # 转换回全局坐标
                        min_row, min_col, _, _ = region.bbox
                        global_contour = longest_contour + [min_row, min_col]
                        contours.append(global_contour)
        return contours


    def fit_sinusoidal_parameters(self, contour):
        """(此函数已升级，会计算并返回R^2值)"""
        try:
            y_coords, x_coords = contour[:, 0], contour[:, 1]
            sorted_idx = np.argsort(x_coords)
            x_data, y_data = x_coords[sorted_idx], y_coords[sorted_idx]
            
            unique_x, unique_idx = np.unique(x_data, return_index=True)
            unique_y = y_data[unique_idx]

            if len(unique_x) < 10: return None
            
            y_mean, y_range = np.mean(unique_y), np.max(unique_y) - np.min(unique_y)
            if y_range < 1.0: return None

            try:
                y_detrend = unique_y - y_mean
                fft_result = np.fft.fft(y_detrend)
                freqs = np.fft.fftfreq(len(y_detrend), d=(unique_x[1] - unique_x[0]) if len(unique_x) > 1 else 1.0)
                positive_freqs = freqs[1:len(freqs)//2]
                positive_fft = np.abs(fft_result[1:len(fft_result)//2])
                if len(positive_fft) > 0:
                    max_freq_idx = np.argmax(positive_fft)
                    dominant_freq = positive_freqs[max_freq_idx]
                    estimated_period = 1.0 / dominant_freq if dominant_freq > 1e-6 else self.bore_circumference
                else: estimated_period = self.bore_circumference
            except: estimated_period = self.bore_circumference

            def sinusoidal_func(x, R, P, beta, C): return R * np.sin(2 * np.pi * x / P + beta) + C

            best_result, best_r_squared = None, -1
            for amp_factor in [0.5, 1.0]:
                for period_factor in [0.8, 1.0, 1.2]:
                    try:
                        initial_guess = [y_range * amp_factor, estimated_period * period_factor, 0.0, y_mean]
                        bounds = ([0.1, 20.0, -2*np.pi, y_mean-y_range*2], [y_range*2, 300.0, 2*np.pi, y_mean+y_range*2])
                        popt, _ = optimize.curve_fit(sinusoidal_func, unique_x, unique_y, p0=initial_guess, bounds=bounds, maxfev=2000)
                        
                        y_fitted = sinusoidal_func(unique_x, *popt)
                        ss_res = np.sum((unique_y - y_fitted) ** 2)
                        ss_tot = np.sum((unique_y - np.mean(unique_y)) ** 2)
                        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

                        if r_squared > best_r_squared:
                            best_r_squared = r_squared
                            best_result = {'popt': popt, 'r_squared': r_squared}
                    except: continue
            return best_result
        except: return None

    def _select_best_cracks(self, all_cracks):
        """根据拟合的R^2值选择最佳的3条裂隙"""
        valid_cracks = [c for c in all_cracks if c.get('sinusoidal_analysis') and c['sinusoidal_analysis'].get('r_squared', 0) > 0.3]
        if not valid_cracks:
            all_cracks.sort(key=lambda x: x.get('area', 0), reverse=True)
            return all_cracks[:3]
        
        valid_cracks.sort(key=lambda x: x['sinusoidal_analysis'].get('r_squared', 0), reverse=True)
        return valid_cracks[:3]

    def extract_contour_coordinates(self, contour, method='uniform', N=100):
        """(此函数与原脚本保持一致)"""
        y_coords, x_coords = contour[:, 0], contour[:, 1]
        sorted_idx = np.argsort(x_coords)
        x_sorted, y_sorted = x_coords[sorted_idx], y_coords[sorted_idx]
        unique_x, unique_idx = np.unique(x_sorted, return_index=True)
        unique_y = y_sorted[unique_idx]
        if len(unique_x) < 2: return unique_x, unique_y
        x_sorted, y_sorted = unique_x, unique_y
        if method == 'uniform':
            x_min, x_max = np.min(x_sorted), np.max(x_sorted)
            x_uniform = np.linspace(x_min, x_max, N)
            f = interpolate.interp1d(x_sorted, y_sorted, kind='linear', bounds_error=False, fill_value='extrapolate')
            return x_uniform, f(x_uniform)
        # 其他方法为简化省略，可从原脚本复制
        return x_sorted, y_sorted

    def calculate_Z2(self, x_coords, y_coords):
        """(此函数与原脚本保持一致)"""
        if len(x_coords) < 2: return 0
        slopes_squared = []
        for i in range(len(x_coords) - 1):
            dx = x_coords[i+1] - x_coords[i]
            dy = y_coords[i+1] - y_coords[i]
            if dx != 0: slopes_squared.append((dy / dx)**2)
        if not slopes_squared: return 0
        L = np.max(x_coords) - np.min(x_coords)
        if L == 0: return 0
        return np.sqrt(np.mean(slopes_squared))

    def calculate_JRC(self, Z2):
        """(此函数与原脚本保持一致)"""
        if Z2 <= 0: return 0
        JRC = 51.85 * (Z2 ** 0.6) - 10.37
        return np.clip(JRC, 0, 20)

    def calculate_crack_area(self, contour):
        """(此函数与原脚本保持一致)"""
        try:
            x, y = contour[:, 1], contour[:, 0]
            return 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        except: return 0

    def analyze_mask(self, image_path, image_name):
        """分析单张蒙版图像 (已更新为先计算后排序)"""
        print(f"分析蒙版: {image_name}")
        original_for_display, mask = self.load_mask(image_path)
        h, w = mask.shape
        
        contours = self.extract_contours_from_mask(mask)
        print(f"  检测到 {len(contours)} 条候选轮廓")
        if not contours: return None

        all_crack_results = []
        for i, contour in enumerate(contours):
            sin_analysis = self.fit_sinusoidal_parameters(contour)
            area = self.calculate_crack_area(contour)
            x_coords, y_coords = self.extract_contour_coordinates(contour)
            Z2 = self.calculate_Z2(x_coords, y_coords)
            JRC = self.calculate_JRC(Z2)
            
            popt = sin_analysis['popt'] if sin_analysis else None

            all_crack_results.append({
                'crack_id': i + 1, 'contour': contour, 
                'sinusoidal_params': popt,
                'sinusoidal_analysis': sin_analysis, # Store the whole dict for sorting
                'area': area, 'Z2': Z2, 'JRC': JRC, 
                'default_coordinates': (x_coords, y_coords)
            })

        # Select the best 3 cracks after analyzing all of them
        best_crack_results = self._select_best_cracks(all_crack_results)
        print(f"  筛选出 {len(best_crack_results)} 条最重要裂隙进行分析")

        return {
            'image_name': image_name, 'image_shape': (h, w), 'crack_results': best_crack_results,
            'original_image': original_for_display, 'final_mask': cv2.bitwise_not(mask)
        }

    def create_visualization(self, result):
        """创建可视化图表"""
        image_name, crack_results = result['image_name'], result['crack_results']
        original_image, final_mask = result['original_image'], result['final_mask']
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'{image_name} - 裂隙量化分析 (从蒙版)', fontsize=16, fontweight='bold')

        axes[0, 0].imshow(original_image)
        axes[0, 0].set_title('原始图像', fontsize=14)
        axes[0, 0].axis('off')

        axes[0, 1].imshow(final_mask, cmap='gray')
        axes[0, 1].set_title('提取的裂隙', fontsize=14)
        axes[0, 1].axis('off')

        axes[1, 0].imshow(original_image)
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        for i, cr in enumerate(crack_results[:3]):
            axes[1, 0].plot(cr['contour'][:, 1], cr['contour'][:, 0], color=colors[i % len(colors)], linewidth=2, label=f"裂隙{cr['crack_id']} (JRC={cr['JRC']:.1f})")
            if cr['sinusoidal_params'] is not None:
                x_fit = np.linspace(np.min(cr['default_coordinates'][0]), np.max(cr['default_coordinates'][0]), 100)
                y_fit = cr['sinusoidal_params'][0] * np.sin(2 * np.pi * x_fit / cr['sinusoidal_params'][1] + cr['sinusoidal_params'][2]) + cr['sinusoidal_params'][3]
                axes[1, 0].plot(x_fit, y_fit, '--', color=colors[i % len(colors)], linewidth=2, alpha=0.7)
        axes[1, 0].set_title('裂隙轮廓与拟合', fontsize=14)
        axes[1, 0].legend(fontsize=10)
        axes[1, 0].axis('off')

        if crack_results:
            jrc_values = [cr['JRC'] for cr in crack_results]
            crack_ids = [cr['crack_id'] for cr in crack_results]
            bars = axes[1, 1].bar(crack_ids, jrc_values, color='skyblue', edgecolor='navy')
            axes[1, 1].set_title('JRC粗糙度分布', fontsize=14)
            axes[1, 1].set_xlabel('裂隙编号')
            axes[1, 1].set_ylabel('JRC值')
            axes[1, 1].set_ylim(0, 20)
            for bar, jrc in zip(bars, jrc_values):
                axes[1, 1].text(bar.get_x() + bar.get_width()/2., bar.get_height(), f'{jrc:.1f}', ha='center', va='bottom')

        plt.tight_layout()
        return fig

    def run_analysis(self):
        """运行完整分析"""
        print("=== 新版复杂裂隙分析 (从蒙版) ===")
        os.makedirs(self.output_dir, exist_ok=True)
        print(f"输入目录: {self.input_dir}\n输出目录: {self.output_dir}")

        image_files = [f for f in glob.glob(os.path.join(self.input_dir, 'result_图*.png'))]
        print(f"找到 {len(image_files)} 个蒙版图像文件")

        for image_file in sorted(image_files):
            image_name = os.path.basename(image_file)
            try:
                result = self.analyze_mask(image_file, image_name)
                if result:
                    fig = self.create_visualization(result)
                    chart_path = os.path.join(self.output_dir, f"analysis_{image_name}")
                    fig.savefig(chart_path, dpi=300, bbox_inches='tight')
                    plt.close(fig)
                    print(f"  分析图表已保存: {chart_path}")
            except Exception as e:
                print(f"处理图像 {image_name} 时出错: {e}")

def main():
    """主函数"""
    analyzer = NewComplexCrackAnalyzer(input_dir="results_3", output_dir="final_result_3/results/")
    analyzer.run_analysis()

if __name__ == "__main__":
    main()
