
'''
新的简化版裂隙分析脚本

直接从预处理好的黑白裂隙蒙版图像进行分析。
工作流程：读取蒙版 -> 提取轮廓 -> 计算JRC和正弦参数
'''

import numpy as np
import cv2
import os
import pandas as pd
from scipy import optimize, interpolate
from skimage import measure
import glob
import warnings
import pickle

warnings.filterwarnings('ignore')

class NewSimplifiedComplexCrackAnalyzer:
    """新的简化版裂隙分析器 (从蒙版计算)"""
    
    def __init__(self):
        """初始化系统"""
        self.bore_diameter = 30
        self.bore_circumference = np.pi * self.bore_diameter
        print("--- 新版计算核心初始化 (从蒙版) ---")

    def _extract_crack_contour(self, coords, image_shape, method_name):
        try:
            coords = coords[coords[:, 1].argsort()]
            x_data, y_data = coords[:, 1].astype(float), coords[:, 0].astype(float)
            if len(x_data) < 10: return None
            
            sinusoidal_params = self._fit_sinusoidal(x_data, y_data)
            jrc_results = self._calculate_jrc_multiple_methods(x_data, y_data)
            
            if sinusoidal_params and jrc_results:
                result = sinusoidal_params.copy()
                result.update(jrc_results)
                result['method'] = method_name
                result['coords'] = (x_data, y_data)
                result['image_shape'] = image_shape
                return result
        except Exception as e:
            print(f"提取轮廓失败 ({method_name}): {e}")
        return None

    def _fit_sinusoidal(self, x_data, y_data):
        if len(x_data) < 10: return None
        try:
            y_mean, y_range = np.mean(y_data), np.max(y_data) - np.min(y_data)
            if y_range < 1.0: return None
            try:
                y_detrend = y_data - y_mean
                fft_result = np.fft.fft(y_detrend)
                freqs = np.fft.fftfreq(len(y_detrend), d=1.0)
                positive_freqs = freqs[1:len(freqs)//2]
                positive_fft = np.abs(fft_result[1:len(fft_result)//2])
                if len(positive_fft) > 0:
                    max_freq_idx = np.argmax(positive_fft)
                    dominant_freq = positive_freqs[max_freq_idx]
                    estimated_period = min(1.0 / dominant_freq, 200.0) if dominant_freq > 0 else self.bore_circumference
                else: estimated_period = self.bore_circumference
            except: estimated_period = self.bore_circumference
            def sinusoidal_func(x, R, P, beta, C): return R * np.sin(2 * np.pi * x / P + beta) + C
            best_result, best_r_squared = None, -1
            for amp_factor in [0.3, 0.5, 0.8]:
                for period_factor in [0.8, 1.0, 1.2]:
                    try:
                        initial_guess = [y_range * amp_factor, estimated_period * period_factor, 0.0, y_mean]
                        bounds = ([0.1, 20.0, -2*np.pi, y_mean-y_range], [y_range*2, 300.0, 2*np.pi, y_mean+y_range])
                        popt, _ = optimize.curve_fit(sinusoidal_func, x_data, y_data, p0=initial_guess, bounds=bounds, maxfev=1000)
                        R, P, beta, C = popt
                        y_fitted = sinusoidal_func(x_data, *popt)
                        correlation = np.corrcoef(y_data, y_fitted)[0, 1]
                        r_squared = correlation ** 2
                        mse = np.mean((y_data - y_fitted) ** 2)
                        if r_squared > best_r_squared and r_squared > 0.2 and mse < 10000:
                            best_r_squared = r_squared
                            best_result = {'R': abs(R), 'P': abs(P), 'beta': beta, 'C': C, 'mse': mse, 'r_squared': r_squared}
                    except: continue
            return best_result
        except Exception as e:
            print(f"拟合失败: {e}")
            return None

    def _calculate_jrc_multiple_methods(self, x_data, y_data):
        results = {}
        try:
            jrc_uniform = self._calculate_jrc_uniform_sampling(x_data, y_data, 100)
            results['jrc_uniform_100'] = jrc_uniform
            results['jrc_uniform_200'] = self._calculate_jrc_uniform_sampling(x_data, y_data, 200)
            results['jrc_uniform_50'] = self._calculate_jrc_uniform_sampling(x_data, y_data, 50)
            results['jrc_adaptive'] = self._calculate_jrc_adaptive_sampling(x_data, y_data)
            results['jrc_original'] = self._calculate_jrc_original_points(x_data, y_data)
            results['jrc_best'] = jrc_uniform if jrc_uniform is not None else 0.0
        except Exception as e:
            print(f"JRC计算失败: {e}")
            results['jrc_best'] = 0.0
        return results

    def _calculate_jrc_uniform_sampling(self, x_data, y_data, n_points):
        try:
            if len(x_data) < 5: return None
            unique_indices = np.unique(x_data, return_index=True)[1]
            x_unique, y_unique = x_data[unique_indices], y_data[unique_indices]
            if len(x_unique) < 5: return None
            sort_indices = np.argsort(x_unique)
            x_sorted, y_sorted = x_unique[sort_indices], y_unique[sort_indices]
            x_uniform = np.linspace(x_sorted.min(), x_sorted.max(), n_points)
            f = interpolate.interp1d(x_sorted, y_sorted, kind='linear', fill_value='extrapolate')
            y_uniform = f(x_uniform)
            z2 = self._calculate_z2_parameter(x_uniform, y_uniform)
            if z2 > 0: return max(0, 51.85 * (z2 ** 0.6) - 10.37)
        except Exception as e:
            print(f"等间距采样JRC计算失败: {e}")
        return None

    def _calculate_jrc_adaptive_sampling(self, x_data, y_data):
        try:
            if len(x_data) < 5: return None
            unique_indices = np.unique(x_data, return_index=True)[1]
            x_unique, y_unique = x_data[unique_indices], y_data[unique_indices]
            if len(x_unique) < 5: return None
            sort_indices = np.argsort(x_unique)
            x_sorted, y_sorted = x_unique[sort_indices], y_unique[sort_indices]
            f = interpolate.interp1d(x_sorted, y_sorted, kind='linear')
            x_fine = np.linspace(x_sorted.min(), x_sorted.max(), len(x_sorted) * 2)
            y_fine = f(x_fine)
            dy_dx = np.gradient(y_fine, x_fine)
            curvature = np.abs(np.gradient(dy_dx, x_fine))
            if len(curvature) > 10:
                curvature_threshold = np.percentile(curvature, 60)
                high_curvature_indices = np.where(curvature >= curvature_threshold)[0]
                if len(high_curvature_indices) >= 10:
                    selected_x, selected_y = x_fine[high_curvature_indices], y_fine[high_curvature_indices]
                    z2 = self._calculate_z2_parameter(selected_x, selected_y)
                    if z2 > 0: return max(0, 51.85 * (z2 ** 0.6) - 10.37)
            return self._calculate_jrc_uniform_sampling(x_data, y_data, 100)
        except Exception as e:
            print(f"自适应采样JRC计算失败: {e}")
            return self._calculate_jrc_uniform_sampling(x_data, y_data, 100)

    def _calculate_jrc_original_points(self, x_data, y_data):
        try:
            if len(x_data) < 5: return None
            z2 = self._calculate_z2_parameter(x_data, y_data)
            if z2 > 0: return max(0, 51.85 * (z2 ** 0.6) - 10.37)
        except Exception as e:
            print(f"原始点JRC计算失败: {e}")
        return None

    def _calculate_z2_parameter(self, x_data, y_data):
        try:
            if len(x_data) < 2: return 0
            slopes = []
            for i in range(len(x_data) - 1):
                dx, dy = x_data[i+1] - x_data[i], y_data[i+1] - y_data[i]
                if abs(dx) > 1e-10: slopes.append((dy / dx) ** 2)
            return np.sqrt(np.mean(slopes)) if slopes else 0
        except Exception as e:
            print(f"Z2参数计算失败: {e}")
            return 0

    def _select_best_cracks(self, all_cracks):
        valid_cracks = [c for c in all_cracks if c is not None and c.get('r_squared', 0) > 0.3]
        if not valid_cracks: return []
        valid_cracks.sort(key=lambda x: x.get('r_squared', 0), reverse=True)
        return valid_cracks[:3]

    def process_single_image_from_mask(self, image_path):
        print(f"\n🔍 开始分析蒙版: {os.path.basename(image_path)}")
        image_name = os.path.splitext(os.path.basename(image_path))[0]
        try:
            image_data = np.fromfile(image_path, dtype=np.uint8)
            mask = cv2.imdecode(image_data, cv2.IMREAD_GRAYSCALE)
            if mask is None: raise ValueError("蒙版图像解码失败")

            # 反色：黑色(0)是裂隙，白色(255)是背景。算法需要白色目标。
            inverted_mask = cv2.bitwise_not(mask)

            labeled = measure.label(inverted_mask)
            regions = measure.regionprops(labeled)
            
            crack_results = []
            for region in regions:
                if region.area > 50 and len(region.coords) > 20:
                    crack_data = self._extract_crack_contour(region.coords, mask.shape, 'from_mask')
                    if crack_data:
                        crack_results.append(crack_data)
            
            best_cracks = self._select_best_cracks(crack_results)
            print(f"从蒙版中提取并分析了 {len(best_cracks)} 条有效裂隙")

            return {
                'image_name': image_name,
                'original_image_path': image_path,
                'crack_results': best_cracks,
                'success': True
            }
        except Exception as e:
            print(f"❌ 处理失败: {e}")
            return {'image_name': image_name, 'crack_results': [], 'success': False, 'error': str(e)}

    def create_summary_table(self, all_results):
        output_dir = "final_result_3/results/"
        os.makedirs(output_dir, exist_ok=True)
        table_data = []
        for result in all_results.values():
            if result['success'] and result['crack_results']:
                for i, crack in enumerate(result['crack_results']):
                    table_data.append({
                        '图像编号': result['image_name'], '裂隙编号': f'裂隙{i+1}',
                        '振幅R(mm)': f"{crack['R']:.2f}", '周期P(mm)': f"{crack['P']:.2f}",
                        '相位β(rad)': f"{crack['beta']:.3f}", '中心线位置C(mm)': f"{crack['C']:.2f}",
                        'JRC值': f"{crack.get('jrc_best', 0):.2f}"
                    })
            else:
                table_data.append({'图像编号': result['image_name'], '裂隙编号': '未检测到', '振幅R(mm)': '-', '周期P(mm)': '-', '相位β(rad)': '-', '中心线位置C(mm)': '-', 'JRC值': '-'})
        
        df = pd.DataFrame(table_data)
        csv_path = os.path.join(output_dir, "table2_complex_crack_results.csv")
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"📊 表2结果已保存: {csv_path}")
        return df

def main():
    """主函数"""
    print("="*80)
    print("🎯 新版简化裂隙分析系统 (从蒙版计算)")
    print("="*80)
    
    analyzer = NewSimplifiedComplexCrackAnalyzer()
    
    data_folder = "results_3"
    if not os.path.exists(data_folder):
        print(f"❌ 数据文件夹不存在: {data_folder}")
        return
    
    image_files = glob.glob(os.path.join(data_folder, 'result_图*.png'))
    if not image_files: 
        print("❌ 未找到 'result_图*.png' 格式的图像文件")
        return
    
    print(f"📁 找到 {len(image_files)} 个蒙版图像文件")
    
    all_results = {os.path.splitext(os.path.basename(f))[0]: analyzer.process_single_image_from_mask(f) for f in sorted(image_files)}
    
    analyzer.create_summary_table(all_results)
    
    output_dir = "final_result_3/results/"
    os.makedirs(output_dir, exist_ok=True)
    pickle_path = os.path.join(output_dir, "analysis_results.pkl")
    with open(pickle_path, 'wb') as f:
        pickle.dump(all_results, f)
    print(f"💾 详细分析结果已保存到: {pickle_path}")

    successful_detections = sum(1 for r in all_results.values() if r['success'] and r['crack_results'])
    total_cracks = sum(len(r['crack_results']) for r in all_results.values() if r['success'])
    
    print("\n" + "="*80)
    print("🎉 计算完成！")
    print(f"✅ 成功处理图像: {len(all_results)} 张")
    print(f"🔍 检测到裂隙的图像: {successful_detections} 张")
    print(f"📊 检测到的总裂隙数: {total_cracks} 条")
    print("\n📂 输出文件:")
    print(f"1. {pickle_path}")
    print(f"2. {os.path.join(output_dir, 'table2_complex_crack_results.csv')}")
    print("="*80)

if __name__ == "__main__":
    main()
