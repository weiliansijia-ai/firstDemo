# Problem3 - 复杂裂隙的定量分析建模

## 项目概述

复杂裂隙的定量分析建模系统是专门针对具有复杂几何形态的岩石裂隙进行**JRC粗糙度系数**计算和定量表征的系统。本系统基于经验公式**JRC = 51.85 × Z2^0.6 - 10.37**，通过多种算法检测裂隙轮廓，并采用不同采样策略计算Z2参数，最终获得裂隙的粗糙度特征。

## 核心理论基础

### 1. JRC粗糙度系数

**JRC (Joint Roughness Coefficient)** 是岩石裂隙表面粗糙度的定量指标，广泛应用于岩石力学和工程地质领域。

**经验公式：**
```
JRC = 51.85 × Z2^0.6 - 10.37
```

**参数含义：**
- **JRC**：粗糙度系数，范围0-20
- **Z2**：斜率方差的平方根，反映轮廓线的起伏程度

### 2. Z2参数计算

**理论公式 (Integral Form):**
根据赛题文本定义，Z₂是裂隙轮廓斜率的均方根，其更严谨的积分形式为：
```
Z₂ = √[ (1/L) * ∫(dy/dx)² dx ]
```

**离散实现 (Discrete Implementation):**
代码通过对积分的离散求和来实现该公式，以确保计算的准确性：
```
Z₂ ≈ √[ (1/L) * Σ( (slope_i)² * Δx_i ) ]
```

**参数含义：**
- **Z₂**: 斜率均方根，反映轮廓线的起伏程度。
- **L**: 裂隙轮廓的总长度，根据赛题定义为钻孔周长。
- **dy/dx**: 裂隙轮廓在某一点的真实物理斜率（无量纲）。
- **Δx_i**: 每个离散段的物理长度。

### 3. JRC标准分类

| JRC范围 | 粗糙度等级 | 工程特征 |
|---------|------------|----------|
| 0-2     | 极光滑     | 抛光表面 |
| 2-4     | 光滑       | 平整表面 |
| 4-6     | 略粗糙     | 轻微起伏 |
| 6-8     | 粗糙       | 明显起伏 |
| 8-10    | 很粗糙     | 显著起伏 |
| 10-12   | 极粗糙     | 强烈起伏 |
| 12-14   | 非常粗糙   | 剧烈起伏 |
| 14-16   | 超粗糙     | 极端起伏 |
| 16-18   | 极超粗糙   | 锯齿状   |
| 18-20   | 最粗糙     | 高度不规则|

## 技术架构

### 1. 总体流程

```
输入图像 → 预处理 → 四种检测方法 → 轮廓提取 → 采样分析 → Z2计算 → JRC计算
```

### 2. 系统参数

```python
# 钻孔物理参数
bore_diameter = 30  # mm
bore_circumference = π × 30 ≈ 94.25  # mm

# 分析参数
采样点数: [50, 100, 200, 300]
采样方法: ['uniform', 'adaptive', 'curvature_based']
最小面积阈值: 50像素²
最小轮廓点数: 20点
```

## 核心算法实现

### 1. 多方法裂隙检测

#### 1.1 数学建模方法

**核心策略：** 增强的多尺度边缘检测

```python
def mathematical_crack_detection(gray_image):
    # 1. 多尺度Canny边缘检测
    edges_1 = cv2.Canny(gray_image, 30, 100)
    edges_2 = cv2.Canny(gray_image, 50, 150) 
    edges_3 = cv2.Canny(gray_image, 70, 200)
    combined_edges = edges_1 | edges_2 | edges_3
    
    # 2. 梯度幅值检测
    grad_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
    gradient_mag = np.sqrt(grad_x**2 + grad_y**2)
    
    # 3. 自适应阈值 (82百分位数)
    grad_threshold = np.percentile(gradient_mag, 82)
    grad_binary = gradient_mag > grad_threshold
    
    # 4. 形态学融合
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    combined = combined_edges | grad_binary
    result = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
    result = cv2.morphologyEx(result, cv2.MORPH_OPEN, kernel)
    
    return result.astype(bool)
```

#### 1.2 统计建模方法

**核心策略：** 基于多种统计特征和纹理分析

```python
def statistical_crack_detection(gray_image):
    # 1. 多窗口局部统计特征
    window_sizes = [3, 5, 7]
    for ws in window_sizes:
        local_mean = cv2.filter2D(gray_image, -1, np.ones((ws, ws))/(ws**2))
        local_var = cv2.filter2D(gray_image**2, -1, np.ones((ws, ws))/(ws**2)) - local_mean**2
        local_std = np.sqrt(np.maximum(local_var, 0))
        
    # 2. 强度特征 (25百分位数)
    intensity_threshold = np.percentile(gray_image, 25)
    dark_mask = gray_image < intensity_threshold
    
    # 3. LBP纹理特征
    lbp = local_binary_pattern(gray_image, 8, 1, method='uniform')
    lbp_var = ndimage.generic_filter(lbp, np.var, size=5)
    lbp_threshold = np.percentile(lbp_var, 80)
    lbp_mask = lbp_var > lbp_threshold
    
    # 4. 特征融合
    combined_stat = (统计掩码 & dark_mask & lbp_mask)
    return combined_stat
```

#### 1.3 机器学习方法

**核心策略：** 基于随机森林的特征分类

```python
def machine_learning_crack_detection(gray_image):
    # 1. 多维特征提取
    features = extract_ml_features(gray_image)  # 8维特征
    # [强度, 梯度幅值, 梯度方向, 多尺度模糊, 边缘, 局部统计]
    
    # 2. 伪标签生成
    pseudo_labels = mathematical_result | statistical_result
    
    # 3. 随机森林训练
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    # 4. 全图预测
    predictions = rf.predict(features_flat)
    return predictions.reshape(height, width)
```

#### 1.4 深度学习方法

**核心策略：** 基于MLP的像素级分类

```python
def deep_learning_crack_detection(gray_image):
    # 1. 深度特征提取
    deep_features = extract_deep_features(gray_image)  # 10维特征
    # [多方向边缘响应 + 多尺度高斯-拉普拉斯]
    
    # 2. MLP神经网络
    mlp = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500)
    mlp.fit(X_train, y_train.astype(float))
    
    # 3. 预测与阈值化
    predictions = mlp.predict(features_flat)
    result = (predictions > 0.5).reshape(height, width)
    return result
```

### 2. 裂隙轮廓提取

#### 2.1 集成检测

```python
# 投票机制
vote_count = (math_result + stat_result + ml_result + dl_result)
final_result = vote_count >= 2  # 至少两种方法认为是裂隙
```

#### 2.2 连通组件分析

```python
labeled = measure.label(final_result)
regions = measure.regionprops(labeled)

for region in regions:
    if region.area >= 50:  # 最小面积过滤
        contour_coords = measure.find_contours(mask, 0.5)
        if len(longest_contour) >= 20:  # 最小点数过滤
            contours.append(longest_contour)
```

## 采样策略与JRC计算

### 1. 三种采样方法

#### 1.1 等间距采样 (Uniform)
```python
x_uniform = np.linspace(x_min, x_max, N)
y_uniform = interp1d(x_sorted, y_sorted)(x_uniform)
```

#### 1.2 自适应采样 (Adaptive)
```python
# 基于曲率的自适应密度
curvature = abs(dx * d2y - dy * d2x) / (dx² + dy²)^1.5
sampling_density = 1 + 2 * curvature_normalized
```

#### 1.3 曲率关键点采样 (Curvature-based)
```python
d2y = gradient(gradient(y_sorted, x_sorted), x_sorted)
key_points = where(abs(d2y) > percentile(abs(d2y), 70))
```

### 2. Z2与JRC计算

```python
def calculate_Z2(x_coords, y_coords):
    slopes_squared = []
    for i in range(len(x_coords) - 1):
        dx = x_coords[i+1] - x_coords[i]
        dy = y_coords[i+1] - y_coords[i]
        if dx != 0:
            slope = dy / dx
            slopes_squared.append(slope**2)
    
    Z2 = np.sqrt(np.mean(slopes_squared))
    return Z2

def calculate_JRC(Z2):
    JRC = 51.85 * (Z2 ** 0.6) - 10.37
    return np.clip(JRC, 0, 20)
```

## 输出结果

### 1. 结果文件
- **分析图表**: `beautiful_analysis_*.png/pdf`
- **数据表格**: `table2_complex_crack_results.csv`
- **汇总分析**: `summary_jrc_analysis.png/pdf`

### 2. 统计指标
- JRC值分布
- Z2参数统计  
- 采样方法影响分析
- 裂隙面积与JRC关系

## 使用方法

```python
from complex_crack_analysis import ComplexCrackAnalyzer

# 初始化分析器
analyzer = ComplexCrackAnalyzer(input_dir="../附件3")

# 运行完整分析
results = analyzer.run_analysis()
```

---

*本系统专注于复杂裂隙的JRC粗糙度定量分析，为岩石工程提供可靠的粗糙度参数。*