# 🗑️ 垃圾分类识别系统 (Garbage Classification System)

一个基于深度学习的智能垃圾分类系统，使用 PyTorch 和 Streamlit 构建，支持实时图像分类和多种城市垃圾分类标准。

## 📋 目录

- [功能特性](#功能特性)
- [系统要求](#系统要求)
- [安装步骤](#安装步骤)
- [快速开始](#快速开始)
- [使用说明](#使用说明)
- [项目结构](#项目结构)
- [配置说明](#配置说明)
- [常见问题](#常见问题)

## ✨ 功能特性

### 核心功能
- **12种垃圾类别识别**：纸张、纸板、玻璃（棕色/绿色/白色）、金属、塑料、衣物、鞋子、电池、生物垃圾、其他垃圾
- **4大分类标准**：可回收物、有害垃圾、厨余垃圾、其他垃圾
- **实时图像分类**：支持图片上传或摄像头实时拍摄
- **多城市标准支持**：支持上海、北京、深圳、广州等不同城市的垃圾分类标准
- **智能边界警告**：当模型对两个相似类别不确定时，提供分类建议

### 高级特性
- **测试时数据增强 (TTA)**：提高预测准确性
- **混淆矩阵分析**：识别模型容易混淆的类别
- **类别权重平衡**：处理数据不平衡问题
- **焦点损失函数**：更好地处理困难样本
- **数据增强**：增强模型泛化能力
- **图像增强功能**：自动优化图像亮度和对比度，提高识别准确率

### 用户互动功能
- **🏆 成就系统**：跟踪分类统计，解锁徽章和成就
  - 总分类数统计
  - 各类别分类统计（可回收物、有害垃圾、厨余垃圾、其他垃圾）
  - 多种成就徽章（新手、小能手、环保达人等）
  - 成就解锁通知和展示
- **🗺️ 附近回收点定位**：集成高德地图，查找最近的垃圾回收点
  - 支持地址输入和坐标定位
  - 自动生成高德地图搜索链接
  - 支持导航到最近回收点
  - 根据垃圾类别智能推荐对应回收站
- **🌍 多语言支持**：支持中文、英文、日文、韩文、西班牙文
  - 界面语言切换
  - 分类标签本地化
  - 提示信息多语言显示

## 💻 系统要求

- Python 3.8 或更高版本
- Windows 10/11 或 Linux/macOS
- 至少 4GB RAM（推荐 8GB+）
- 可选：NVIDIA GPU（CUDA 支持）用于加速训练

## 📦 安装步骤

### 1. 克隆或下载项目

```bash
cd "C:\Users\MSI-NB\Desktop\Garbage Distribution"
```

### 2. 安装依赖包

```bash
pip install -r requirements.txt
```

主要依赖包包括：
- `torch>=2.0.0` - PyTorch 深度学习框架
- `torchvision>=0.15.0` - 计算机视觉工具
- `streamlit>=1.28.0` - Web 应用框架
- `matplotlib>=3.7.0` - 数据可视化
- `numpy>=1.24.0` - 数值计算
- `Pillow>=10.0.0` - 图像处理
- `scikit-learn>=1.3.0` - 机器学习工具
- `pandas>=2.0.0` - 数据处理
- `seaborn>=0.12.0` - 统计可视化
- `folium>=0.14.0` - 地图可视化库
- `streamlit-folium>=0.15.0` - Streamlit 地图组件
- `requests>=2.31.0` - HTTP 请求库（用于地图 API）

### 3. 准备数据集

确保数据集结构如下：
```
data/
└── raw/
    ├── battery/
    ├── biological/
    ├── brown-glass/
    ├── cardboard/
    ├── clothes/
    ├── green-glass/
    ├── metal/
    ├── paper/
    ├── plastic/
    ├── shoes/
    ├── trash/
    └── white-glass/
```

每个文件夹包含对应类别的图片文件（.jpg, .jpeg, .png, .bmp）。

## 🚀 快速开始

### 步骤 1: 分析数据分布

```bash
python data_utils.py
```

这将：
- 统计每个类别的图片数量
- 生成类别分布图表（`distribution.png`）
- 计算类别权重以处理数据不平衡

### 步骤 2: 训练模型

```bash
python train.py
```

训练过程将：
- 加载数据并应用数据增强
- 使用 MobileNetV3 模型进行训练
- 自动保存最佳模型到 `best_model.pth`
- 显示训练和验证准确率

**注意**：训练可能需要 30 分钟到数小时，取决于您的 GPU 和数据集大小。

### 步骤 3: 评估模型（可选）

```bash
python evaluate.py
```

这将：
- 在验证集上评估模型性能
- 生成混淆矩阵（`confusion_matrix.png`）
- 保存混淆矩阵数据用于边界警告功能
- 显示详细的分类报告

### 步骤 4: 启动 Web 应用

```bash
streamlit run app.py
```

应用将在浏览器中自动打开，默认地址：`http://localhost:8501`

## 📖 使用说明

### Web 应用使用指南

#### 1. 选择城市标准

在左侧边栏顶部，选择您所在的城市：
- **默认（国家标准）** - 通用分类标准
- **上海** - 使用"湿垃圾"和"干垃圾"分类
- **北京** - 使用"厨余垃圾"分类
- **深圳** - 使用"易腐垃圾"分类
- **广州** - 使用"餐厨垃圾"分类

#### 2. 上传或拍摄图片

**方式一：上传图片**
- 点击"Upload Image"
- 选择"Browse files"或拖拽图片到上传区域
- 支持格式：JPG, JPEG, PNG, BMP

**方式二：使用摄像头**
- 点击"Use Camera"
- 允许浏览器访问摄像头
- 点击拍照按钮

#### 3. 查看分类结果

系统将显示：
- **主要预测结果**：类别名称、所属分类、置信度
- **颜色编码**：
  - 🔵 蓝色 - 可回收物
  - 🔴 红色 - 有害垃圾
  - 🟢 绿色 - 厨余垃圾
  - ⚫ 灰色 - 其他垃圾
- **Top 3 预测**：显示前三个最可能的类别
- **边界警告**：如果模型不确定，会显示检查建议
- **详细概率表**：所有类别的预测概率

#### 4. 理解边界警告

当模型对两个相似类别不确定时（例如：玻璃 vs 塑料），系统会显示：
- ⚠️ 警告提示
- 💡 分类建议
- 📋 检查清单
- 📊 两个类别的概率对比

#### 5. 查看成就和统计

在左侧边栏的"🏆 Achievements & Statistics"部分，您可以：
- 查看总分类次数
- 查看各类别的分类统计（可回收物、有害垃圾、厨余垃圾、其他垃圾）
- 查看已解锁的成就徽章
- 点击展开查看所有成就详情

#### 6. 查找附近回收点

识别垃圾后，系统会询问是否需要查看回收点：
1. 点击"是，查看回收点"
2. 输入您的地址（或坐标）
3. 点击"🔍 开始查找附近的回收点"
4. 系统会生成高德地图链接，点击链接即可在高德地图中搜索该地址附近的对应类别回收站
5. 高德地图搜索框会自动填入"地址 + 垃圾类别 + 回收站"的查询文本

#### 7. 切换语言

在左侧边栏底部，可以选择界面语言：
- 中文（默认）
- English
- 日本語
- 한국어
- Español

### 命令行工具使用

#### 训练模型

```bash
python train.py
```

**训练参数**（可在 `config.py` 中修改）：
- `NUM_EPOCHS = 50` - 训练轮数
- `BATCH_SIZE = 32` - 批次大小
- `LEARNING_RATE = 0.001` - 学习率
- `USE_FOCAL_LOSS = True` - 使用焦点损失
- `USE_COSINE_SCHEDULER = True` - 使用余弦退火学习率

#### 评估模型

```bash
python evaluate.py
```

生成：
- 混淆矩阵图片
- 每类别的精确率、召回率、F1 分数
- 整体准确率统计

#### 分析数据分布

```bash
python data_utils.py
```

生成：
- 类别分布柱状图
- 类别权重信息
- 数据集统计信息

## 📁 项目结构

```
Garbage Distribution/
├── app.py                      # Streamlit Web 应用
├── train.py                    # 模型训练脚本
├── evaluate.py                 # 模型评估脚本
├── data_utils.py               # 数据处理工具
├── model.py                    # 模型定义
├── losses.py                   # 损失函数定义
├── confusion_analysis.py       # 混淆矩阵分析
├── config.py                   # 配置文件
├── requirements.txt            # 依赖包列表
├── README.md                   # 使用手册（本文件）
│
├── achievement_system.py       # 成就系统模块
├── map_service.py              # 地图服务模块（高德地图集成）
├── i18n.py                     # 国际化/多语言支持
├── image_enhancement.py        # 图像增强功能
├── recycling_location.py       # 回收点位置管理
├── init_recycling_points.py    # 回收点数据初始化
│
├── data/
│   └── raw/                    # 原始数据集
│       ├── battery/
│       ├── biological/
│       ├── brown-glass/
│       ├── cardboard/
│       ├── clothes/
│       ├── green-glass/
│       ├── metal/
│       ├── paper/
│       ├── plastic/
│       ├── shoes/
│       ├── trash/
│       └── white-glass/
│
├── best_model.pth              # 训练好的模型（训练后生成）
├── distribution.png            # 数据分布图（运行 data_utils.py 后生成）
├── confusion_matrix.png        # 混淆矩阵图（运行 evaluate.py 后生成）
├── confusion_matrix_data.npz   # 混淆矩阵数据（运行 evaluate.py 后生成）
├── achievements.db             # 成就系统数据库（自动生成）
└── recycling_locations.db      # 回收点位置数据库（自动生成）
```

## ⚙️ 配置说明

### 模型配置 (`config.py`)

```python
# 模型架构
MODEL_NAME = 'mobilenet_v3_small'  # 可选: 'resnet18', 'resnet34'
IMAGE_SIZE = 224                   # 输入图像尺寸
BATCH_SIZE = 32                    # 批次大小
NUM_EPOCHS = 50                    # 训练轮数
LEARNING_RATE = 0.001              # 初始学习率

# 训练改进选项
USE_FOCAL_LOSS = True              # 使用焦点损失
FOCAL_LOSS_GAMMA = 2.0             # 焦点损失参数
USE_GRADIENT_CLIPPING = True       # 梯度裁剪
USE_COSINE_SCHEDULER = True        # 余弦退火学习率
EARLY_STOPPING_PATIENCE = 10       # 早停耐心值
```

### 数据路径配置

```python
DATA_DIR = 'data/raw'              # 数据集路径
MODEL_SAVE_PATH = 'best_model.pth' # 模型保存路径
```

### 城市分类标准

系统支持多个城市的分类标准，可在 `config.py` 中的 `CITY_CONFIGS` 字典中添加新城市。

### 高德地图 API 配置

如需使用附近回收点定位功能，需要配置高德地图 API Key：

1. **获取 API Key**：
   - 访问 [高德开放平台](https://lbs.amap.com/)
   - 注册账号并创建应用
   - 获取 Web 服务 API Key

2. **配置 API Key**：
   - 方式一：设置环境变量
     ```bash
     # Windows
     set GAODE_API_KEY=your_api_key_here
     
     # Linux/macOS
     export GAODE_API_KEY=your_api_key_here
     ```
   - 方式二：在 `config.py` 中直接修改
     ```python
     GAODE_API_KEY = 'your_api_key_here'
     ```

3. **功能说明**：
   - 地址转坐标（Geocoding）
   - 坐标转地址（Reverse Geocoding）
   - POI 搜索（回收点搜索）
   - 路线规划（导航功能）

### 成就系统配置

成就系统使用 SQLite 数据库存储用户统计和成就数据：
- 数据库文件：`achievements.db`（自动创建）
- 统计信息：总分类数、各类别分类数
- 成就类型：首次分类、分类次数里程碑、类别专精等
- 徽章稀有度：普通、稀有、史诗、传说

成就定义在 `config.py` 的 `ACHIEVEMENTS` 字典中，可以自定义添加新成就。

## ❓ 常见问题

### Q1: 模型预测不准确怎么办？

**A:** 可能的原因和解决方案：
1. **模型未训练**：确保已运行 `python train.py` 完成训练
2. **数据质量**：检查数据集是否包含足够的样本和多样性
3. **重新训练**：尝试增加训练轮数或调整学习率
4. **数据增强**：系统已启用强数据增强，可提高泛化能力

### Q2: 训练时出现内存不足错误

**A:** 解决方案：
- 减小 `BATCH_SIZE`（在 `config.py` 中改为 16 或 8）
- 关闭其他占用内存的程序
- 如果使用 GPU，确保有足够的显存

### Q3: 所有预测都是同一个类别

**A:** 可能原因：
- 模型未正确训练
- 类别映射错误
- 检查 `best_model.pth` 是否存在且为最新训练结果

### Q4: Streamlit 应用无法启动

**A:** 检查：
- 是否安装了所有依赖：`pip install -r requirements.txt`
- Python 版本是否为 3.8+
- 端口 8501 是否被占用

### Q5: 如何添加新的城市分类标准？

**A:** 在 `config.py` 中添加新的城市配置：

```python
NEW_CITY_CONFIG = {
    'name': 'New City',
    'name_cn': '新城市',
    'class_to_category': {
        # 定义类别映射
        'paper': 'Recyclable',
        # ... 其他类别
    },
    'category_labels': {
        'Recyclable': '可回收物',
        # ... 其他标签
    },
    'category_colors': CATEGORY_COLORS.copy()
}

# 添加到 CITY_CONFIGS
CITY_CONFIGS['new_city'] = NEW_CITY_CONFIG
```

### Q6: 训练需要多长时间？

**A:** 取决于：
- **CPU 训练**：可能需要数小时到一天
- **GPU 训练**：通常 30 分钟到 2 小时
- **数据集大小**：图片越多，训练时间越长
- **训练轮数**：默认 50 轮，可通过早停提前结束

### Q7: 如何提高模型准确率？

**A:** 建议：
1. **增加数据**：收集更多、更多样化的图片
2. **数据平衡**：确保各类别样本数量相对均衡
3. **调整超参数**：尝试不同的学习率、批次大小
4. **使用更大的模型**：将 `MODEL_NAME` 改为 `resnet34`
5. **训练更长时间**：增加 `NUM_EPOCHS`

### Q8: 边界警告功能不工作

**A:** 确保：
- 已运行 `python evaluate.py` 生成混淆矩阵数据
- `confusion_matrix_data.npz` 文件存在
- 预测的两个类别确实具有高且接近的置信度

### Q9: 附近回收点功能无法使用

**A:** 检查：
- 是否配置了高德地图 API Key（见[配置说明](#高德地图-api-配置)）
- API Key 是否有效且有足够的调用配额
- 网络连接是否正常
- 如果 API Key 未配置，系统会提示但不会影响其他功能

### Q10: 成就系统数据丢失

**A:** 成就数据存储在 `achievements.db` 文件中：
- 确保该文件未被删除
- 如需重置，删除 `achievements.db` 文件即可
- 数据按用户 ID 存储，默认用户 ID 为 'default'

### Q11: 如何切换界面语言？

**A:** 在 Streamlit 应用的左侧边栏底部，有一个语言选择器，选择您想要的语言即可。系统支持：
- 中文（默认）
- English
- 日本語
- 한국어
- Español

## 🔧 故障排除

### Windows OpenMP 错误

如果遇到 `OMP: Error #15` 错误，系统已自动处理。如果仍有问题，可手动设置：

```bash
set KMP_DUPLICATE_LIB_OK=TRUE
```

### 模型加载失败

检查：
- `best_model.pth` 文件是否存在
- 文件是否完整（未损坏）
- 模型架构是否匹配

### 数据加载错误

确保：
- 数据集路径正确（`data/raw`）
- 每个类别文件夹包含图片文件
- 图片格式支持（.jpg, .jpeg, .png, .bmp）

### 模块导入错误（ModuleNotFoundError）

如果遇到 `ModuleNotFoundError: No module named 'folium'` 等错误：

**A:** 确保在正确的 Python 环境中安装依赖：
- 如果使用虚拟环境，先激活虚拟环境：`source .venv/bin/activate`（Linux/macOS）或 `.venv\Scripts\activate`（Windows）
- 如果使用 Anaconda，确保在 Anaconda 环境中安装：`conda install folium` 或 `pip install folium`
- 重新安装所有依赖：`pip install -r requirements.txt`

**注意**：如果 Streamlit 运行在 Anaconda 环境，但依赖安装在虚拟环境中，会出现此错误。确保在运行 Streamlit 的同一环境中安装所有依赖。

## 📊 性能指标

训练完成后，模型通常能达到：
- **整体准确率**：85-95%（取决于数据集质量）
- **每类别 F1 分数**：80-95%
- **推理速度**：< 100ms/图片（GPU）或 < 500ms/图片（CPU）

## 🤝 贡献

欢迎提交问题和改进建议！

## 📄 许可证

本项目仅供学习和研究使用。

## 📞 支持

如有问题，请检查：
1. 本文档的常见问题部分
2. 代码注释和错误信息
3. 项目配置文件

---

**祝您使用愉快！** 🎉

