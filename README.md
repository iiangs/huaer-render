# 花儿AI演唱模型 (Huaer AI Singer)

> 基于RVC的西北花儿演唱AI模型

## 模型概述

本项目是一个基于RVC（Retrieval-based Voice Conversion）训练的西北花儿演唱AI模型。花儿是流行于中国西北地区（甘肃、青海、宁夏等地）的传统民歌形式，以其高亢嘹亮的演唱风格和独特的音调著称。

### 模型文件
- **模型名称**：huaer-render.pth
- **模型格式**：PyTorch权重文件（.pth）
- **模型大小**：55MB
- **基础架构**：RVC v2
- **采样率**：40kHz

### 关键特性
- 基于真实西北花儿演唱数据训练
- 声音克隆与转换
- 支持实时推理
- 开源可复现

---

## 模型介绍

### 什么是花儿？

花儿是中国西北地区的传统民歌形式，具有以下特点：
- **音域宽广**：从小字组c到小字三组e，音域可达两个八度以上
- **音调高亢**：演唱时多用高音区，富有穿透力
- **地域特色**：分为河州花儿、洮岷花儿、宁夏花儿等多个流派
- **情感表达**：涵盖多种主题

### 技术架构

本项目基于RVC（Retrieval-based Voice Conversion）技术：
- **特征提取**：HuBERT + RMVPE（音高）
- **声学模型**：基于HiFi-GAN的生成器
- **检索增强**：FAISS索引加速
- **训练框架**：PyTorch

### 模型训练详情

| 参数 | 值 |
|------|-----|
| 训练数据 | 414首西北花儿 |
| 训练轮数 | 20 epochs |
| 采样率 | 40000 Hz |
| 批次大小 | 4 |
| 音高提取 | RMVPE |
| 模型版本 | v2 |
| 显卡要求 | NVIDIA GPU（建议6GB+显存） |

### 模型效果评估

根据实际测试结果：

| 音域 | 效果评级 | 说明 |
|------|---------|------|
| **高音区** | ⚠️ 较差 | 高音部分表现不佳，存在失真和走音现象 |
| **中音区** | ⚠️ 一般 | 中音部分表现较差，音色还原度不足 |


**已知问题**：
- 高音区音准不稳定，容易走音
- 训练轮数不足（仅20轮），模型未充分收敛
- 建议后续训练增加到100-200轮以提升效果

---

## 快速开始

### 方法1：自动安装（推荐）
双击运行 `install_rvc.bat`

### 方法2：手动安装
```bash
# 创建虚拟环境
python -m venv rvc_env
rvc_env\Scripts\activate

# 安装PyTorch（CUDA版本）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装RVC核心依赖
pip install fairseq faiss-cpu gradio flask flask_cors scipy matplotlib tensorboard
pip install librosa==0.9.2 numba pyworld praat-parselmouth ffmpeg-python
pip install edge-tts omegaconf pynvml onnxruntime-gpu crepe unidecode anyascii
pip install eng_to_ipa inflect cn2an jieba langdetect pyOpenSSL tqdm psutil

# 克隆RVC
git clone https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI.git RVC
```

## 模型推理

### 前置要求

1. **下载预训练模型**（训练自己的模型需要，推理不需要）
   
   下载以下文件到 `RVC/assets/pretrained_v2/` 目录：
   - [f0G40k.pth](https://huggingface.co/lj1995/VoiceConversionWebUI/blob/main/f0G40k.pth) - 生成器预训练模型
   - [f0D40k.pth](https://huggingface.co/lj1995/VoiceConversionWebUI/blob/main/f0D40k.pth) - 判别器预训练模型

2. **已训练模型**
   
   本项目已包含训练好的 `huaer-render.pth` 模型，位于 `RVC/assets/weights/` 目录，可直接使用。

### 推理步骤

1. **启动WebUI**
   ```bash
   # 方法1：快速启动
   .\start_rvc.bat
   
   # 方法2：手动启动
   cd RVC
   call ..\rvc_env\Scripts\activate
   python webui.py
   ```
   
   浏览器打开：http://localhost:7865

2. **加载模型**
   - 在"模型推理"标签页中
   - 点击"刷新音色列表"
   - 选择 `huaer-render.pth` 模型

3. **上传音频**
   - 支持拖拽或点击上传
   - 建议使用WAV格式，44100Hz采样率
   - 音频时长建议3-10分钟

4. **调整参数**（花儿优化建议）
   - **变调**：
     - 男声→女声：+12 半音
     - 女声→男声：-12 半音
     - 花儿高音补偿：可微调 ±1-2 半音
   - **音高提取算法**：推荐使用 RMVPE 或 Crepe
   - **检索特征占比**：0.75（默认值）
   - **滤波器包络**：0.3-0.5（保留高频）
   - **保护清辅音**：0.33

5. **开始转换**
   - 点击"转换"按钮
   - 等待处理完成
   - 下载输出音频

### 推理示例

```bash
# 使用命令行推理（可选）
cd RVC
call ..\rvc_env\Scripts\activate
python infer/cli.py --model huaer-render.pth --input input.wav --output output.wav
```

---

## 模型训练

### 训练数据准备

#### 数据集要求

1. **音频质量**：
   - 时长：建议5-15分钟纯净人声
   - 格式：WAV, 44100Hz, 16bit
   - 去除伴奏、杂音、掌声等

2. **花儿特色**：
   - 保留高音部分的真实性
   - 收集多种花儿调式样本（如：河州花儿、洮岷花儿）
   - 建议包含不同情感表达（欢快、忧伤）

3. **本次训练数据**：
   - 数据量：414首西北花儿演唱音频
   - 数据处理：降噪、人声分离、切片归一化

### 训练参数建议

#### 一键训练模式
```
实验名称: huaer_render_v1
目标采样率: 44100Hz
版本: v2（推荐）
每张显卡的总线程数: 4-8（根据你的GPU调整）
保存频率: 10 epochs
总训练轮数: 100-200
```

#### 分步训练模式
1. **步骤1 - 数据处理**
   - 选择数据集文件夹
   - 勾选"是否算法自动对齐音频"（避免时间不同步）
   
2. **步骤2 - 特征提取**
   - 音高提取算法：crepe（推荐）或 pm
   - 模型版本：v2
   
3. **步骤3 - 训练**
   - 保存每个 N 轮：5-10
   - 训练总轮数：100-200
   - 批次大小：6-16（根据显存调整）
   
4. **步骤4 - 索引提取**
   - 必须执行，提升推理质量

### 推理参数（花儿特别优化）

```
音高设置：
- 男→女：+12 半音
- 女→男：-12 半音
- 花儿高音特色：可微调 ±1-2 半音

滤波器包络：
- 花儿高音：0.3-0.5（保留高频）

响度因子：0.4-0.6
保护清辅音和呼吸声：0.33
```

## 目录结构
```
AIHuaer/
├── README.md                # 项目说明
├── install_rvc.bat          # 自动安装脚本
├── start_rvc.bat            # 快速启动
├── rvc_train_setup.py       # Python安装脚本
├── .gitignore               # Git忽略配置
├── RVC/                     # RVC主程序
│   ├── webui.py            # WebUI启动文件
│   ├── assets/
│   │   ├── weights/        # 模型存放
│   │   │   └── huaer-render.pth  # 已训练的花儿AI模型
│   │   ├── pretrained_v2/  # 预训练模型
│   │   ├── hubert_base/    # HuBERT模型
│   │   └── rmvpe/          # RMVPE模型
│   ├── logs/               # 训练日志
│   │   └── huaer-render/ # 花儿AI训练日志
│   ├── datasets/           # 训练数据（已忽略）
│   └── audios/             # 测试音频（已忽略）
└── rvc_env/                # 虚拟环境（已忽略）
```

## GPU显存要求

```
数据时长    最小显存    推荐显存
5分钟       4GB         6GB
10分钟      6GB         8GB
15分钟+     8GB         10GB+
```

## 许可证

本项目基于 RVC (Retrieval-based-Voice-Conversion) 开源项目，遵循 MIT 协议。

使用本软件训练和导出的声音，使用者需自行承担责任。

---

## 有GPU加速提示
检测命令：`nvidia-smi`
如果显示GPU信息，说明CUDA已安装，训练时将自动使用GPU加速。

## 开始使用

### 使用已训练好的花儿AI模型

```bash
# 方法1：快速启动
.\start_rvc.bat

# 方法2：手动启动
cd RVC
call ..\rvc_env\Scripts\activate
python webui.py
```

浏览器打开：http://localhost:7865

在WebUI中选择 `huaer-render.pth` 模型即可开始推理。