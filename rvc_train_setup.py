"""
RVC训练环境自动化安装脚本
用于训练AI唱花儿（花儿是西北地区的民歌形式）
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(cmd, check=True):
    """运行命令并输出结果"""
    print(f"\n执行: {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr)
    if check and result.returncode != 0:
        raise Exception(f"命令执行失败: {cmd}")
    return result

def check_gpu():
    """检查GPU环境"""
    print("\n=== 检查GPU环境 ===")
    result = run_command("nvidia-smi", check=False)
    if result.returncode != 0:
        print("警告: 未检测到NVIDIA GPU或驱动未安装")
        return False
    return True

def install_dependencies():
    """安装依赖包"""
    print("\n=== 安装Python依赖 ===")
    
    # 核心依赖
    packages = [
        "torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118",
        "fairseq",
        "faiss-cpu",
        "gradio>=3.34.0",
        "flask",
        "flask_cors",
        "scipy",
        "matplotlib",
        "tensorboard",
        "praat-parselmouth",
        "librosa==0.9.2",
        "numba",
        "pyworld",
        "sox",
        "ffmpeg-python",
        "validators",
        "stereo",
        "pydub",
        "edge-tts",
        "omegaconf",
        "pynvml",
        "onnxruntime-gpu",
        "crepe",
        "unidecode",
        "anyascii",
        "eng_to_ipa",
        "inflect",
        "cn2an",
        "jieba",
        "langdetect",
        "pyOpenSSL",
        "tqdm",
        "traceback2",
        "psutil"
    ]
    
    for pkg in packages:
        print(f"\n安装 {pkg}...")
        run_command(f"{sys.executable} -m pip install {pkg}", check=False)

def clone_rvc_repo():
    """克隆RVC仓库"""
    print("\n=== 克隆RVC仓库 ===")
    rvc_dir = Path("RVC")
    
    if rvc_dir.exists():
        print("RVC目录已存在，跳过克隆")
        return rvc_dir
    
    run_command("git clone https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI.git RVC")
    return rvc_dir

def setup_rvc_environment(rvc_dir):
    """设置RVC环境"""
    print("\n=== 设置RVC环境 ===")
    os.chdir(rvc_dir)
    
    # 创建必要的目录
    dirs = ["logs", "weights", "audios", "datasets"]
    for d in dirs:
        Path(d).mkdir(exist_ok=True)
        print(f"创建目录: {d}/")

def download_pretrained_models():
    """下载预训练模型"""
    print("\n=== 下载预训练模型 ===")
    print("请手动下载以下模型到 weights 目录:")
    print("1. D.pkl - https://huggingface.co/lj1995/VoiceConversionWebUI/blob/main/D.pkl")
    print("2. G.pkl - https://huggingface.co/lj1995/VoiceConversionWebUI/blob/main/G.pkl")
    print("3. hmepg_5Epochs.pth - https://huggingface.co/lj1995/VoiceConversionWebUI/blob/main/hmepg_5Epochs.pth")

def create_training_guide():
    """创建训练指南"""
    guide = """
    ================================
    RVC训练花儿.ai 步骤指南
    ================================
    
    1. 准备数据集
       - 收集花儿演唱音频，建议5-10分钟
       - 格式：WAV, 44100Hz, 单声道/立体声
       - 去除背景音和杂音
       - 放入 datasets/你的歌手名/ 目录
    
    2. 启动WebUI
       - 运行: python infer-web.py
       - 浏览器打开: http://localhost:7865
    
    3. 训练步骤
       a) 模型训练选项卡
          - 选择实验名称（如：huaer_singer1）
          - 目标采样率：44100Hz
          - 版本：v2（推荐）
          - 点击"一键训练"
       
       b) 或分步训练：
          - 步骤1: 数据处理（提取特征）
          - 步骤2: 训练模型（设置epochs: 100-200）
          - 步骤3: 提取索引
    
    4. 推理使用
       - 加载训练好的模型（weights目录下的.pth文件）
       - 加载索引文件
       - 上传要转换的音频
       - 调整音高（根据性别调整：男→女 +12，女→男 -12）
       
    5. 花儿演唱特点建议
       - 花儿多用高音，注意音高调节
       - 建议采样更多西北方言发音样本
       - 可在推理时调整响度因子补偿
    
    ================================
    """
    return guide

def main():
    print("="*50)
    print("RVC训练环境安装脚本 - 专为花儿AI训练设计")
    print("="*50)
    
    # 检查GPU
    has_gpu = check_gpu()
    
    # 安装依赖
    install_dependencies()
    
    # 克隆RVC
    rvc_dir = clone_rvc_repo()
    
    # 设置环境
    setup_rvc_environment(rvc_dir)
    
    # 下载模型提示
    download_pretrained_models()
    
    # 输出训练指南
    print(create_training_guide())
    
    print("\n✓ 环境配置完成!")
    print(f"\n启动训练WebUI:")
    print(f"  cd {rvc_dir}")
    print(f"  python infer-web.py")

if __name__ == "__main__":
    main()
