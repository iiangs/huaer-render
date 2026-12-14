@echo off
chcp 65001 >nul
echo ====================================
echo RVC训练环境安装 - 花儿AI专用
echo ====================================
echo.

REM 检查Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo 错误: 未找到Python，请先安装Python 3.8-3.11
    pause
    exit /b 1
)

REM 检查Git
git --version >nul 2>&1
if %errorlevel% neq 0 (
    echo 警告: 未找到Git，正在尝试安装...
    winget install Git.Git
)

REM 检查FFmpeg
ffmpeg -version >nul 2>&1
if %errorlevel% neq 0 (
    echo 警告: 未找到FFmpeg，请手动安装
    echo 下载地址: https://ffmpeg.org/download.html
)

echo.
echo [1/4] 检查GPU...
nvidia-smi
if %errorlevel% neq 0 (
    echo 警告: 未检测到GPU，将使用CPU训练（速度较慢）
    set GPU_FLAG=cpu
) else (
    echo 检测到GPU ✓
    set GPU_FLAG=gpu
)

echo.
echo [2/4] 创建虚拟环境...
if not exist "rvc_env" (
    python -m venv rvc_env
    echo 虚拟环境已创建 ✓
) else (
    echo 虚拟环境已存在 ✓
)

echo.
echo [3/4] 激活环境并安装依赖...
call rvc_env\Scripts\activate.bat

echo 升级pip...
python -m pip install --upgrade pip

echo 安装PyTorch（CUDA版本）...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

echo 安装RVC核心依赖...
pip install fairseq faiss-cpu gradio flask flask_cors
pip install scipy matplotlib tensorboard praat-parselmouth
pip install librosa==0.9.2 numba pyworld
pip install ffmpeg-python sox
pip install edge-tts omegaconf pynvml
pip install onnxruntime-gpu crepe
pip install unidecode anyascii
pip install eng_to_ipa inflect cn2an jieba
pip install langdetect pyOpenSSL tqdm psutil

echo.
echo [4/4] 克隆RVC仓库...
if not exist "RVC" (
    git clone https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI.git RVC
    echo RVC仓库已克隆 ✓
) else (
    echo RVC仓库已存在 ✓
)

echo.
echo 创建必要目录...
cd RVC
if not exist "logs" mkdir logs
if not exist "weights" mkdir weights
if not exist "datasets" mkdir datasets
if not exist "audios" mkdir audios
cd ..

echo.
echo ====================================
echo ✓ 安装完成!
echo ====================================
echo.
echo 接下来的步骤:
echo 1. 下载预训练模型到 RVC\weights\
echo    - D.pkl: https://huggingface.co/lj1995/VoiceConversionWebUI/blob/main/D.pkl
echo    - G.pkl: https://huggingface.co/lj1995/VoiceConversionWebUI/blob/main/G.pkl
echo.
echo 2. 准备花儿演唱音频数据（5-10分钟，WAV格式）
echo    放入 RVC\datasets\歌手名\
echo.
echo 3. 启动训练WebUI:
echo    cd RVC
echo    call ..\rvc_env\Scripts\activate.bat
echo    python infer-web.py
echo.
pause
