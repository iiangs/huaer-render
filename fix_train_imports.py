import os

# 修复所有train子模块的导入问题
train_dir = r"C:\Users\admin\Desktop\AIHuaer\RVC\train"

fix_code = """import os
import sys

# Fix for imports
_rvc_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _rvc_root not in sys.path:
    sys.path.insert(0, _rvc_root)

"""

# 需要修复的文件
files_to_fix = ['data_utils.py', 'losses.py', 'mel_processing.py', 'process_ckpt.py']

for filename in files_to_fix:
    filepath = os.path.join(train_dir, filename)
    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 如果已经修复过，跳过
        if '_rvc_root' in content:
            print(f"{filename} already fixed")
            continue
        
        # 在第一个import之前插入修复代码
        lines = content.split('\n')
        new_lines = []
        inserted = False
        
        for line in lines:
            if not inserted and line.startswith('import '):
                new_lines.append(fix_code.rstrip())
                inserted = True
            new_lines.append(line)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write('\n'.join(new_lines))
        
        print(f"Fixed {filename}")

print("\nDone!")
