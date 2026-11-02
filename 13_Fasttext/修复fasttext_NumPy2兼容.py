"""修复 fasttext 未适配 NumPy 2 的 np.array(x, copy=False) 写法。

用法（确保用的是 nlp_gpu 解释器）：
    python 修复fasttext_NumPy2兼容.py
每次重装/升级 fasttext 后再跑一次即可。
"""
import re
import shutil
import sys
from pathlib import Path

import fasttext

target = Path(fasttext.__file__).resolve().with_name("FastText.py")
src = target.read_text(encoding="utf-8")

pattern = re.compile(r"np\.array\(([^,()]+),\s*copy=False\)")
patched, count = pattern.subn(lambda m: f"np.asarray({m.group(1).strip()})", src)

if count == 0:
    print("未发现 np.array(..., copy=False)，无需修复。" if "np.asarray" not in src
          else "文件已处于修复状态。")
    print(f"目标文件：{target}")
    sys.exit(0)

backup = target.with_name("FastText.py.bak")
if not backup.exists():
    shutil.copy2(target, backup)
    print(f"已备份原文件 -> {backup}")

target.write_text(patched, encoding="utf-8")
print(f"已修复 {count} 处 copy=False -> np.asarray")
print(f"目标文件：{target}")