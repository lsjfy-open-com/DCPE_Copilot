#!/usr/bin/env python3
"""测试服务器环境：Milvus Lite和rai_sam"""
import os
import sys

print("=" * 60)
print("服务器环境测试")
print("=" * 60)

# 1. 检查系统架构
print(f"\n[1] 系统架构:")
import platform
print(f"    架构: {platform.machine()}")
print(f"    系统: {platform.system()} {platform.release()}")

# 2. 检查Milvus Lite
print(f"\n[2] Milvus Lite检查:")
try:
    from pymilvus import MilvusClient
    print("    pymilvus: OK")
except ImportError as e:
    print(f"    pymilvus: FAIL - {e}")

try:
    import milvus_lite
    print("    milvus_lite: OK")
except ImportError as e:
    print(f"    milvus_lite: FAIL - {e}")

# 3. 检查rai_sam
print(f"\n[3] rai_sam检查:")
try:
    import rai_sam
    print(f"    rai_sam: OK (version: {rai_sam.__version__})")
except ImportError as e:
    print(f"    rai_sam: FAIL - {e}")

# 4. 尝试加载rai_sam底层库
print(f"\n[4] rai_sam底层库加载测试:")
try:
    from rai_sam.engine.packager.vector import SamVectorPackager
    print("    SamVectorPackager: OK")
except OSError as e:
    print(f"    SamVectorPackager: FAIL - {e}")
    print("    原因: 库文件架构不匹配 (x86_64 vs aarch64)")
except Exception as e:
    print(f"    SamVectorPackager: FAIL - {type(e).__name__}: {e}")

# 5. 检查rai_sam库文件
print(f"\n[5] rai_sam库文件检查:")
rai_sam_path = "/usr/local/lib/python3.9/site-packages/rai_sam"
libs_path = os.path.join(rai_sam_path, "libs")
if os.path.exists(libs_path):
    for f in os.listdir(libs_path):
        fpath = os.path.join(libs_path, f)
        if os.path.isfile(fpath):
            import subprocess
            result = subprocess.run(['file', fpath], capture_output=True, text=True)
            print(f"    {f}: {result.stdout.strip()}")
else:
    print(f"    libs目录不存在: {libs_path}")

print("\n" + "=" * 60)
print("测试完成")
print("=" * 60)
