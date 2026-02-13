#!/usr/bin/env python3
"""详细诊断rai_sam加载问题"""
import os
import sys
import subprocess

print("=" * 70)
print("rai_sam详细诊断")
print("=" * 70)

# 1. 检查.so文件详细信息
print("\n[1] 检查.so文件:")
so_path = "/usr/local/lib/python3.9/site-packages/rai_sam/libs/libsam_packager.so"
print(f"    文件路径: {so_path}")
print(f"    文件存在: {os.path.exists(so_path)}")

if os.path.exists(so_path):
    # 文件权限
    stat_info = os.stat(so_path)
    print(f"    文件权限: {oct(stat_info.st_mode)}")
    print(f"    文件大小: {stat_info.st_size} bytes")
    
    # file命令输出
    result = subprocess.run(['file', so_path], capture_output=True, text=True)
    print(f"    文件类型: {result.stdout.strip()}")
    
    # ldd输出
    print("\n    依赖检查 (ldd):")
    result = subprocess.run(['ldd', so_path], capture_output=True, text=True)
    if result.returncode == 0:
        for line in result.stdout.strip().split('\n'):
            print(f"      {line}")
    else:
        print(f"    ldd失败: {result.stderr}")

# 2. 尝试不同的加载方式
print("\n[2] 尝试不同的加载方式:")

# 方式1: 直接用cdll.LoadLibrary
print("\n    方式1 - cdll.LoadLibrary(绝对路径):")
try:
    from ctypes import cdll
    lib = cdll.LoadLibrary(so_path)
    print("    SUCCESS!")
except Exception as e:
    print(f"    FAIL: {type(e).__name__}: {e}")

# 方式2: 设置LD_LIBRARY_PATH
print("\n    方式2 - 设置LD_LIBRARY_PATH:")
try:
    import ctypes
    libs_dir = os.path.dirname(so_path)
    os.environ['LD_LIBRARY_PATH'] = libs_dir
    
    # 重新加载
    if 'ctypes' in sys.modules:
        del sys.modules['ctypes']
    
    from ctypes import cdll
    lib = cdll.LoadLibrary(os.path.basename(so_path))
    print("    SUCCESS!")
except Exception as e:
    print(f"    FAIL: {type(e).__name__}: {e}")

# 方式3: 使用RTLD_GLOBAL
print("\n    方式3 - 使用RTLD_GLOBAL:")
try:
    from ctypes import cdll, RTLD_GLOBAL
    lib = cdll.LoadLibrary(so_path, mode=RTLD_GLOBAL)
    print("    SUCCESS!")
except Exception as e:
    print(f"    FAIL: {type(e).__name__}: {e}")

# 3. 检查系统库路径
print("\n[3] 系统库路径检查:")
print(f"    LD_LIBRARY_PATH: {os.environ.get('LD_LIBRARY_PATH', '未设置')}")
result = subprocess.run(['ldconfig', '-p'], capture_output=True, text=True)
print(f"    ldconfig缓存条目数: {len(result.stdout.strip().split(chr(10)))}")

# 4. 检查是否有qemu-user模拟
print("\n[4] 检查系统模拟支持:")
result = subprocess.run(['uname', '-m'], capture_output=True, text=True)
print(f"    系统架构: {result.stdout.strip()}")

# 5. 尝试安装qemu-user-static（如果可能）
print("\n[5] 尝试安装qemu-user-static:")
result = subprocess.run(['which', 'apt-get'], capture_output=True, text=True)
if result.returncode == 0:
    print("    apt-get可用，尝试安装...")
    result = subprocess.run(
        ['apt-get', 'install', '-y', 'qemu-user-static'],
        capture_output=True, text=True
    )
    print(f"    安装结果: {'SUCCESS' if result.returncode == 0 else 'FAIL'}")
    if result.returncode != 0:
        print(f"    错误: {result.stderr[:200]}")
else:
    print("    apt-get不可用或需要root权限")

print("\n" + "=" * 70)
print("诊断完成")
print("=" * 70)
