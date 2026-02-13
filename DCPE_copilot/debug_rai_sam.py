#!/usr/bin/env python3
"""调试rai_sam库加载问题"""
import sys
import os

# 添加rai_sam路径
sys.path.insert(0, "/usr/local/lib/python3.9/site-packages")

import rai_sam
print(f"rai_sam.__path__: {rai_sam.__path__}")

# 检查libs目录
libs_path = os.path.join(rai_sam.__path__[0], "libs")
print(f"libs_path: {libs_path}")
print(f"libs exists: {os.path.exists(libs_path)}")

if os.path.exists(libs_path):
    print(f"libs contents: {os.listdir(libs_path)}")

# 尝试直接加载.so文件
from ctypes import cdll
so_path = os.path.join(libs_path, "libsam_packager.so")
print(f"so_path: {so_path}")
print(f"so exists: {os.path.exists(so_path)}")

try:
    packager = cdll.LoadLibrary(so_path)
    print("Library loaded successfully!")
except Exception as e:
    print(f"Failed to load library: {e}")
