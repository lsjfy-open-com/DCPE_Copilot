#!/usr/bin/env python3
"""性能对比测试"""
import sys
sys.path.insert(0, '/root/encrypted_milvus')

import os
import time
import numpy as np

# 设置环境变量
os.environ["DCPE_KEY_ID"] = "LD_ID_123456"
os.environ["DCPE_KEY_SECRET"] = "LD_Secret_0123456789"

from client import EncryptedMilvusClient, PerformanceComparator, DCPEConfig

print("=" * 70)
print("DCPE性能对比测试")
print("=" * 70)

# 创建对比工具
comparator = PerformanceComparator(dimension=4096, n_vectors=500)

# 运行完整对比
results = comparator.run_full_comparison()

print("\n" + "=" * 70)
print("测试完成!")
print("=" * 70)
