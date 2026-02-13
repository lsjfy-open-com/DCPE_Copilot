#!/usr/bin/env python3
"""大规模性能测试"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, '/root/encrypted_milvus')

os.environ["DCPE_KEY_ID"] = "LD_ID_123456"
os.environ["DCPE_KEY_SECRET"] = "LD_Secret_0123456789"

from client import EncryptedMilvusClient, DCPEConfig
from pymilvus import MilvusClient

print("=" * 70)
print("大规模性能测试 - 5000个4096维向量")
print("=" * 70)

dimension = 4096
n_vectors = 5000

# 生成测试数据
np.random.seed(42)
test_vectors = [np.random.randn(dimension).tolist() for _ in range(n_vectors)]
test_query = np.random.randn(dimension).tolist()

print(f"\n测试数据: {n_vectors} 个向量, 维度 {dimension}")

# 测试加密性能
print("\n[1] 加密性能测试...")
from encrypted_milvus import DCPEEncryptor
dcpe = DCPEEncryptor(
    os.environ["DCPE_KEY_ID"],
    os.environ["DCPE_KEY_SECRET"],
    scale=1000.0,
    beta=0.99,
    dimension=dimension
)

start = time.time()
for vec in test_vectors:
    dcpe.encrypt_vector(vec)
encryption_time = time.time() - start
print(f"  加密{n_vectors}个向量: {encryption_time:.2f}s")
print(f"  平均每个向量: {encryption_time/n_vectors*1000:.3f}ms")
print(f"  吞吐量: {n_vectors/encryption_time:.0f} 向量/秒")

# 创建客户端并测试
print("\n[2] 创建Collection并插入数据...")

# 明文
plaintext_client = MilvusClient(uri="./benchmark_plaintext.db")
plaintext_client.create_collection(collection_name="benchmark", dimension=dimension)
plaintext_data = [{"id": i, "vector": vec} for i, vec in enumerate(test_vectors)]

start = time.time()
plaintext_client.insert(collection_name="benchmark", data=plaintext_data)
plaintext_insert_time = time.time() - start
print(f"  明文插入: {plaintext_insert_time:.2f}s ({n_vectors/plaintext_insert_time:.0f} 向量/秒)")

# 加密
encrypted_client = EncryptedMilvusClient(
    uri="./benchmark_encrypted.db",
    config=DCPEConfig(dimension=dimension)
)
encrypted_client.create_collection(collection_name="benchmark", dimension=dimension)

start = time.time()
encrypted_client.insert(collection_name="benchmark", data=plaintext_data)
encrypted_insert_time = time.time() - start
print(f"  加密插入: {encrypted_insert_time:.2f}s ({n_vectors/encrypted_insert_time:.0f} 向量/秒)")
print(f"  插入开销: {(encrypted_insert_time-plaintext_insert_time)/plaintext_insert_time*100:.1f}%")

# 搜索测试
print("\n[3] 搜索性能测试 (100次)...")

# 明文搜索
times = []
for _ in range(100):
    start = time.time()
    plaintext_client.search(collection_name="benchmark", data=[test_query], limit=10)
    times.append(time.time() - start)
plaintext_search = np.mean(times) * 1000
print(f"  明文搜索: {plaintext_search:.2f}ms/次")

# 加密搜索
times = []
for _ in range(100):
    start = time.time()
    encrypted_client.search(collection_name="benchmark", data=[test_query], limit=10)
    times.append(time.time() - start)
encrypted_search = np.mean(times) * 1000
print(f"  加密搜索: {encrypted_search:.2f}ms/次")
print(f"  搜索开销: {(encrypted_search-plaintext_search)/plaintext_search*100:.1f}%")

# 清理
print("\n[4] 清理...")
plaintext_client.drop_collection("benchmark")
encrypted_client.drop_collection("benchmark")
plaintext_client.close()
encrypted_client.close()

import os
for f in ["./benchmark_plaintext.db", "./benchmark_encrypted.db"]:
    if os.path.exists(f):
        os.remove(f)

print("\n" + "=" * 70)
print("大规模测试完成!")
print("=" * 70)
