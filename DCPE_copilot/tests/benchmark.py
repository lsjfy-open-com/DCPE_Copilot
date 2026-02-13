#!/usr/bin/env python3
"""
DCPE Benchmark: 明文 vs 密文 性能与精度对比测试

功能：
1. 生成/加载真实感测试数据集
2. 分别构建明文和密文索引
3. 执行多次查询测试
4. 计算并对比：
   - 检索精度 (Recall@K)
   - 检索延迟 (Latency)
   - 存储开销 (Storage)
5. 输出详细对比报告

使用：
    python benchmark.py --dimension 4096 --n-docs 1000 --n-queries 50
"""

import os
import sys
import time
import json
import random
import numpy as np
import argparse
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from tqdm import tqdm

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from encrypted_milvus import (
    EncryptedMilvusClient, 
    DCPEConfig, 
    VectorEncryptor, 
    ContentEncryptor
)
from pymilvus import MilvusClient

# 模拟真实文档数据
SAMPLE_TEXTS = [
    "人工智能（Artificial Intelligence），英文缩写为AI。它是研究、开发用于模拟、延伸和扩展人的智能的理论、方法、技术及应用系统的一门新的技术科学。",
    "机器学习是一门多领域交叉学科，涉及概率论、统计学、逼近论、凸分析、算法复杂度理论等多门学科。专门研究计算机怎样模拟或实现人类的学习行为，以获取新的知识或技能。",
    "深度学习是机器学习领域中一个新的研究方向，它被引入机器学习使其更接近于最初的目标——人工智能。",
    "自然语言处理是计算机科学领域与人工智能领域中的一个重要方向。它研究能实现人与计算机之间用自然语言进行有效通信的各种理论和方法。",
    "计算机视觉是一门研究如何使机器“看”的科学，更进一步的说，就是指用摄影机和电脑代替人眼对目标进行识别、跟踪和测量等机器视觉，并进一步做图形处理，使电脑处理成为更适合人眼观察或传送给仪器检测的图像。",
    "大数据（Big Data），IT行业术语，是指无法在一定时间范围内用常规软件工具进行捕捉、管理和处理的数据集合。",
    "云计算（cloud computing）是分布式计算的一种，指的是通过网络“云”将巨大的数据计算处理程序分解成无数个小程序，然后，通过多部服务器组成的系统进行处理和分析这些小程序得到结果并返回给用户。",
    "区块链是分布式数据存储、点对点传输、共识机制、加密算法等计算机技术的新型应用模式。",
    "物联网（Internet of Things，简称IoT）是指通过各种信息传感器、射频识别技术、全球定位系统、红外感应器、激光扫描器等各种装置与技术。",
    "5G网络是第五代移动通信网络，其峰值理论传输速度可达每秒数十Gb，比4G网络的传输速度快数百倍。"
]

@dataclass
class BenchmarkResult:
    mode: str  # "Plain" or "Encrypted"
    build_time: float
    search_latency_avg: float
    search_latency_p95: float
    search_latency_p99: float
    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    storage_size: int  # Estimated

class BenchmarkRunner:
    def __init__(self, uri: str, dimension: int = 4096, n_docs: int = 1000, n_queries: int = 50):
        self.uri = uri
        self.dimension = dimension
        self.n_docs = n_docs
        self.n_queries = n_queries
        self.vectors = []
        self.queries = []
        self.ground_truth = []  # List of sets of IDs
        
        # 配置
        self.plain_collection = "benchmark_plain"
        self.enc_collection = "benchmark_encrypted"
        
        # 初始化数据
        self._prepare_data()
        
    def _prepare_data(self):
        """准备测试数据和Ground Truth"""
        print(f"正在生成 {self.n_docs} 条测试数据 (dim={self.dimension})...")
        
        # 生成随机向量作为文档向量 (模拟Embedding)
        # 使用正态分布模拟真实Embedding分布
        self.vectors = np.random.randn(self.n_docs, self.dimension).astype(np.float32)
        # 归一化
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        self.vectors = self.vectors / norms
        
        # 生成查询向量
        print(f"正在生成 {self.n_queries} 条查询向量...")
        self.queries = np.random.randn(self.n_queries, self.dimension).astype(np.float32)
        q_norms = np.linalg.norm(self.queries, axis=1, keepdims=True)
        self.queries = self.queries / q_norms
        
        # 计算Ground Truth (使用暴力搜索)
        print("正在计算 Ground Truth (暴力搜索)...")
        for i in tqdm(range(self.n_queries)):
            query = self.queries[i]
            # 计算余弦相似度 (因为已经归一化，所以即点积)
            scores = np.dot(self.vectors, query)
            # 获取Top-K索引
            top_k_indices = np.argsort(scores)[::-1][:100] # 保存Top 100用于计算Recall
            self.ground_truth.append(top_k_indices)
            
    def run_plain_benchmark(self) -> BenchmarkResult:
        """运行明文基准测试"""
        print("\n=== 运行明文基准测试 ===")
        client = MilvusClient(uri=self.uri)
        
        # 清理旧数据
        if client.has_collection(self.plain_collection):
            client.drop_collection(self.plain_collection)
            
        # 创建Collection
        client.create_collection(
            collection_name=self.plain_collection,
            dimension=self.dimension,
            metric_type="COSINE"
        )
        
        # 插入数据
        data = []
        for i in range(self.n_docs):
            data.append({
                "id": i,
                "vector": self.vectors[i],
                "content": SAMPLE_TEXTS[i % len(SAMPLE_TEXTS)]
            })
            
        start_time = time.time()
        client.insert(self.plain_collection, data)
        build_time = time.time() - start_time
        print(f"明文构建时间: {build_time:.4f}s")
        
        # 搜索测试
        latencies = []
        recalls_1 = []
        recalls_5 = []
        recalls_10 = []
        
        print("执行明文搜索...")
        for i in tqdm(range(self.n_queries)):
            start_q = time.time()
            res = client.search(
                collection_name=self.plain_collection,
                data=[self.queries[i]],
                limit=10,
                output_fields=["id"]
            )
            latencies.append((time.time() - start_q) * 1000) # ms
            
            # 计算Recall
            retrieved_ids = [r['id'] for r in res[0]]
            gt = self.ground_truth[i]
            
            recalls_1.append(1 if gt[0] in retrieved_ids[:1] else 0)
            recalls_5.append(len(set(retrieved_ids[:5]) & set(gt[:5])) / 5)
            recalls_10.append(len(set(retrieved_ids[:10]) & set(gt[:10])) / 10)
            
        client.close()
        
        return BenchmarkResult(
            mode="Plain",
            build_time=build_time,
            search_latency_avg=np.mean(latencies),
            search_latency_p95=np.percentile(latencies, 95),
            search_latency_p99=np.percentile(latencies, 99),
            recall_at_1=np.mean(recalls_1),
            recall_at_5=np.mean(recalls_5),
            recall_at_10=np.mean(recalls_10),
            storage_size=0 # TODO: estimate
        )

    def run_encrypted_benchmark(self) -> BenchmarkResult:
        """运行密文基准测试"""
        print("\n=== 运行密文基准测试 ===")
        
        config = DCPEConfig(dimension=self.dimension, scale=100000.0, beta=0.9999)
        client = EncryptedMilvusClient(
            uri=self.uri,
            config=config,
            key_id="bench_key",
            key_secret="bench_secret_123456"
        )
        
        # 清理旧数据
        if client.client.has_collection(self.enc_collection):
            client.client.drop_collection(self.enc_collection)
            
        # 创建Collection
        client.create_collection(
            collection_name=self.enc_collection,
            dimension=self.dimension
        )
        
        # 插入数据
        data = []
        for i in range(self.n_docs):
            data.append({
                "id": i,
                "vector": self.vectors[i], # Client会自动加密
                "content": SAMPLE_TEXTS[i % len(SAMPLE_TEXTS)] # Client会自动加密
            })
            
        start_time = time.time()
        client.insert(self.enc_collection, data)
        build_time = time.time() - start_time
        print(f"密文构建时间: {build_time:.4f}s")
        
        # 搜索测试
        latencies = []
        recalls_1 = []
        recalls_5 = []
        recalls_10 = []
        
        print("执行密文搜索...")
        for i in tqdm(range(self.n_queries)):
            start_q = time.time()
            # Client会自动加密查询向量并解密结果
            res = client.search(
                collection_name=self.enc_collection,
                data=[self.queries[i]],
                limit=10,
                output_fields=["id"]
            )
            latencies.append((time.time() - start_q) * 1000) # ms
            
            # 计算Recall
            retrieved_ids = [r['id'] for r in res[0]]
            gt = self.ground_truth[i]
            
            recalls_1.append(1 if gt[0] in retrieved_ids[:1] else 0)
            recalls_5.append(len(set(retrieved_ids[:5]) & set(gt[:5])) / 5)
            recalls_10.append(len(set(retrieved_ids[:10]) & set(gt[:10])) / 10)
            
        client.close()
        
        return BenchmarkResult(
            mode="Encrypted",
            build_time=build_time,
            search_latency_avg=np.mean(latencies),
            search_latency_p95=np.percentile(latencies, 95),
            search_latency_p99=np.percentile(latencies, 99),
            recall_at_1=np.mean(recalls_1),
            recall_at_5=np.mean(recalls_5),
            recall_at_10=np.mean(recalls_10),
            storage_size=0
        )

def print_report(plain: BenchmarkResult, enc: BenchmarkResult):
    """打印对比报告"""
    print("\n" + "="*60)
    print(f"{'Metric':<25} | {'Plain':<15} | {'Encrypted':<15} | {'Diff':<10}")
    print("-" * 75)
    
    # 构建时间
    diff_build = (enc.build_time - plain.build_time) / plain.build_time * 100
    print(f"{'Build Time (s)':<25} | {plain.build_time:<15.4f} | {enc.build_time:<15.4f} | {diff_build:+.1f}%")
    
    # 延迟
    diff_lat = (enc.search_latency_avg - plain.search_latency_avg) / plain.search_latency_avg * 100
    print(f"{'Avg Latency (ms)':<25} | {plain.search_latency_avg:<15.2f} | {enc.search_latency_avg:<15.2f} | {diff_lat:+.1f}%")
    
    diff_p99 = (enc.search_latency_p99 - plain.search_latency_p99) / plain.search_latency_p99 * 100
    print(f"{'P99 Latency (ms)':<25} | {plain.search_latency_p99:<15.2f} | {enc.search_latency_p99:<15.2f} | {diff_p99:+.1f}%")
    
    # 精度
    diff_r1 = (enc.recall_at_1 - plain.recall_at_1) * 100
    print(f"{'Recall@1':<25} | {plain.recall_at_1:<15.4f} | {enc.recall_at_1:<15.4f} | {diff_r1:+.2f}%")
    
    diff_r10 = (enc.recall_at_10 - plain.recall_at_10) * 100
    print(f"{'Recall@10':<25} | {plain.recall_at_10:<15.4f} | {enc.recall_at_10:<15.4f} | {diff_r10:+.2f}%")
    
    print("="*60)
    print("\n结论:")
    print(f"1. 性能损耗: 检索延迟增加约 {diff_lat:.1f}%")
    print(f"2. 精度影响: Recall@10 变化 {diff_r10:+.2f}%")
    if abs(diff_r10) < 1.0:
        print("   -> 精度损失极小，基本保持一致")
    else:
        print("   -> 存在一定精度损失")

def main():
    parser = argparse.ArgumentParser(description="DCPE Benchmark")
    parser.add_argument("--dimension", type=int, default=4096, help="向量维度")
    parser.add_argument("--n-docs", type=int, default=1000, help="文档数量")
    parser.add_argument("--n-queries", type=int, default=50, help="查询数量")
    parser.add_argument("--uri", type=str, default="./benchmark.db", help="Milvus URI")
    
    args = parser.parse_args()
    
    runner = BenchmarkRunner(
        uri=args.uri,
        dimension=args.dimension,
        n_docs=args.n_docs,
        n_queries=args.n_queries
    )
    
    plain_res = runner.run_plain_benchmark()
    enc_res = runner.run_encrypted_benchmark()
    
    print_report(plain_res, enc_res)
    
    # 清理
    if os.path.exists(args.uri):
        try:
            os.remove(args.uri)
        except:
            pass

if __name__ == "__main__":
    main()
