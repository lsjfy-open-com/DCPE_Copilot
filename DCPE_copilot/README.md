# Encrypted Milvus - 透明加密的向量数据库客户端

基于DCPE（Distance-Comparison-Preserving Encryption）算法的安全向量检索方案。

## 📋 目录

- [特性](#特性)
- [架构设计](#架构设计)
- [安装](#安装)
- [快速开始](#快速开始)
- [配置选项](#配置选项)
- [API参考](#api参考)
- [性能对比](#性能对比)
- [安全性说明](#安全性说明)
- [FAQ](#faq)

## ✨ 特性

- **透明加密**: 插入时自动加密向量和内容，检索时自动解密
- **密态检索**: 数据库只存储和检索密文，无需密钥
- **API兼容**: 与原生MilvusClient API保持一致
- **低开销**: 加密/解密开销可控
- **可配置**: 支持自定义维度、缩放因子等参数

## 🏗️ 架构设计

```
安全边界划分：
┌─────────────────────────────────────────────────────────────┐
│  客户端（可信域）                                            │
│  • 加密查询向量                                              │
│  • 解密检索结果                                              │
│  ✓ 需要密钥                                                  │
└──────────────────────────┬──────────────────────────────────┘
                           │ 加密查询向量
                           ▼
┌─────────────────────────────────────────────────────────────┐
│  Milvus数据库（不可信域）                                    │
│  • 存储密态向量                                              │
│  • 执行密态检索                                              │
│  ✗ 不需要密钥                                                │
└─────────────────────────────────────────────────────────────┘
```

### 加密算法

| 数据类型 | 算法 | 说明 |
|---------|------|------|
| 向量 | DCPE (Scale-And-Perturb) | 保序加密，保持相似度 |
| 文本 | AES-CTR-256 | 精确加密，支持解密 |

## 📦 安装

```bash
pip install encrypted-milvus
```

依赖：
- pymilvus >= 2.5.0
- numpy >= 1.20.0
- cryptography >= 3.0.0

## 🚀 快速开始

### 1. 基本使用

```python
import os
import numpy as np
from encrypted_milvus import EncryptedMilvusClient, DCPEConfig

# 设置密钥
os.environ["DCPE_KEY_ID"] = "your_key_id"
os.environ["DCPE_KEY_SECRET"] = "your_key_secret"

# 创建客户端（使用默认配置）
client = EncryptedMilvusClient(uri="./demo.db")

# 或使用自定义配置
config = DCPEConfig(
    dimension=4096,      # 向量维度（默认4096）
    scale=1000.0,        # DCPE缩放因子
    beta=0.99,           # 扰动参数
    metric_type="COSINE" # 距离度量
)
client = EncryptedMilvusClient(uri="./demo.db", config=config)

# 创建Collection
client.create_collection()

# 插入数据（自动加密）
test_data = [
    {"id": 1, "vector": np.random.randn(4096).tolist(), "content": "测试文档1"},
    {"id": 2, "vector": np.random.randn(4096).tolist(), "content": "测试文档2"},
    {"id": 3, "vector": np.random.randn(4096).tolist(), "content": "测试文档3"},
]
client.insert(data=test_data)

# 检索（自动加解密）
query = np.random.randn(4096).tolist()
results = client.search(data=[query], limit=3, output_fields=["content"])

# 处理结果
for res in results[0]:
    print(f"ID: {res['id']}, Distance: {res['distance']:.4f}")
    print(f"Content: {res['entity']['content']}")

# 关闭连接
client.close()
```

### 2. 环境变量配置

```bash
# 密钥配置
export DCPE_KEY_ID="your_key_id"
export DCPE_KEY_SECRET="your_key_secret"

# Collection配置
export DCPE_COLLECTION="your_collection"
export DCPE_DIMENSION="4096"

# 可选配置
export DCPE_SCALE="1000.0"
export DCPE_BETA="0.99"
export DCPE_METRIC_TYPE="COSINE"
export DCPE_ENABLE_ROTATION="false"
```

```python
# 使用环境变量配置
client = EncryptedMilvusClient(uri="./demo.db")
```

## ⚙️ 配置选项

### DCPEConfig 参数

| 参数 | 默认值 | 说明 |
|-----|--------|------|
| `dimension` | 4096 | 向量维度，支持BGE, M3等主流模型 |
| `scale` | 1000.0 | DCPE缩放因子，影响加密后数值范围 |
| `beta` | 0.99 | 扰动参数，接近1表示小扰动，保持相似度 |
| `enable_rotation` | False | 是否启用旋转矩阵（增加安全性） |
| `metric_type` | COSINE | 距离度量：COSINE, L2, IP |

### 维度选择建议

| 嵌入模型 | 推荐维度 |
|---------|---------|
| BGE-large | 1024 |
| BGE-m3 | 1024 |
| M3E | 1024 |
| BAAI/bge-large-zh-v1.5 | 1024 |
| 通用大模型 | 4096 |

## 📚 API参考

### EncryptedMilvusClient

#### 初始化

```python
client = EncryptedMilvusClient(
    uri="./demo.db",           # Milvus连接URI
    token=None,                # 认证令牌
    db_name="default",         # 数据库名称
    collection_name=None,      # 默认Collection名称
    config=None,               # DCPEConfig配置
    key_id=None,               # 密钥ID
    key_secret=None            # 密钥秘密
)
```

#### Collection操作

```python
# 创建Collection
client.create_collection(
    collection_name="my_collection",
    dimension=4096,
    metric_type="COSINE"
)

# 检查Collection是否存在
client.has_collection("my_collection")

# 删除Collection
client.drop_collection("my_collection")

# 列出所有Collection
client.list_collections()
```

#### 数据操作

```python
# 插入数据（自动加密）
client.insert(
    collection_name="my_collection",
    data=[
        {"id": 1, "vector": [...], "content": "文档内容"},
        {"id": 2, "vector": [...], "content": "文档内容2"}
    ]
)

# 检索（自动加解密）
results = client.search(
    collection_name="my_collection",
    data=[query_vector],        # 或 query_vector=单个向量
    limit=10,
    output_fields=["content", "metadata"],
    decrypted_fields=["content"]  # 指定需要解密的字段
)

# 获取数据
data = client.get(
    collection_name="my_collection",
    ids=[1, 2, 3],
    decrypted_fields=["content"]
)

# 删除数据
client.delete(collection_name="my_collection", ids=[1, 2])

# 刷新数据
client.flush(collection_name="my_collection")
```

#### 密态检索（不解密）

```python
# 如果不想在客户端解密，可以使用search_raw
# 直接返回数据库检索结果（密文）
results = client.search_raw(
    collection_name="my_collection",
    data=[encrypted_query_vector],  # 假设已加密的向量
    limit=10
)
```

## 📊 性能对比

使用`PerformanceComparator`进行性能测试：

```python
from encrypted_milvus import PerformanceComparator

# 创建对比工具（测试1000个4096维向量）
comparator = PerformanceComparator(dimension=4096, n_vectors=1000)

# 运行完整对比
results = comparator.run_full_comparison()

# 输出:
# 插入开销: XX.X%
# 搜索开销: XX.X%
```

### 预期性能

| 操作 | 开销 | 说明 |
|-----|------|------|
| 插入 | ~20-50% | 主要来自加密计算 |
| 搜索 | ~10-30% | 主要来自查询加密 |
| 加密1000个向量 | ~70ms | ~14,000 向量/秒 |

## 🔒 安全性说明

### DCPE算法安全性

DCPE（Distance-Comparison-Preserving Encryption）基于论文：
- **论文**: "Approximate Distance-Comparison-Preserving Symmetric Encryption"
- **作者**: Georg Fuchsbauer, Riddhi Ghosal, Nathan Hauke, Adam O'Neill
- **链接**: https://eprint.iacr.org/2021/1666

### 安全特性

1. **向量加密**: 使用Scale-And-Perturb算法
   - 缩放保持距离关系
   - 扰动提供安全性

2. **内容加密**: 使用AES-CTR-256
   - 精确加密，可解密
   - 支持密态存储

3. **密钥派生**: 使用SHA-256
   - 从密钥ID和秘密派生加密密钥
   - 支持密钥轮换

### 安全限制

- DCPE是近似加密，不是完美加密
- 攻击者可能通过统计分析获取部分信息
- 建议结合访问控制和网络隔离

## ❓ FAQ

### Q: 为什么选择4096作为默认维度？

A: 4096是当前主流大模型嵌入向量的标准维度（如GPT, Qwen等生成的embedding），与BGE-large等中文模型也兼容。

### Q: 如何选择beta参数？

A: beta控制扰动强度：
- `beta ≈ 0.99`: 小扰动，相似度保持好，安全性较低
- `beta ≈ 0.95`: 中等扰动，平衡安全性和准确性
- `beta ≈ 0.87`: 大扰动，安全性高，可能影响准确性

建议从0.99开始，根据实际效果调整。

### Q: 能否支持多密钥？

A: 当前版本支持单个密钥。如需多密钥：
- 创建多个EncryptedMilvusClient实例
- 或在应用层管理密钥映射

### Q: 如何进行密钥轮换？

A: 密钥轮换需要：
1. 解密所有现有数据
2. 使用新密钥重新加密
3. 更新存储的key_id

## 📄 许可证

MIT License

## 🤝 贡献

欢迎提交Issue和Pull Request！
