#!/usr/bin/env python3
"""测试DCPE + Milvus集成"""
import os
import sys

# 设置密钥
os.environ["SAM_KEY_ID"] = "LD_ID_123456"
os.environ["SAM_KEY_SECRET"] = "LD_Secret_0123456789"

print("=" * 70)
print("DCPE + Milvus集成测试")
print("=" * 70)

# 1. 导入模块
print("\n[1] 导入模块:")
try:
    from dcpe import DCPEEncryptor, ContentEncryptor
    print("    DCPE模块: OK")
except ImportError as e:
    print(f"    DCPE模块: FAIL - {e}")
    sys.exit(1)

try:
    from pymilvus import MilvusClient
    print("    MilvusClient: OK")
except ImportError as e:
    print(f"    MilvusClient: FAIL - {e}")
    sys.exit(1)

# 2. 创建加密器
print("\n[2] 创建加密器:")
dcpe = DCPEEncryptor(
    os.getenv("SAM_KEY_ID"),
    os.getenv("SAM_KEY_SECRET"),
    scale=1000.0,
    beta=0.99,
    dimension=1024,
    enable_rotation=False
)
print("    DCPEEncryptor: OK")

content_enc = ContentEncryptor(
    os.getenv("SAM_KEY_ID"),
    os.getenv("SAM_KEY_SECRET")
)
print("    ContentEncryptor: OK")

# 3. 准备测试数据
print("\n[3] 准备测试数据:")
from sentence_transformers import SentenceTransformer

print("    加载嵌入模型...")
model = SentenceTransformer('BAAI/bge-large-zh-v1.5')
print("    嵌入模型: OK")

test_documents = [
    "大模型安全建设的指导思想是以人为本",
    "数据安全是AI系统的核心要素",
    "隐私保护需要端到端的加密方案",
    "向量检索技术在知识库中广泛应用",
    "加密技术可以有效防止数据泄露"
]

print(f"    文档数: {len(test_documents)}")
print("    生成向量...")
embeddings = model.encode(test_documents)
print(f"    向量维度: {embeddings.shape}")

# 4. 加密数据
print("\n[4] 加密数据:")
enc_embeddings = dcpe.encrypt_vectors(embeddings.tolist())
print(f"    加密向量数: {len(enc_embeddings)}")

enc_contents = content_enc.encrypt_contents(test_documents)
print(f"    加密内容数: {len(enc_contents)}")

# 5. 存储到Milvus
print("\n[5] 存储到Milvus:")
db_path = "/root/dcpe_milvus_test.db"
if os.path.exists(db_path):
    os.remove(db_path)

client = MilvusClient(db_path)
print(f"    连接Milvus: OK (db: {db_path})")

collection_name = "dcpe_test_collection"
if client.has_collection(collection_name):
    client.drop_collection(collection_name)

client.create_collection(collection_name=collection_name, dimension=1024)
print(f"    创建Collection: OK ({collection_name})")

# 插入加密数据
data = []
for i in range(len(enc_embeddings)):
    data.append({
        "id": i,
        "vector": enc_embeddings[i],
        "content": enc_contents[i],
        "metadata": f"doc_{i}",
        "key_id": os.getenv("SAM_KEY_ID")
    })

client.insert(collection_name=collection_name, data=data)
print(f"    插入数据: OK ({len(data)} 条)")

# 6. 密态检索测试
print("\n[6] 密态检索测试:")
query = "AI安全的重要原则是什么？"
print(f"    查询: {query}")

# 向量化并加密查询
query_embedding = model.encode([query])
enc_query = dcpe.encrypt_vectors(query_embedding.tolist())[0]
print(f"    查询向量加密: OK")

# 密态检索
search_results = client.search(
    collection_name=collection_name,
    data=[enc_query],
    limit=3,
    output_fields=["content", "metadata"]
)

print(f"    检索结果: {len(search_results[0])} 条")
for i, res in enumerate(search_results[0]):
    print(f"      [{i+1}] ID: {res['id']}, Distance: {res['distance']:.4f}")

# 7. 解密验证
print("\n[7] 解密验证:")
retrieved_contents = [res["entity"]["content"] for res in search_results[0]]
decrypted_contents = content_enc.decrypt_contents(retrieved_contents)

print("    检索到的文档:")
for i, doc in enumerate(decrypted_contents):
    print(f"      [{i+1}] {doc}")

# 8. 清理
print("\n[8] 清理:")
client.drop_collection(collection_name)
os.remove(db_path)
print("    清理完成")

print("\n" + "=" * 70)
print("DCPE + Milvus集成测试完成!")
print("=" * 70)
