#!/usr/bin/env python3
"""
DCPE加密Milvus客户端 - 基本功能测试
"""

import os
import sys

# 添加项目路径
sys.path.insert(0, "/root/encrypted_milvus")

# 先导入pymilvus（这样会读取环境变量）
import pymilvus

# 再设置环境变量（用于测试）
os.environ["MILVUS_URI"] = "http://localhost:19530"
os.environ["MILVUS_TOKEN"] = ""
os.environ["MILVUS_DB_NAME"] = "default"
os.environ["MILVUS_COLLECTION"] = "test_collection"
os.environ["SAM_KEY_ID"] = "test_key_id_12345678"  # 16字节
os.environ["SAM_KEY_SECRET"] = "test_key_secret_12345678901234567890"  # 30字节

from encrypted_milvus import EncryptedMilvusClient
import numpy as np

def test_basic_functionality():
    """测试基本功能"""
    print("=" * 60)
    print("DCPE加密Milvus客户端 - 基本功能测试")
    print("=" * 60)
    
    try:
        # 1. 创建客户端（使用本地文件模式）
        print("\n[1] 创建加密客户端...")
        client = EncryptedMilvusClient(
            collection_name="test_collection",
            uri="test_milvus.db"  # 本地文件模式
        )
        print("✓ 客户端创建成功")
        
        # 2. 创建collection
        print("\n[2] 创建collection...")
        dimension = 10  # 使用小维度便于测试
        client.create_collection(dimension=dimension)
        print(f"✓ Collection创建成功 (维度: {dimension})")
        
        # 3. 准备测试数据
        print("\n[3] 准备测试数据...")
        documents = [
            "人工智能是未来的关键技术",
            "机器学习是AI的重要分支",
            "深度学习在图像识别中表现优异",
            "自然语言处理让计算机理解人类语言",
            "向量数据库支持高效的相似度搜索"
        ]
        
        # 生成随机向量
        embeddings = np.random.rand(5, dimension).tolist()
        print(f"✓ 生成{len(documents)}条测试数据")
        print(f"  - 文档数量: {len(documents)}")
        print(f"  - 向量维度: {len(embeddings[0])}")
        
        # 4. 插入加密数据
        print("\n[4] 插入加密数据...")
        result = client.insert(
            documents=documents,
            embeddings=embeddings
        )
        print(f"✓ 数据插入成功")
        print(f"  - 插入数量: {result.get('insert_count', 'N/A')}")
        
        # 5. 验证collection状态
        print("\n[5] 验证collection状态...")
        has_collection = client.has_collection()
        print(f"✓ Collection存在: {has_collection}")
        
        stats = client.get_collection_stats()
        print(f"✓ Collection统计: {stats}")
        
        # 6. 查询测试
        print("\n[6] 查询测试...")
        query_embedding = np.random.rand(dimension).tolist()
        results = client.search(
            query_embeddings=[query_embedding],
            limit=3
        )
        print(f"✓ 搜索成功，返回{len(results[0])}条结果")
        
        for i, res in enumerate(results[0]):
            print(f"  结果{i+1}:")
            print(f"    - ID: {res['id']}")
            print(f"    - 距离: {res['distance']:.4f}")
            print(f"    - 内容: {res['entity']['content'][:50]}...")
        
        # 7. 关闭连接
        print("\n[7] 关闭连接...")
        client.close()
        print("✓ 连接已关闭")
        
        print("\n" + "=" * 60)
        print("所有测试通过！✓")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_encryption_transparency():
    """测试加密透明性"""
    print("\n" + "=" * 60)
    print("加密透明性测试")
    print("=" * 60)
    
    try:
        from encrypted_milvus.encryption.vector_encryptor import VectorEncryptor
        from encrypted_milvus.encryption.content_encryptor import ContentEncryptor
        
        # 测试向量加密
        print("\n[1] 测试向量加密...")
        encryptor = VectorEncryptor()
        original_vectors = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        encrypted = encryptor.encrypt(original_vectors)
        print(f"✓ 向量加密成功")
        print(f"  - 原始向量: {original_vectors[0]}")
        print(f"  - 加密向量: {encrypted[0]}")
        
        # 测试内容加密
        print("\n[2] 测试内容加密...")
        content_encryptor = ContentEncryptor()
        original_contents = ["测试文档1", "测试文档2"]
        encrypted_contents = content_encryptor.encrypt(original_contents)
        print(f"✓ 内容加密成功")
        print(f"  - 原始内容: {original_contents[0]}")
        print(f"  - 加密内容: {encrypted_contents[0][:50]}...")
        
        # 测试解密
        print("\n[3] 测试解密...")
        decrypted_contents = content_encryptor.decrypt(encrypted_contents)
        print(f"✓ 内容解密成功")
        print(f"  - 解密内容: {decrypted_contents[0]}")
        
        print("\n" + "=" * 60)
        print("加密透明性测试通过！✓")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    # 运行基本功能测试
    success1 = test_basic_functionality()
    
    # 运行加密透明性测试
    success2 = test_encryption_transparency()
    
    # 汇总结果
    print("\n" + "=" * 60)
    print("测试汇总")
    print("=" * 60)
    print(f"基本功能测试: {'通过 ✓' if success1 else '失败 ✗'}")
    print(f"加密透明性测试: {'通过 ✓' if success2 else '失败 ✗'}")
    
    sys.exit(0 if (success1 and success2) else 1)
