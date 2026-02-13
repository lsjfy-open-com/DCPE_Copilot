#!/usr/bin/env python3
"""
简单测试：验证DCPE加密基本功能
"""

import sys
import os
# sys.path.insert(0, '/root/encrypted_milvus')

from encrypted_milvus import EncryptedMilvusClient, DCPEConfig
from encrypted_milvus.dcpe import DCPEEncryptor, DCPEDecryptor, ContentEncryptor
import numpy as np

def test_basic_functionality():
    """测试基本功能"""
    print("=== DCPE加密基本功能测试 ===")

    # 1. 测试DCPE配置
    print("\n1. 测试DCPE配置...")
    config = DCPEConfig(dimension=4096, scale=1000.0, beta=0.99)
    print(f"   配置: dimension={config.dimension}, scale={config.scale}, beta={config.beta}")

    # 2. 测试向量加密/解密
    print("\n2. 测试向量加密/解密...")
    encryptor = DCPEEncryptor(
        key_id="test_key_id",
        key_secret="test_key_secret_123456",
        scale=config.scale,
        beta=config.beta,
        dimension=config.dimension
    )
    
    decryptor = DCPEDecryptor(
        key_id="test_key_id",
        key_secret="test_key_secret_123456",
        scale=config.scale,
        beta=config.beta,
        dimension=config.dimension
    )

    # 生成测试向量
    test_vector = np.random.randn(4096).tolist()
    print(f"   原始向量长度: {len(test_vector)}")

    # 加密
    encrypted = encryptor.encrypt_vector(test_vector)
    print(f"   加密向量长度: {len(encrypted)}")

    # 解密
    decrypted = decryptor.decrypt_vectors([encrypted])[0]
    print(f"   解密向量长度: {len(decrypted)}")

    # 验证相似性
    similarity = np.dot(test_vector, decrypted) / (np.linalg.norm(test_vector) * np.linalg.norm(decrypted))
    print(f"   向量相似度: {similarity:.4f}")
    # 3. 测试内容加密/解密
    print("\n3. 测试内容加密/解密...")
    content_encryptor = ContentEncryptor("test_key_id", "test_key_secret_123456")

    test_text = "这是一个测试文本，用于验证AES-CTR-256加密功能。"
    print(f"   原始文本: {test_text}")

    # 加密
    encrypted_text = content_encryptor.encrypt_contents([test_text])[0]
    print(f"   加密文本长度: {len(encrypted_text)}")

    # 解密
    decrypted_text = content_encryptor.decrypt_contents([encrypted_text])[0]
    print(f"   解密文本: {decrypted_text}")

    # 验证准确性
    if test_text == decrypted_text:
        print("   ✅ 内容加密/解密测试通过")
    else:
        print("   ❌ 内容加密/解密测试失败")

    # 4. 测试Milvus客户端
    print("\n4. 测试Milvus客户端...")
    try:
        client = EncryptedMilvusClient(
            uri="./test_basic.db",
            config=config,
            key_id="test_key_id",
            key_secret="test_key_secret_123456"
        )

        # 创建collection
        client.create_collection("test_collection", dimension=4096)
        print("   ✅ Collection创建成功")

        # 插入数据
        test_data = [
            {
                "id": 1,
                "title": "测试文档1",
                "content": "这是第一个测试文档",
                "vector": test_vector
            }
        ]
        client.insert("test_collection", test_data)
        print("   ✅ 数据插入成功")

        # 搜索
        results = client.search("test_collection", [test_vector], limit=1)
        if results and len(results[0]) > 0:
            print("   ✅ 搜索功能正常")
        else:
            print("   ❌ 搜索功能异常")

        # 测试Query
        print("\n   测试Query方法...")
        query_res = client.query("test_collection", filter="id == 1", output_fields=["content"])
        if query_res and query_res[0]["content"] == "这是第一个测试文档":
            print("   ✅ Query功能正常 (自动解密)")
        else:
            print(f"   ❌ Query功能异常: {query_res}")

        # 测试Get
        print("\n   测试Get方法...")
        get_res = client.get("test_collection", ids=[1], output_fields=["content"])
        if get_res and get_res[0]["content"] == "这是第一个测试文档":
            print("   ✅ Get功能正常 (自动解密)")
        else:
            print(f"   ❌ Get功能异常: {get_res}")

        client.close()

    except Exception as e:
        print(f"   ❌ Milvus客户端测试失败: {e}")

    print("\n=== 测试完成 ===")

if __name__ == "__main__":
    test_basic_functionality()