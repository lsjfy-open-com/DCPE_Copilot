#!/usr/bin/env python3
"""详细测试rai_sam功能"""
import os
import sys

# 设置密钥
os.environ["SAM_KEY_ID"] = "LD_ID_123456"
os.environ["SAM_KEY_SECRET"] = "LD_Secret_0123456789"

print("=" * 60)
print("rai_sam详细功能测试")
print("=" * 60)

# 1. 测试向量加密
print("\n[1] 测试向量加密:")
try:
    from rai_sam.engine.packager.vector import SamVectorPackager
    vector_packager = SamVectorPackager()
    print("    SamVectorPackager初始化: OK")
    
    test_vector = [0.1] * 1024
    enc_vectors = vector_packager.SamPkgEncryptVectors(
        os.getenv("SAM_KEY_ID"),
        os.getenv("SAM_KEY_SECRET"),
        [test_vector]
    )
    print(f"    向量加密: OK (原始: {len(test_vector)}, 加密后: {len(enc_vectors[0])})")
except Exception as e:
    print(f"    向量加密: FAIL - {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()

# 2. 测试文本加密
print("\n[2] 测试文本加密:")
try:
    from rai_sam.engine.packager.content import SamContentPackager
    content_packager = SamContentPackager()
    print("    SamContentPackager初始化: OK")
    
    test_text = ["测试文档内容"]
    enc_contents = content_packager.SamPkgEncryptContents(
        os.getenv("SAM_KEY_ID"),
        os.getenv("SAM_KEY_SECRET"),
        test_text
    )
    print(f"    文本加密: OK (原始: {len(test_text[0])}, 加密后: {len(enc_contents[0])})")
except Exception as e:
    print(f"    文本加密: FAIL - {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()

# 3. 测试解密
print("\n[3] 测试解密:")
try:
    from rai_sam.engine.client.content import SamContentClient
    client = SamContentClient()
    print("    SamContentClient初始化: OK")
    
    dec_contents = client.SamClientDecryptContents(
        os.getenv("SAM_KEY_ID"),
        os.getenv("SAM_KEY_SECRET"),
        enc_contents
    )
    print(f"    文本解密: OK (解密后: {dec_contents[0][:30]}...)")
    
    # 验证解密结果
    if dec_contents[0] == test_text[0]:
        print("    验证: PASS (解密内容与原文一致)")
    else:
        print("    验证: FAIL (解密内容与原文不一致)")
except Exception as e:
    print(f"    解密: FAIL - {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()

# 4. 测试Milvus Lite
print("\n[4] 测试Milvus Lite:")
try:
    from pymilvus import MilvusClient
    import os
    
    db_path = "/root/test_milvus.db"
    if os.path.exists(db_path):
        os.remove(db_path)
    
    client = MilvusClient(db_path)
    print("    MilvusClient连接: OK")
    
    # 创建测试collection
    collection_name = "test_collection"
    if client.has_collection(collection_name):
        client.drop_collection(collection_name)
    
    client.create_collection(collection_name=collection_name, dimension=1024)
    print(f"    创建collection: OK ({collection_name})")
    
    # 插入测试数据
    test_data = [{
        "id": 0,
        "vector": [0.1] * 1024,
        "content": "测试内容"
    }]
    client.insert(collection_name=collection_name, data=test_data)
    print("    插入数据: OK")
    
    # 搜索测试
    results = client.search(
        collection_name=collection_name,
        data=[[0.1] * 1024],
        limit=1
    )
    print(f"    向量搜索: OK (找到 {len(results[0])} 条结果)")
    
    # 清理
    client.drop_collection(collection_name)
    os.remove(db_path)
    print("    清理测试数据: OK")
    
except Exception as e:
    print(f"    Milvus Lite测试: FAIL - {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("测试完成")
print("=" * 60)
