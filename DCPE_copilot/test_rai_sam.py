#!/usr/bin/env python3
"""测试rai_sam库的基本功能"""
import os
import sys

# 设置密钥
os.environ["SAM_KEY_ID"] = "LD_ID_123456"
os.environ["SAM_KEY_SECRET"] = "LD_Secret_0123456789"

# 测试rai_sam导入
try:
    from rai_sam.engine.packager.vector import SamVectorPackager
    from rai_sam.engine.packager.content import SamContentPackager
    from rai_sam.engine.client.content import SamContentClient
    print("[OK] rai_sam库导入成功")
except ImportError as e:
    print(f"[FAIL] rai_sam导入失败: {e}")
    sys.exit(1)

# 测试向量加密
vector_packager = SamVectorPackager()
test_vector = [0.1] * 1024  # 模拟1024维向量
enc_vectors = vector_packager.SamPkgEncryptVectors(
    os.getenv("SAM_KEY_ID"),
    os.getenv("SAM_KEY_SECRET"),
    [test_vector]
)
print(f"[OK] 向量加密成功: 原始长度={len(test_vector)}, 加密后长度={len(enc_vectors[0])}")

# 测试文本加密
content_packager = SamContentPackager()
test_text = ["测试文档内容"]
enc_contents = content_packager.SamPkgEncryptContents(
    os.getenv("SAM_KEY_ID"),
    os.getenv("SAM_KEY_SECRET"),
    test_text
)
print(f"[OK] 文本加密成功: 原始长度={len(test_text[0])}, 加密后长度={len(enc_contents[0])}")

# 测试解密
client = SamContentClient()
dec_contents = client.SamClientDecryptContents(
    os.getenv("SAM_KEY_ID"),
    os.getenv("SAM_KEY_SECRET"),
    enc_contents
)
print(f"[OK] 文本解密成功: 解密后内容={dec_contents[0][:20]}...")

print("\n所有rai_sam功能测试通过！")
