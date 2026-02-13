"""
DCPE (Distance-Comparison-Preserving Encryption) 实现

基于论文: "Approximate Distance-Comparison-Preserving Symmetric Encryption"
作者: Georg Fuchsbauer, Riddhi Ghosal, Nathan Hauke, Adam O'Neill
论文链接: https://eprint.iacr.org/2021/1666

核心算法: Scale-And-Perturb
- 加密: v' = v * s + p
- s: 缩放因子 (保持距离关系)
- p: 随机扰动 (提供安全性)
"""

import os
import json
import hashlib
import secrets
import numpy as np
from typing import List, Tuple, Optional
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend


class DCPEEncryptor:
    """
    DCPE向量加密器
    
    使用Scale-And-Perturb算法:
    - 缩放(s): 保持向量间的相对距离关系
    - 扰动(p): 添加随机噪声提供安全性
    - 旋转(R): 可选的随机旋转矩阵，进一步增强安全性
    """
    
    def __init__(self, key_id: str, key_secret: str, 
                 scale: float = 1000.0,   # 缩放因子（增大以保持数值范围）
                 beta: float = 0.99,      # 扰动参数（接近1表示小扰动）
                 dimension: int = 1024,
                 enable_rotation: bool = False):  # 默认关闭旋转以保持相似度
        """
        初始化DCPE加密器
        
        Args:
            key_id: 密钥标识 (用于派生加密密钥)
            key_secret: 密钥秘密
            scale: 缩放因子
            beta: 扰动强度参数 (接近1表示小扰动)
            dimension: 向量维度
            enable_rotation: 是否启用旋转矩阵
        """
        self.key_id = key_id
        self.scale = scale
        self.beta = beta
        self.dimension = dimension
        self.enable_rotation = enable_rotation
        
        # 从密钥派生加密材料
        key_material = self._derive_keys(key_id, key_secret)
        self.encryption_key = key_material['encryption_key']  # AES密钥
        self.seed = key_material['seed']  # 随机种子
        
        # 初始化随机数生成器
        self.rng = np.random.RandomState(self.seed)
        
        # 生成缩放因子（每个维度可能有不同的缩放）
        self.scales = self._generate_scales()
        
        # 生成扰动参数
        self.perturbation_params = self._generate_perturbation_params()
        
        # 生成旋转矩阵（可选，用于增强安全性）
        if enable_rotation:
            self.rotation_matrix = self._generate_rotation_matrix()
        else:
            self.rotation_matrix = None
        
        print(f"[DCPE] 初始化完成:")
        print(f"  - 维度: {dimension}")
        print(f"  - 缩放因子: {scale}")
        print(f"  - 扰动参数beta: {beta}")
        print(f"  - 启用旋转: {enable_rotation}")
        print(f"  - 密钥ID: {key_id[:8]}...")
    
    def _derive_keys(self, key_id: str, key_secret: str) -> dict:
        """从密钥派生加密密钥和随机种子"""
        # 使用HKDF或PBKDF2派生密钥
        combined = f"{key_id}:{key_secret}".encode()
        hash_obj = hashlib.sha256(combined)
        
        # AES-256密钥
        encryption_key = hash_obj.digest()[:32]
        
        # 随机种子 (用于初始化RNG)
        seed = int.from_bytes(hash_obj.digest()[32:36], 'big') % (2**31)
        
        return {
            'encryption_key': encryption_key,
            'seed': seed
        }
    
    def _generate_scales(self) -> np.ndarray:
        """生成缩放因子向量"""
        # 为了保持余弦相似度，所有维度使用相同的缩放因子
        # 生成一个随机的全局缩放因子
        global_scale = self.rng.normal(self.scale, self.scale * 0.01)
        global_scale = abs(global_scale)
        
        # 返回全维度的缩放向量
        return np.full(self.dimension, global_scale)
    
    def _generate_perturbation_params(self) -> dict:
        """生成扰动参数"""
        # 扰动服从正态分布 N(0, sigma)
        # sigma与beta相关: sigma = (1 - beta) * scale
        sigma = (1 - self.beta) * self.scale
        return {
            'mean': 0,
            'std': sigma
        }
    
    def _generate_rotation_matrix(self) -> Optional[np.ndarray]:
        """生成随机旋转矩阵（可选）"""
        # 使用QR分解生成随机旋转矩阵
        # 这增加了安全性但也增加了计算开销
        try:
            A = self.rng.randn(self.dimension, self.dimension)
            Q, R = np.linalg.qr(A)
            # 确保正交性
            d = np.diag(np.sign(np.diag(R)))
            return Q @ d
        except:
            return None
    
    def encrypt_vectors(self, vectors: List[List[float]]) -> List[List[float]]:
        """
        加密向量列表
        
        加密公式: v' = (v ⊙ scales) @ R + p
        其中:
          - ⊙: 逐元素乘法
          - R: 旋转矩阵
          - p: 随机扰动
        
        Args:
            vectors: 明文向量列表
            
        Returns:
            加密后的向量列表
        """
        if not vectors:
            return []
        
        encrypted = []
        for vector in vectors:
            # 转换为numpy数组
            v = np.array(vector, dtype=np.float64)
            
            # 1. 缩放
            v_scaled = v * self.scales
            
            # 2. 旋转（如果启用）
            if self.rotation_matrix is not None:
                v_rotated = v_scaled @ self.rotation_matrix
            else:
                v_rotated = v_scaled
            
            # 3. 添加扰动
            p = self.rng.normal(
                self.perturbation_params['mean'],
                self.perturbation_params['std'],
                self.dimension
            )
            v_encrypted = v_rotated + p
            
            # 转换为列表
            encrypted.append(v_encrypted.tolist())
        
        return encrypted
    
    def encrypt_vector(self, vector: List[float]) -> List[float]:
        """加密单个向量"""
        return self.encrypt_vectors([vector])[0]
    
    def get_info(self) -> dict:
        """获取加密器信息"""
        return {
            'key_id': self.key_id,
            'dimension': self.dimension,
            'scale': self.scale,
            'beta': self.beta,
            'has_rotation': self.rotation_matrix is not None
        }


class ContentEncryptor:
    """
    内容加密器 (AES-CTR-256)
    
    用于加密文本块内容
    """
    
    def __init__(self, key_id: str, key_secret: str):
        self.key_id = key_id
        
        # 派生AES-256密钥
        combined = f"{key_id}:{key_secret}:content".encode()
        hash_obj = hashlib.sha256(combined)
        self.encryption_key = hash_obj.digest()[:32]
        
        # 初始化nonce计数器
        self.nonce_counter = 0
    
    def encrypt_contents(self, contents: List[str]) -> List[str]:
        """加密文本内容列表"""
        encrypted = []
        for content in contents:
            enc_content = self._encrypt_content(content)
            encrypted.append(enc_content)
        return encrypted
    
    def _encrypt_content(self, content: str) -> str:
        """加密单个文本内容"""
        # 生成随机nonce (AES-CTR需要16字节)
        nonce = secrets.token_bytes(16)
        
        # 创建AES-CTR加密器
        cipher = Cipher(
            algorithms.AES(self.encryption_key),
            modes.CTR(nonce),
            backend=default_backend()
        )
        encryptor = cipher.encryptor()
        
        # 加密内容
        content_bytes = content.encode('utf-8')
        encrypted_bytes = encryptor.update(content_bytes) + encryptor.finalize()
        
        # 编码结果: nonce + 密文 (base64编码)
        result = nonce + encrypted_bytes
        return result.hex()
    
    def decrypt_contents(self, encrypted_contents: List[str]) -> List[str]:
        """解密文本内容列表"""
        decrypted = []
        for enc_content in encrypted_contents:
            dec_content = self._decrypt_content(enc_content)
            decrypted.append(dec_content)
        return decrypted
    
    def _decrypt_content(self, encrypted_content: str) -> str:
        """解密单个文本内容"""
        # 解码
        data = bytes.fromhex(encrypted_content)
        
        # 提取nonce和密文 (AES-CTR使用16字节nonce)
        nonce = data[:16]
        ciphertext = data[16:]
        
        # 创建AES-CTR解密器
        cipher = Cipher(
            algorithms.AES(self.encryption_key),
            modes.CTR(nonce),
            backend=default_backend()
        )
        decryptor = cipher.decryptor()
        
        # 解密
        decrypted_bytes = decryptor.update(ciphertext) + decryptor.finalize()
        
        return decrypted_bytes.decode('utf-8')


class DCPEDecryptor:
    """
    DCPE解密器
    
    注意: DCPE是保序加密，解密只能恢复近似值
    对于需要精确恢复的场景，使用ContentEncryptor
    """
    
    def __init__(self, key_id: str, key_secret: str,
                 scale: float = 293.50,
                 beta: float = 0.87,
                 dimension: int = 1024):
        # 使用与加密器相同的参数
        self.encryptor = DCPEEncryptor(key_id, key_secret, scale, beta, dimension)
    
    def decrypt_vectors(self, encrypted_vectors: List[List[float]]) -> List[List[float]]:
        """
        解密向量
        
        注意: 由于DCPE是近似加密，解密结果会有一定误差
        """
        decrypted = []
        for enc_vector in encrypted_vectors:
            v = np.array(enc_vector, dtype=np.float64)
            
            # 逆操作: 减去扰动
            p = self.encryptor.rng.normal(
                self.encryptor.perturbation_params['mean'],
                self.encryptor.perturbation_params['std'],
                self.encryptor.dimension
            )
            v_noised = v - p
            
            # 逆旋转
            if self.encryptor.rotation_matrix is not None:
                R_inv = self.encryptor.rotation_matrix.T
                v_scaled = v_noised @ R_inv
            else:
                v_scaled = v_noised
            
            # 逆缩放
            v_decrypted = v_scaled / self.encryptor.scales
            
            decrypted.append(v_decrypted.tolist())
        
        return decrypted


# 便捷函数
def create_dcpe_encryptor(key_id: str, key_secret: str,
                          scale: float = 293.50, beta: float = 0.87,
                          dimension: int = 1024) -> DCPEEncryptor:
    """创建DCPE加密器"""
    return DCPEEncryptor(key_id, key_secret, scale, beta, dimension)


def create_content_encryptor(key_id: str, key_secret: str) -> ContentEncryptor:
    """创建内容加密器"""
    return ContentEncryptor(key_id, key_secret)


# 为明确角色添加别名
VectorEncryptor = DCPEEncryptor


if __name__ == "__main__":
    # 测试DCPE加密器
    print("=" * 60)
    print("DCPE加密器测试")
    print("=" * 60)
    
    # 设置密钥
    os.environ["SAM_KEY_ID"] = "LD_ID_123456"
    os.environ["SAM_KEY_SECRET"] = "LD_Secret_0123456789"
    
    # 创建加密器
    dcpe = DCPEEncryptor(
        os.getenv("SAM_KEY_ID"),
        os.getenv("SAM_KEY_SECRET"),
        scale=1000.0,   # 增大缩放因子
        beta=0.99,      # 接近1表示小扰动
        dimension=1024,
        enable_rotation=False  # 关闭旋转以保持相似度
    )
    
    # 测试向量加密
    print("\n[1] 测试向量加密:")
    test_vectors = [
        [0.1] * 1024,
        [0.2] * 1024,
        [0.5] * 1024
    ]
    
    enc_vectors = dcpe.encrypt_vectors(test_vectors)
    print(f"  原始向量数: {len(test_vectors)}")
    print(f"  加密向量数: {len(enc_vectors)}")
    print(f"  原始维度: {len(test_vectors[0])}")
    print(f"  加密维度: {len(enc_vectors[0])}")
    print(f"  加密后向量范围: [{min(enc_vectors[0]):.2f}, {max(enc_vectors[0]):.2f}]")
    
    # 测试相似度保持
    print("\n[2] 测试相似度保持:")
    from scipy.spatial.distance import cosine
    
    # 计算原始相似度
    orig_sim_01 = 1 - cosine(test_vectors[0], test_vectors[1])
    orig_sim_02 = 1 - cosine(test_vectors[0], test_vectors[2])
    print(f"  原始相似度(v0, v1): {orig_sim_01:.4f}")
    print(f"  原始相似度(v0, v2): {orig_sim_02:.4f}")
    
    # 计算加密后相似度
    enc_sim_01 = 1 - cosine(enc_vectors[0], enc_vectors[1])
    enc_sim_02 = 1 - cosine(enc_vectors[0], enc_vectors[2])
    print(f"  加密相似度(v0, v1): {enc_sim_01:.4f}")
    print(f"  加密相似度(v0, v2): {enc_sim_02:.4f}")
    
    # 测试内容加密
    print("\n[3] 测试内容加密:")
    content_enc = ContentEncryptor(
        os.getenv("SAM_KEY_ID"),
        os.getenv("SAM_KEY_SECRET")
    )
    
    test_contents = ["测试文档内容1", "测试文档内容2"]
    enc_contents = content_enc.encrypt_contents(test_contents)
    print(f"  加密前: {test_contents}")
    print(f"  加密后: {[c[:40] + '...' for c in enc_contents]}")
    
    # 解密测试
    dec_contents = content_enc.decrypt_contents(enc_contents)
    print(f"  解密后: {dec_contents}")
    
    # 验证
    if dec_contents == test_contents:
        print("  验证: PASS")
    else:
        print("  验证: FAIL")
    
    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)
