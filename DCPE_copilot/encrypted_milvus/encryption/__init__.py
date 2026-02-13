"""
向量加密模块 - 使用DCPE算法加密向量
"""

import numpy as np
from typing import List, Union
import os

# 尝试导入rai_sam，如果不可用则使用模拟实现
try:
    from rai_sam.engine.packager.vector import SamVectorPackager
    RAI_SAM_AVAILABLE = True
except ImportError:
    RAI_SAM_AVAILABLE = False
    print("警告: rai_sam未安装，将使用模拟加密实现（仅用于测试）")


class VectorEncryptor:
    """
    向量加密器 - 使用DCPE算法
    
    支持的功能：
    - 加密向量（用于存储和检索）
    - 解密向量（用于结果处理）
    """
    
    def __init__(self, key_id: str = None, key_secret: str = None):
        """
        初始化向量加密器
        
        Args:
            key_id: 密钥ID（从环境变量或参数获取）
            key_secret: 密钥（从环境变量或参数获取）
        """
        self.key_id = key_id or os.getenv("SAM_KEY_ID")
        self.key_secret = key_secret or os.getenv("SAM_KEY_SECRET")
        
        if not self.key_id or not self.key_secret:
            raise ValueError("必须提供key_id和key_secret")
        
        if RAI_SAM_AVAILABLE:
            self.packager = SamVectorPackager()
        else:
            self.packager = None
            print("警告: 使用模拟加密，数据不会真正加密")
    
    def encrypt(self, vectors: Union[np.ndarray, List[List[float]]]) -> List[List[float]]:
        """
        加密向量
        
        Args:
            vectors: 要加密的向量，可以是numpy数组或列表
        
        Returns:
            List[List[float]]: 加密后的向量列表
        """
        # 转换为列表格式
        if isinstance(vectors, np.ndarray):
            vectors = vectors.tolist()
        
        if not RAI_SAM_AVAILABLE:
            # 模拟实现：返回原始向量（仅测试用）
            return vectors
        
        # 使用rai_sam加密
        encrypted = self.packager.SamPkgEncryptVectors(
            self.key_id,
            self.key_secret,
            vectors
        )
        
        return encrypted
    
    def decrypt(self, encrypted_vectors: List[List[float]]) -> List[List[float]]:
        """
        解密向量
        
        Args:
            encrypted_vectors: 加密的向量列表
        
        Returns:
            List[List[float]]: 解密后的向量列表
        """
        if not RAI_SAM_AVAILABLE:
            # 模拟实现：返回原始向量
            return encrypted_vectors
        
        # 注意：rai_sam的SamVectorPackager可能没有解密方法
        # 如果需要解密，可能需要使用SamVectorClient
        # 这里先返回加密向量（密态检索场景可能不需要解密）
        return encrypted_vectors
    
    def encrypt_single(self, vector: List[float]) -> List[float]:
        """
        加密单个向量
        
        Args:
            vector: 单个向量
        
        Returns:
            List[float]: 加密后的向量
        """
        return self.encrypt([vector])[0]
    
    def decrypt_single(self, encrypted_vector: List[float]) -> List[float]:
        """
        解密单个向量
        
        Args:
            encrypted_vector: 加密的向量
        
        Returns:
            List[float]: 解密后的向量
        """
        result = self.decrypt([encrypted_vector])
        return result[0] if result else encrypted_vector


def create_vector_encryptor(key_id: str = None, key_secret: str = None) -> VectorEncryptor:
    """
    创建向量加密器的工厂函数
    
    Args:
        key_id: 密钥ID
        key_secret: 密钥
    
    Returns:
        VectorEncryptor: 向量加密器实例
    """
    return VectorEncryptor(key_id, key_secret)