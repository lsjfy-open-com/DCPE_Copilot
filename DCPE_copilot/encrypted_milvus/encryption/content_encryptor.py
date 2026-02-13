"""
内容加密模块 - 使用AES-CTR-256加密文本内容
"""

import os
from typing import List, Union

# 尝试导入rai_sam
try:
    from rai_sam.engine.packager.content import SamContentPackager
    from rai_sam.engine.client.content import SamContentClient
    RAI_SAM_AVAILABLE = True
except ImportError:
    RAI_SAM_AVAILABLE = False
    print("警告: rai_sam未安装，将使用模拟加密实现（仅用于测试）")


class ContentEncryptor:
    """
    内容加密器 - 使用AES-CTR-256加密文本
    
    支持的功能：
    - 加密文本块（用于存储）
    - 解密文本块（用于检索结果）
    """
    
    def __init__(self, key_id: str = None, key_secret: str = None):
        """
        初始化内容加密器
        
        Args:
            key_id: 密钥ID
            key_secret: 密钥
        """
        self.key_id = key_id or os.getenv("SAM_KEY_ID")
        self.key_secret = key_secret or os.getenv("SAM_KEY_SECRET")
        
        if not self.key_id or not self.key_secret:
            raise ValueError("必须提供key_id和key_secret")
        
        if RAI_SAM_AVAILABLE:
            self.packager = SamContentPackager()
            self.client = SamContentClient()
        else:
            self.packager = None
            self.client = None
            print("警告: 使用模拟加密，数据不会真正加密")
    
    def encrypt(self, contents: List[str]) -> List[str]:
        """
        加密文本内容列表
        
        Args:
            contents: 要加密的文本列表
        
        Returns:
            List[str]: 加密后的文本列表
        """
        if not RAI_SAM_AVAILABLE:
            # 模拟实现：返回原始内容
            return contents
        
        encrypted = self.packager.SamPkgEncryptContents(
            self.key_id,
            self.key_secret,
            contents
        )
        
        return encrypted
    
    def decrypt(self, encrypted_contents: List[str]) -> List[str]:
        """
        解密文本内容列表
        
        Args:
            encrypted_contents: 加密的文本列表
        
        Returns:
            List[str]: 解密后的文本列表
        """
        if not RAI_SAM_AVAILABLE:
            # 模拟实现：返回原始内容
            return encrypted_contents
        
        decrypted = self.client.SamClientDecryptContents(
            self.key_id,
            self.key_secret,
            encrypted_contents
        )
        
        return decrypted
    
    def encrypt_single(self, content: str) -> str:
        """
        加密单个文本
        
        Args:
            content: 单个文本
        
        Returns:
            str: 加密后的文本
        """
        return self.encrypt([content])[0]
    
    def decrypt_single(self, encrypted_content: str) -> str:
        """
        解密单个文本
        
        Args:
            encrypted_content: 加密的文本
        
        Returns:
            str: 解密后的文本
        """
        result = self.decrypt([encrypted_content])
        return result[0] if result else encrypted_content


def create_content_encryptor(key_id: str = None, key_secret: str = None) -> ContentEncryptor:
    """
    创建内容加密器的工厂函数
    
    Args:
        key_id: 密钥ID
        key_secret: 密钥
    
    Returns:
        ContentEncryptor: 内容加密器实例
    """
    return ContentEncryptor(key_id, key_secret)