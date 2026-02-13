"""
配置管理模块 - 环境变量加载与验证
"""

import os
from typing import Optional
from dataclasses import dataclass


@dataclass
class MilvusConfig:
    """Milvus连接配置"""
    uri: str
    token: str
    db_name: str
    collection: str


@dataclass
class EncryptionConfig:
    """加密配置"""
    key_id: str
    key_secret: str


def get_env_config() -> tuple[Optional[MilvusConfig], Optional[EncryptionConfig]]:
    """
    从环境变量加载配置
    
    Returns:
        tuple: (Milvus配置, 加密配置)
    """
    # Milvus配置
    milvus_uri = os.getenv("MILVUS_URI", "")
    milvus_token = os.getenv("MILVUS_TOKEN", "")
    milvus_db = os.getenv("MILVUS_DB_NAME", "default")
    milvus_collection = os.getenv("MILVUS_COLLECTION", "")
    
    milvus_config = None
    if milvus_uri and milvus_token:
        milvus_config = MilvusConfig(
            uri=milvus_uri,
            token=milvus_token,
            db_name=milvus_db,
            collection=milvus_collection
        )
    
    # 加密配置
    sam_key_id = os.getenv("SAM_KEY_ID", "")
    sam_key_secret = os.getenv("SAM_KEY_SECRET", "")
    
    encryption_config = None
    if sam_key_id and sam_key_secret:
        encryption_config = EncryptionConfig(
            key_id=sam_key_id,
            key_secret=sam_key_secret
        )
    
    return milvus_config, encryption_config


def validate_config(config_type: str = "all") -> bool:
    """
    验证配置是否完整
    
    Args:
        config_type: "all", "milvus", "encryption"
    
    Returns:
        bool: 配置是否有效
    """
    milvus_config, encryption_config = get_env_config()
    
    if config_type in ["all", "milvus"]:
        if not milvus_config:
            return False
        if not milvus_config.uri or not milvus_config.token:
            return False
    
    if config_type in ["all", "encryption"]:
        if not encryption_config:
            return False
        if len(encryption_config.key_id) < 4 or len(encryption_config.key_id) > 48:
            return False
        if len(encryption_config.key_secret) < 4 or len(encryption_config.key_secret) > 128:
            return False
    
    return True


def require_config(config_type: str = "all") -> None:
    """
    检查配置，如果缺失则抛出异常
    
    Args:
        config_type: "all", "milvus", "encryption"
    """
    if not validate_config(config_type):
        missing = []
        if config_type in ["all", "milvus"]:
            if not os.getenv("MILVUS_URI"):
                missing.append("MILVUS_URI")
            if not os.getenv("MILVUS_TOKEN"):
                missing.append("MILVUS_TOKEN")
        if config_type in ["all", "encryption"]:
            if not os.getenv("SAM_KEY_ID"):
                missing.append("SAM_KEY_ID")
            if not os.getenv("SAM_KEY_SECRET"):
                missing.append("SAM_KEY_SECRET")
        raise ValueError(f"缺少必要配置: {', '.join(missing)}")
