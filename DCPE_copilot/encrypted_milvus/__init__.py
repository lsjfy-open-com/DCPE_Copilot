"""
Encrypted Milvus - 透明加密的向量数据库客户端

基于DCPE算法的安全向量检索方案，支持：
- 向量加密存储和密态检索
- 文本内容AES加密
- 与原生MilvusClient API兼容
- 低性能开销
- 支持OpenRouter和本地embedding模型

安装: pip install encrypted-milvus

使用示例:
    from encrypted_milvus import EncryptedMilvusClient, DCPEConfig
    from encrypted_milvus.embedding import OpenRouterEmbedder
    
    # 配置
    config = DCPEConfig(dimension=4096)
    
    # 创建客户端
    client = EncryptedMilvusClient(uri="./demo.db", config=config)
    
    # 创建embedding客户端
    embedder = OpenRouterEmbedder(
        api_key="your_key",
        model="BAAI/bge-m3"
    )
    
    # 向量化
    embeddings = embedder.embed_documents(["文档1", "文档2"])
    
    # 插入数据（自动加密）
    client.insert(data=[{"id": 1, "vector": embeddings[0], "content": "文档1"}])
    
    # 检索（自动加解密）
    results = client.search(data=[embedder.embed_query("查询")])
"""

from .client import (
    EncryptedMilvusClient,
    DCPEConfig,
    PerformanceComparator,
    create_encrypted_client
)

from .dcpe import (
    DCPEEncryptor,
    DCPEDecryptor,
    VectorEncryptor,
    ContentEncryptor,
    create_dcpe_encryptor,
    create_content_encryptor
)

from .embedding import (
    OpenRouterEmbedder,
    LocalEmbedder,
    create_embedder
)

__version__ = "1.0.0"
__all__ = [
    # Client
    "EncryptedMilvusClient",
    "DCPEConfig", 
    "PerformanceComparator",
    "create_encrypted_client",
    # DCPE
    "DCPEEncryptor",
    "VectorEncryptor",
    "DCPEDecryptor",
    "ContentEncryptor",
    "create_dcpe_encryptor",
    "create_content_encryptor",
    # Embedding
    "OpenRouterEmbedder",
    "LocalEmbedder",
    "create_embedder"
]
