"""
透明加密的Milvus客户端 - EncryptedMilvusClient

功能：
- 自动加密插入的向量和内容
- 自动加密查询向量（客户端执行）
- 自动解密检索结果（客户端执行）
- 数据库端只存储和检索密文，无需密钥
- API与原生MilvusClient保持一致

使用示例：
    import os
    os.environ["DCPE_KEY_ID"] = "your_key_id"
    os.environ["DCPE_KEY_SECRET"] = "your_key_secret"
    
    client = EncryptedMilvusClient(uri="./demo.db", dimension=4096)
    client.insert(data=[{"id": 1, "vector": [...], "content": "文档"}])
    results = client.search(data=[query_vector])  # 自动加解密
"""

import os
from typing import List, Dict, Any, Optional, Union
from pymilvus import MilvusClient
from .dcpe import DCPEEncryptor, ContentEncryptor


class DCPEConfig:
    """
    DCPE配置类 - 类似于Milvus的配置方式
    
    默认配置：
    - dimension: 4096 (与主流嵌入模型对齐)
    - scale: 1000.0 (DCPE缩放因子)
    - beta: 0.99 (扰动参数，接近1表示小扰动)
    - enable_rotation: False (关闭旋转以保持相似度)
    """
    
    # 默认配置常量
    DEFAULT_DIMENSION = 4096
    DEFAULT_SCALE = 1000.0
    DEFAULT_BETA = 0.99
    DEFAULT_ENABLE_ROTATION = False
    DEFAULTMetric_TYPE = "COSINE"
    
    def __init__(
        self,
        dimension: int = DEFAULT_DIMENSION,
        scale: float = DEFAULT_SCALE,
        beta: float = DEFAULT_BETA,
        enable_rotation: bool = DEFAULT_ENABLE_ROTATION,
        metric_type: str = DEFAULTMetric_TYPE,
        **kwargs
    ):
        """
        初始化配置
        
        Args:
            dimension: 向量维度 (默认4096，支持BGE, M3等模型)
            scale: DCPE缩放因子 (保持距离关系)
            beta: 扰动参数 (接近1表示小扰动，保持相似度)
            enable_rotation: 是否启用旋转矩阵
            metric_type: 距离度量方式 (COSINE, L2, IP)
            **kwargs: 其他配置参数
        """
        self.dimension = dimension
        self.scale = scale
        self.beta = beta
        self.enable_rotation = enable_rotation
        self.metric_type = metric_type
        self.extra = kwargs
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "dimension": self.dimension,
            "scale": self.scale,
            "beta": self.beta,
            "enable_rotation": self.enable_rotation,
            "metric_type": self.metric_type,
            **self.extra
        }
    
    @classmethod
    def from_env(cls) -> "DCPEConfig":
        """从环境变量创建配置"""
        return cls(
            dimension=int(os.getenv("DCPE_DIMENSION", cls.DEFAULT_DIMENSION)),
            scale=float(os.getenv("DCPE_SCALE", cls.DEFAULT_SCALE)),
            beta=float(os.getenv("DCPE_BETA", cls.DEFAULT_BETA)),
            enable_rotation=os.getenv("DCPE_ENABLE_ROTATION", str(cls.DEFAULT_ENABLE_ROTATION)).lower() == "true",
            metric_type=os.getenv("DCPE_METRIC_TYPE", cls.DEFAULTMetric_TYPE)
        )


class EncryptedMilvusClient:
    """
    透明加密的Milvus客户端
    
    特性：
    - 自动加密插入的向量和内容
    - 自动加密查询向量（客户端执行）
    - 自动解密检索结果（客户端执行）
    - 数据库端只存储和检索密文，无需密钥
    - API与原生MilvusClient保持一致
    
    安全架构：
    ┌─────────────────────────────────────────────────────────┐
    │  客户端（可信域）- 需要密钥                               │
    │  ✓ 加密查询向量                                          │
    │  ✓ 解密检索结果                                          │
    └──────────────────────────┬──────────────────────────────┘
                               │ 加密向量
                               ▼
    ┌─────────────────────────────────────────────────────────┐
    │  Milvus数据库（不可信域）- 不需要密钥                    │
    │  ✓ 存储密态向量                                          │
    │  ✓ 执行密态相似度检索                                    │
    └─────────────────────────────────────────────────────────┘
    """
    
    def __init__(self, 
                 uri: str = "./encrypted_milvus.db",
                 token: Optional[str] = None,
                 db_name: str = "default",
                 collection_name: Optional[str] = None,
                 config: Optional[DCPEConfig] = None,
                 key_id: Optional[str] = None,
                 key_secret: Optional[str] = None,
                 **kwargs):
        """
        初始化加密Milvus客户端
        
        Args:
            uri: Milvus连接URI (本地文件或网络地址)
            token: 认证令牌 (格式: "username:password")
            db_name: 数据库名称
            collection_name: 默认Collection名称
            config: DCPE配置对象 (默认从环境变量读取)
            key_id: 密钥ID (默认从环境变量DCPE_KEY_ID读取)
            key_secret: 密钥秘密 (默认从环境变量DCPE_KEY_SECRET读取)
            **kwargs: 其他MilvusClient参数
        """
        # 加载配置
        self.config = config or DCPEConfig.from_env()
        
        # 加载密钥
        self.key_id = key_id or os.getenv("DCPE_KEY_ID", collection_name or "default_key_id")
        self.key_secret = key_secret or os.getenv("DCPE_KEY_SECRET", "default_key_secret")
        
        # 默认Collection名称
        self.default_collection = collection_name or os.getenv("DCPE_COLLECTION", "encrypted_collection")
        
        # 初始化加密器
        self.dcpe = DCPEEncryptor(
            self.key_id,
            self.key_secret,
            scale=self.config.scale,
            beta=self.config.beta,
            dimension=self.config.dimension,
            enable_rotation=self.config.enable_rotation
        )
        self.content_enc = ContentEncryptor(self.key_id, self.key_secret)
        
        # 初始化Milvus客户端
        self.client = MilvusClient(uri=uri, token=token, db_name=db_name, **kwargs)
        
        print(f"[EncryptedMilvusClient] 初始化完成:")
        print(f"  - URI: {uri}")
        print(f"  - Collection: {self.default_collection}")
        print(f"  - Dimension: {self.config.dimension}")
        print(f"  - Scale: {self.config.scale}")
        print(f"  - Beta: {self.config.beta}")
        print(f"  - Metric: {self.config.metric_type}")
    
    # ==================== Collection操作 ====================
    
    def create_collection(self, 
                         collection_name: Optional[str] = None,
                         dimension: Optional[int] = None,
                         metric_type: Optional[str] = None,
                         **kwargs) -> None:
        """
        创建Collection
        
        Args:
            collection_name: Collection名称
            dimension: 向量维度 (默认使用配置中的维度)
            metric_type: 距离度量 (COSINE/L2/IP, 默认使用配置中的值)
            **kwargs: 其他参数
        """
        name = collection_name or self.default_collection
        dim = dimension or self.config.dimension
        metric = metric_type or self.config.metric_type
        
        if self.client.has_collection(name):
            self.client.drop_collection(name)
        
        self.client.create_collection(
            collection_name=name,
            dimension=dim,
            metric_type=metric,
            **kwargs
        )
        
        print(f"[EncryptedMilvusClient] Collection创建: {name} (dim={dim}, metric={metric})")
    
    def has_collection(self, collection_name: Optional[str] = None) -> bool:
        """检查Collection是否存在"""
        return self.client.has_collection(collection_name or self.default_collection)
    
    def drop_collection(self, collection_name: Optional[str] = None):
        """删除Collection"""
        return self.client.drop_collection(collection_name or self.default_collection)
    
    def list_collections(self) -> List[str]:
        """列出所有Collection"""
        return self.client.list_collections()
    
    # ==================== 数据操作 ====================
    
    def insert(self,
              collection_name: Optional[str] = None,
              data: Union[List[Dict], Dict] = None,
              **kwargs) -> Dict:
        """
        插入加密数据
        
        Args:
            collection_name: Collection名称
            data: 插入的数据 (会自动加密vector和content字段)
            **kwargs: 其他参数
            
        Returns:
            插入结果
        """
        name = collection_name or self.default_collection
        
        if data is None:
            raise ValueError("必须提供data参数")
        
        # 加密数据
        if isinstance(data, dict):
            data = [data]
        
        encrypted_data = []
        for item in data:
            enc_item = item.copy()
            
            # 加密向量
            if "vector" in enc_item:
                vector = enc_item["vector"]
                if isinstance(vector, list):
                    enc_vector = self.dcpe.encrypt_vector(vector)
                else:
                    enc_vector = vector
                enc_item["vector"] = enc_vector
            
            # 加密内容
            if "content" in enc_item:
                content = enc_item["content"]
                if isinstance(content, str):
                    enc_contents = self.content_enc.encrypt_contents([content])
                    enc_item["content"] = enc_contents[0]
            
            # 添加密钥ID
            enc_item["key_id"] = self.key_id
            
            encrypted_data.append(enc_item)
        
        return self.client.insert(collection_name=name, data=encrypted_data, **kwargs)
    
    def search(self,
              collection_name: Optional[str] = None,
              data: List[List[float]] = None,
              query_vector: Optional[List[float]] = None,
              decrypted_fields: Optional[List[str]] = None,
              **kwargs) -> List[List[Dict]]:
        """
        密态向量检索
        
        注意：查询向量在客户端加密后发送到数据库，数据库无需密钥即可检索
        
        Args:
            collection_name: Collection名称
            data: 查询向量列表 (会自动加密)
            query_vector: 单个查询向量 (会自动加密)
            decrypted_fields: 需要解密的字段列表 (如["content"])
            **kwargs: 其他参数 (limit, output_fields等)
            
        Returns:
            检索结果 (会自动解密指定字段)
        """
        name = collection_name or self.default_collection
        
        # 确定查询向量
        if data is not None:
            query_vectors = data
        elif query_vector is not None:
            query_vectors = [query_vector]
        else:
            raise ValueError("必须提供data或query_vector参数")
        
        # 加密查询向量（客户端执行，需要密钥）
        enc_query_vectors = self.dcpe.encrypt_vectors(query_vectors)
        
        # 执行搜索（数据库执行，不需要密钥）
        results = self.client.search(
            collection_name=name,
            data=enc_query_vectors,
            **kwargs
        )
        
        # 解密结果（客户端执行，需要密钥）
        decrypted_fields = decrypted_fields or ["content"]
        decrypted_results = []
        
        for search_res in results:
            decrypted_res = []
            for item in search_res:
                dec_item = item.copy()
                
                if "entity" in item:
                    for field in decrypted_fields:
                        if field in item["entity"]:
                            enc_value = item["entity"][field]
                            if isinstance(enc_value, str):
                                try:
                                    if field == "content":
                                        dec_contents = self.content_enc.decrypt_contents([enc_value])
                                        dec_item["entity"][field] = dec_contents[0]
                                except:
                                    pass  # 解密失败，保持原样
                
                decrypted_res.append(dec_item)
            
            decrypted_results.append(decrypted_res)
        
        return decrypted_results

    def query(self, collection_name: Optional[str] = None, filter: str = "", output_fields: Optional[List[str]] = None, **kwargs) -> List[Dict]:
        """
        查询数据 (支持自动解密)
        """
        name = collection_name or self.default_collection
        res = self.client.query(collection_name=name, filter=filter, output_fields=output_fields, **kwargs)
        return self._decrypt_query_results(res)

    def get(self, collection_name: Optional[str] = None, ids: Union[List, int, str] = None, output_fields: Optional[List[str]] = None, **kwargs) -> List[Dict]:
        """
        获取数据 (支持自动解密)
        """
        name = collection_name or self.default_collection
        res = self.client.get(collection_name=name, ids=ids, output_fields=output_fields, **kwargs)
        return self._decrypt_query_results(res)

    def _decrypt_query_results(self, results: List[Dict]) -> List[Dict]:
        """解密查询结果列表"""
        if not results:
            return results
            
        decrypted_results = []
        for item in results:
            dec_item = item.copy()
            # 解密content字段
            if "content" in dec_item and isinstance(dec_item["content"], str):
                try:
                    # 尝试解密，如果失败则保留原值（可能是未加密数据）
                    dec_item["content"] = self.content_enc.decrypt_contents([dec_item["content"]])[0]
                except Exception:
                    pass
            
            decrypted_results.append(dec_item)
        return decrypted_results

    def __getattr__(self, name):
        """
        动态转发未实现的方法到底层MilvusClient
        实现"开发者无感"的关键
        """
        return getattr(self.client, name)

    def search_raw(self,
                  collection_name: Optional[str] = None,
                  data: List[List[float]] = None,
                  query_vector: Optional[List[float]] = None,
                  **kwargs) -> List[List[Dict]]:
        """
        密态检索（不解密）
        
        直接返回数据库检索结果，适用于不想在客户端解密的场景
        
        Args:
            collection_name: Collection名称
            data: 已加密的查询向量列表
            query_vector: 单个已加密的查询向量
            **kwargs: 其他参数
            
        Returns:
            原始检索结果（不解密）
        """
        name = collection_name or self.default_collection
        
        if data is not None:
            query_vectors = data
        elif query_vector is not None:
            query_vectors = [query_vector]
        else:
            raise ValueError("必须提供data或query_vector参数")
        
        # 直接使用提供的向量（假设已加密）
        return self.client.search(
            collection_name=name,
            data=query_vectors,
            **kwargs
        )
    
    def get(self,
           collection_name: Optional[str] = None,
           ids: Union[List, Any] = None,
           decrypted_fields: Optional[List[str]] = None,
           **kwargs) -> List[Dict]:
        """
        获取数据
        
        Args:
            collection_name: Collection名称
            ids: 要获取的ID列表
            decrypted_fields: 需要解密的字段列表
            **kwargs: 其他参数
            
        Returns:
            数据列表
        """
        name = collection_name or self.default_collection
        results = self.client.get(collection_name=name, ids=ids, **kwargs)
        
        # 解密结果
        decrypted_fields = decrypted_fields or ["content"]
        for item in results:
            for field in decrypted_fields:
                if field in item and isinstance(item[field], str):
                    try:
                        if field == "content":
                            dec_contents = self.content_enc.decrypt_contents([item[field]])
                            item[field] = dec_contents[0]
                    except:
                        pass
        
        return results
    
    def delete(self,
              collection_name: Optional[str] = None,
              ids: Union[List, Any] = None,
              **kwargs) -> Dict:
        """
        删除数据
        
        Args:
            collection_name: Collection名称
            ids: 要删除的ID
            **kwargs: 其他参数
        """
        name = collection_name or self.default_collection
        return self.client.delete(collection_name=name, ids=ids, **kwargs)
    
    def flush(self, collection_name: Optional[str] = None):
        """刷新数据到磁盘"""
        return self.client.flush(collection_name or self.default_collection)
    
    def close(self):
        """关闭连接"""
        return self.client.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


# ==================== 性能对比工具 ====================

class PerformanceComparator:
    """
    性能对比工具 - 比较明文和密文检索的性能差异
    """
    
    def __init__(self, dimension: int = 4096, n_vectors: int = 1000):
        """
        初始化对比工具
        
        Args:
            dimension: 向量维度
            n_vectors: 测试向量数量
        """
        self.dimension = dimension
        self.n_vectors = n_vectors
        self.encrypted_client = None
        self.plaintext_client = None
        
        # 创建加密客户端
        self.encrypted_client = EncryptedMilvusClient(
            uri="./performance_encrypted.db",
            config=DCPEConfig(dimension=dimension)
        )
        
        # 创建明文客户端
        self.plaintext_client = MilvusClient(uri="./performance_plaintext.db")
        
        # 生成测试数据
        import numpy as np
        np.random.seed(42)
        self.test_vectors = [np.random.randn(dimension).tolist() for _ in range(n_vectors)]
        self.test_query = np.random.randn(dimension).tolist()
        
        print(f"[PerformanceComparator] 初始化:")
        print(f"  - Dimension: {dimension}")
        print(f"  - Vectors: {n_vectors}")
    
    def prepare_data(self):
        """准备测试数据"""
        print("\n[1] 准备测试数据...")
        
        # 明文数据
        self.plaintext_client.create_collection(
            collection_name="plaintext_test",
            dimension=self.dimension
        )
        
        import numpy as np
        plaintext_data = [
            {"id": i, "vector": vec, "content": f"文档{i}"}
            for i, vec in enumerate(self.test_vectors)
        ]
        self.plaintext_client.insert(collection_name="plaintext_test", data=plaintext_data)
        print(f"  明文数据插入完成: {len(plaintext_data)} 条")
        
        # 加密数据
        self.encrypted_client.create_collection(
            collection_name="encrypted_test",
            dimension=self.dimension
        )
        
        encrypted_data = [
            {"id": i, "vector": vec, "content": f"文档{i}"}
            for i, vec in enumerate(self.test_vectors)
        ]
        self.encrypted_client.insert(collection_name="encrypted_test", data=encrypted_data)
        print(f"  加密数据插入完成: {len(encrypted_data)} 条")
    
    def benchmark_insert(self, n_runs: int = 10) -> Dict[str, float]:
        """基准测试插入性能"""
        print(f"\n[2] 插入性能测试 ({n_runs}次平均)...")
        
        import time
        import numpy as np
        
        # 明文插入
        times = []
        for _ in range(n_runs):
            start = time.time()
            self.plaintext_client.insert(
                collection_name="plaintext_test",
                data=[{"id": 999, "vector": self.test_query}]
            )
            times.append(time.time() - start)
        plaintext_time = np.mean(times) * 1000
        
        # 加密插入
        times = []
        for _ in range(n_runs):
            start = time.time()
            self.encrypted_client.insert(
                collection_name="encrypted_test",
                data=[{"id": 999, "vector": self.test_query}]
            )
            times.append(time.time() - start)
        encrypted_time = np.mean(times) * 1000
        
        overhead = ((encrypted_time - plaintext_time) / plaintext_time) * 100
        
        print(f"  明文插入: {plaintext_time:.2f}ms")
        print(f"  加密插入: {encrypted_time:.2f}ms")
        print(f"  开销: {overhead:.1f}%")
        
        return {"plaintext_ms": plaintext_time, "encrypted_ms": encrypted_time, "overhead_pct": overhead}
    
    def benchmark_search(self, n_runs: int = 100) -> Dict[str, float]:
        """基准测试搜索性能"""
        print(f"\n[3] 搜索性能测试 ({n_runs}次平均)...")
        
        import time
        import numpy as np
        
        # 明文搜索
        times = []
        for _ in range(n_runs):
            start = time.time()
            self.plaintext_client.search(
                collection_name="plaintext_test",
                data=[self.test_query],
                limit=10
            )
            times.append(time.time() - start)
        plaintext_time = np.mean(times) * 1000
        
        # 加密搜索
        times = []
        for _ in range(n_runs):
            start = time.time()
            self.encrypted_client.search(
                collection_name="encrypted_test",
                data=[self.test_query],
                limit=10
            )
            times.append(time.time() - start)
        encrypted_time = np.mean(times) * 1000
        
        overhead = ((encrypted_time - plaintext_time) / plaintext_time) * 100
        
        print(f"  明文搜索: {plaintext_time:.2f}ms")
        print(f"  加密搜索: {encrypted_time:.2f}ms")
        print(f"  开销: {overhead:.1f}%")
        
        return {"plaintext_ms": plaintext_time, "encrypted_ms": encrypted_time, "overhead_pct": overhead}
    
    def cleanup(self):
        """清理测试数据"""
        print("\n[4] 清理测试数据...")
        self.plaintext_client.drop_collection("plaintext_test")
        self.encrypted_client.drop_collection("encrypted_test")
        
        import os
        for f in ["./performance_encrypted.db", "./performance_plaintext.db"]:
            if os.path.exists(f):
                os.remove(f)
        
        self.plaintext_client.close()
        self.encrypted_client.close()
        print("  清理完成")
    
    def run_full_comparison(self) -> Dict[str, Any]:
        """运行完整对比"""
        print("=" * 60)
        print("DCPE性能对比测试")
        print("=" * 60)
        
        self.prepare_data()
        insert_results = self.benchmark_insert()
        search_results = self.benchmark_search()
        self.cleanup()
        
        print("\n" + "=" * 60)
        print("对比结果汇总")
        print("=" * 60)
        print(f"插入开销: {insert_results['overhead_pct']:.1f}%")
        print(f"搜索开销: {search_results['overhead_pct']:.1f}%")
        
        return {
            "insert": insert_results,
            "search": search_results
        }


# ==================== 便捷函数 ====================

def create_encrypted_client(uri: str = "./encrypted_milvus.db",
                           token: Optional[str] = None,
                           collection_name: Optional[str] = None,
                           dimension: int = 4096,
                           **kwargs) -> EncryptedMilvusClient:
    """
    创建加密Milvus客户端的工厂函数
    
    Args:
        uri: Milvus连接URI
        token: 认证令牌
        collection_name: 默认Collection名称
        dimension: 向量维度
        **kwargs: 其他参数
        
    Returns:
        EncryptedMilvusClient: 加密客户端实例
    """
    config = DCPEConfig(dimension=dimension)
    return EncryptedMilvusClient(
        uri=uri,
        token=token,
        collection_name=collection_name,
        config=config,
        **kwargs
    )


if __name__ == "__main__":
    import os
    import numpy as np
    
    # 设置环境变量
    os.environ["DCPE_KEY_ID"] = "LD_ID_123456"
    os.environ["DCPE_KEY_SECRET"] = "LD_Secret_0123456789"
    
    # 使用示例
    print("=" * 60)
    print("EncryptedMilvusClient 使用示例")
    print("=" * 60)
    
    with EncryptedMilvusClient(
        uri="./demo.db",
        config=DCPEConfig(dimension=4096)
    ) as client:
        # 创建Collection
        client.create_collection()
        
        # 插入加密数据
        test_data = [
            {"id": 1, "vector": np.random.randn(4096).tolist(), "content": "测试文档1"},
            {"id": 2, "vector": np.random.randn(4096).tolist(), "content": "测试文档2"},
            {"id": 3, "vector": np.random.randn(4096).tolist(), "content": "测试文档3"},
        ]
        client.insert(data=test_data)
        print("\n插入完成")
        
        # 密态检索
        query = np.random.randn(4096).tolist()
        results = client.search(data=[query], limit=2, output_fields=["content"])
        print(f"\n检索到 {len(results[0])} 条结果:")
        for res in results[0]:
            print(f"  ID: {res['id']}, Distance: {res['distance']:.4f}")
            print(f"  Content: {res['entity']['content']}")
        
        print("\n" + "=" * 60)
        print("使用示例完成!")
        print("=" * 60)
