#!/usr/bin/env python3
"""
端到端测试：构建加密知识库并验证检索

功能：
1. 下载测试文档（AI论文、博客等）
2. 使用embedding模型向量化
3. 加密存储到Milvus
4. 验证密态检索效果

使用：
    python e2e_test.py --api-key "your_openrouter_key" --download
"""

import os
import sys
import json
import time
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import argparse

# 添加当前目录到路径
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

from client import (
    EncryptedMilvusClient,
    DCPEConfig,
    PerformanceComparator
)

from dcpe import DCPEEncryptor, ContentEncryptor

try:
    from embedding import LocalEmbedder, OpenRouterEmbedder
    HAS_EMBEDDING = True
except ImportError:
    HAS_EMBEDDING = False
    print("[Warning] embedding模块不可用，使用模拟数据")


@dataclass
class Document:
    """文档类"""
    id: int
    title: str
    content: str
    source: str
    embedding: Optional[List[float]] = None


class DocumentDownloader:
    """文档下载器"""
    
    # 测试文档URL（可替换为真实的文档URL）
    TEST_DOCUMENTS = [
        {
            "title": "大模型安全实践白皮书",
            "content": """
            大模型安全建设的核心指导思想是以人为本，确保技术发展既符合伦理道德，
            又能为人类社会带来积极影响。这意味着在大模型的技术和应用过程中，
            始终将人的利益、需求和安全置于首位。
            
            数据安全是大模型应用的基础。在训练和推理过程中，需要：
            1. 保护训练数据的隐私性
            2. 防止模型泄露敏感信息
            3. 确保数据在传输和存储过程中的安全
            
            对抗攻击防护是另一个重要方面。大模型可能面临：
            - 提示词注入攻击
            - 对抗样本攻击
            - 数据投毒攻击
            
            需要采取多层次的防护措施来应对这些威胁。
            """,
            "source": "AI安全白皮书"
        },
        {
            "title": "RAG系统安全指南",
            "content": """
            检索增强生成(RAG)系统的安全性至关重要。RAG系统通过检索外部知识库
            来增强大模型的回答质量，但这也引入了新的安全风险。
            
            知识库安全是RAG系统的核心。需要注意：
            1. 访问控制：限制对知识库的未授权访问
            2. 数据加密：保护敏感知识内容
            3. 注入防护：防止恶意内容注入知识库
            
            向量检索安全同样重要。传统向量数据库存储明文向量，可能泄露语义信息。
            解决方案包括：
            - 使用DCPE等保序加密算法
            - 对向量进行差分隐私处理
            - 实施访问审计和监控
            
            端到端加密是最佳实践，确保数据在整个生命周期中都处于加密状态。
            """,
            "source": "RAG安全指南"
        },
        {
            "title": "向量数据库加密技术",
            "content": """
            向量数据库加密技术是保护AI系统数据安全的关键组件。传统的加密方法
            如AES只能加密标量数据，无法直接应用于向量。
            
            DCPE (Distance-Comparison-Preserving Encryption) 是一种专门为向量
            设计的加密方案，具有以下特性：
            
            1. 保序性：加密后的向量仍能进行相似度比较
            2. 安全性：提供语义级别的保护
            3. 高效性：加密开销可控，不显著影响检索性能
            
            Scale-And-Perturb是DCPE的核心算法：
            - 缩放(Scaling)：保持向量间的相对距离
            - 扰动(Perturbation)：添加随机噪声增强安全性
            
            实际应用中，需要权衡安全性和检索精度，选择合适的参数配置。
            """,
            "source": "向量数据库技术"
        },
        {
            "title": "AI伦理与隐私保护",
            "content": """
            人工智能的快速发展带来了诸多伦理和隐私挑战。在构建AI系统时，
            必须充分考虑伦理因素和隐私保护。
            
            隐私保护的核心原则：
            1. 最小化收集：只收集必要的数据
            2. 目的限制：数据只能用于声明的目的
            3. 存储限制：数据不应保留超过必要时间
            4. 安全保障：采取技术措施保护数据安全
            
            差分隐私是一种有效的隐私保护技术，通过添加精心设计的噪声来
            保护个体隐私，同时保持数据的统计特性。
            
            联邦学习是另一种保护隐私的方案，允许在不共享原始数据的情况下
            训练模型，特别适用于敏感数据的场景。
            """,
            "source": "AI伦理研究"
        },
        {
            "title": "大模型部署最佳实践",
            "content": """
            大模型的部署需要考虑性能、安全性和成本等多个方面。以下是一些
            最佳实践建议：
            
            性能优化：
            - 使用模型量化减少内存占用
            - 采用推理加速库提升吞吐量
            - 实现请求队列管理处理峰值
            
            安全部署：
            - 实施输入验证和过滤
            - 限制输出长度防止信息泄露
            - 部署访问控制和审计日志
            
            成本控制：
            - 使用缓存减少重复计算
            - 实施按需扩展策略
            - 监控资源使用优化配置
            
            监控和运维：
            - 实时监控系统性能
            - 设置告警阈值及时响应
            - 定期更新和打补丁
            """,
            "source": "MLOps实践"
        }
    ]
    
    def __init__(self, data_dir: str = "./data"):
        """
        初始化文档下载器
        
        Args:
            data_dir: 文档存储目录
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"[DocumentDownloader] 初始化完成:")
        print(f"  - 数据目录: {self.data_dir}")
    
    def get_test_documents(self) -> List[Document]:
        """获取测试文档"""
        documents = []
        
        for i, doc_data in enumerate(self.TEST_DOCUMENTS):
            doc = Document(
                id=i + 1,
                title=doc_data["title"],
                content=doc_data["content"].strip(),
                source=doc_data["source"]
            )
            documents.append(doc)
        
        print(f"[DocumentDownloader] 加载 {len(documents)} 个测试文档")
        
        return documents
    
    def save_documents(self, documents: List[Document]):
        """保存文档到本地"""
        for doc in documents:
            # 保存为JSON
            doc_file = self.data_dir / f"doc_{doc.id:03d}.json"
            
            with open(doc_file, 'w', encoding='utf-8') as f:
                json.dump({
                    "id": doc.id,
                    "title": doc.title,
                    "content": doc.content,
                    "source": doc.source
                }, f, ensure_ascii=False, indent=2)
        
        print(f"[DocumentDownloader] 保存 {len(documents)} 个文档到 {self.data_dir}")
    
    def load_documents(self) -> List[Document]:
        """从本地加载文档"""
        documents = []
        
        for doc_file in sorted(self.data_dir.glob("doc_*.json")):
            with open(doc_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                doc = Document(
                    id=data["id"],
                    title=data["title"],
                    content=data["content"],
                    source=data["source"]
                )
                documents.append(doc)
        
        print(f"[DocumentDownloader] 从本地加载 {len(documents)} 个文档")
        
        return documents


class EncryptedKnowledgeBase:
    """加密知识库"""
    
    def __init__(
        self,
        uri: str = "./knowledge_base.db",
        collection_name: str = "knowledge_base",
        dimension: int = 1024,
        embedder: Optional = None,
        key_id: str = "default_key",
        key_secret: str = "default_secret"
    ):
        """
        初始化加密知识库
        
        Args:
            uri: Milvus数据库URI
            collection_name: Collection名称
            dimension: 向量维度
            embedder: embedding客户端
            key_id: 加密密钥ID
            key_secret: 加密密钥
        """
        self.uri = uri
        self.collection_name = collection_name
        self.dimension = dimension
        self.embedder = embedder
        self.key_id = key_id
        self.key_secret = key_secret
        
        # 初始化配置
        self.config = DCPEConfig(
            dimension=dimension,
            scale=1000.0,
            beta=0.99
        )
        
        # 初始化加密客户端
        self.client = EncryptedMilvusClient(
            uri=uri,
            config=self.config,
            key_id=key_id,
            key_secret=key_secret
        )
        
        print(f"[EncryptedKnowledgeBase] 初始化完成:")
        print(f"  - URI: {uri}")
        print(f"  - Collection: {collection_name}")
        print(f"  - Dimension: {dimension}")
    
    def create_collection(self):
        """创建Collection"""
        self.client.create_collection(
            collection_name=self.collection_name,
            dimension=self.dimension
        )
        print(f"[EncryptedKnowledgeBase] Collection创建: {self.collection_name}")
    
    def add_documents(self, documents: List[Document]):
        """
        添加文档到知识库
        
        Args:
            documents: 文档列表
        """
        if not documents:
            print("[EncryptedKnowledgeBase] 没有文档可添加")
            return
        
        # 向量化文档
        if self.embedder:
            print(f"[EncryptedKnowledgeBase] 向量化 {len(documents)} 个文档...")
            texts = [doc.content for doc in documents]
            embeddings = self.embedder.embed_documents(texts)
            
            for doc, emb in zip(documents, embeddings):
                doc.embedding = emb
        else:
            print("[Warning] 未配置embedder，跳过向量化")
        
        # 插入数据
        print(f"[EncryptedKnowledgeBase] 插入 {len(documents)} 个文档...")
        data = []
        for doc in documents:
            item = {
                "id": doc.id,
                "title": doc.title,
                "content": doc.content,
                "source": doc.source,
                "metadata": json.dumps({
                    "title": doc.title,
                    "source": doc.source
                }, ensure_ascii=False)
            }
            
            if doc.embedding:
                item["vector"] = doc.embedding
            
            data.append(item)
        
        self.client.insert(
            collection_name=self.collection_name,
            data=data
        )
        
        print(f"[EncryptedKnowledgeBase] 成功插入 {len(documents)} 个文档")
    
    def search(
        self,
        query: str,
        limit: int = 3,
        decrypt: bool = True
    ) -> List[Dict[str, Any]]:
        """
        搜索知识库
        
        Args:
            query: 查询文本
            limit: 返回结果数量
            decrypt: 是否解密结果
            
        Returns:
            搜索结果列表
        """
        if not self.embedder:
            print("[Error] 未配置embedder，无法处理查询")
            return []
        
        # 向量查询
        print(f"[EncryptedKnowledgeBase] 处理查询: {query[:50]}...")
        query_embedding = self.embedder.embed_query(query)
        
        # 搜索
        if decrypt:
            results = self.client.search(
                collection_name=self.collection_name,
                data=[query_embedding],
                limit=limit,
                output_fields=["title", "content", "source", "metadata"]
            )
        else:
            results = self.client.search_raw(
                collection_name=self.collection_name,
                data=[query_embedding],
                limit=limit,
                output_fields=["title", "content", "source", "metadata"]
            )
        
        return results[0] if results else []
    
    def cleanup(self):
        """清理资源"""
        if self.client:
            self.client.close()
        print("[EncryptedKnowledgeBase] 资源已清理")


def run_e2e_test(
    api_key: Optional[str] = None,
    model: str = "BAAI/bge-m3",
    use_local: bool = False,
    dimension: int = 1024,
    n_docs: int = 5
):
    """运行端到端测试"""
    
    print("=" * 70)
    print("端到端测试：加密知识库构建与检索")
    print("=" * 70)
    
    # 1. 准备文档
    print("\n[1] 准备测试文档...")
    downloader = DocumentDownloader(data_dir="./test_data")
    documents = downloader.get_test_documents()[:n_docs]
    downloader.save_documents(documents)
    
    # 2. 创建embedding客户端
    print("\n[2] 创建embedding客户端...")
    embedder = None
    
    if use_local and HAS_EMBEDDING:
        try:
            embedder = LocalEmbedder(model=model)
            info = embedder.get_model_info()
            print(f"  模型: {info['model']}")
            print(f"  维度: {info['dimension']}")
            dimension = info['dimension']
        except Exception as e:
            print(f"  [Warning] 本地模型加载失败: {e}")
            print("  使用随机向量进行测试")
            embedder = None
    elif not use_local:
        if not api_key:
            api_key = os.getenv("OPENROUTER_API_KEY")
        
        if api_key and HAS_EMBEDDING:
            try:
                embedder = OpenRouterEmbedder(
                    api_key=api_key,
                    model=model
                )
                info = embedder.get_model_info()
                print(f"  模型: {info['model']}")
                print(f"  维度: {info['dimension']}")
                dimension = info['dimension']
            except Exception as e:
                print(f"  [Warning] OpenRouter模型加载失败: {e}")
                embedder = None
        else:
            print("  [Warning] 未配置embedding，使用随机向量")
    
    if not embedder:
        print("  使用随机向量进行测试")
    
    # 3. 创建加密知识库
    print("\n[3] 创建加密知识库...")
    kb = EncryptedKnowledgeBase(
        uri="./e2e_test.db",
        collection_name="test_kb",
        dimension=dimension,
        embedder=embedder,
        key_id="test_key_id",
        key_secret="test_key_secret_123456"
    )
    
    # 4. 构建知识库
    print("\n[4] 构建知识库...")
    kb.create_collection()
    kb.add_documents(documents)
    
    # 5. 测试检索
    print("\n[5] 测试检索...")
    test_queries = [
        "大模型安全的核心原则是什么？",
        "如何保护RAG系统的知识库安全？",
        "DCPE加密算法有什么特点？",
        "AI系统如何保护用户隐私？",
        "大模型部署有哪些最佳实践？"
    ]
    
    for query in test_queries:
        print(f"\n  查询: {query}")
        results = kb.search(query, limit=2)
        
        for i, res in enumerate(results):
            title = res.get("entity", {}).get("title", "Unknown")
            distance = res.get("distance", 0)
            print(f"    [{i+1}] {title} (相似度: {distance:.4f})")
    
    # 6. 清理
    print("\n[6] 清理...")
    kb.cleanup()
    
    # 清理测试数据
    import shutil
    if os.path.exists("./test_data"):
        shutil.rmtree("./test_data")
    if os.path.exists("./e2e_test.db"):
        os.remove("./e2e_test.db")
    
    print("\n" + "=" * 70)
    print("端到端测试完成!")
    print("=" * 70)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="端到端测试：加密知识库")
    parser.add_argument("--api-key", type=str, help="OpenRouter API密钥")
    parser.add_argument("--model", type=str, default="BAAI/bge-m3", help="Embedding模型")
    parser.add_argument("--local", action="store_true", help="使用本地模型")
    parser.add_argument("--dimension", type=int, default=4096, help="向量维度")
    parser.add_argument("--n-docs", type=int, default=5, help="测试文档数量")
    
    args = parser.parse_args()
    
    run_e2e_test(
        api_key=args.api_key,
        model=args.model,
        use_local=args.local,
        dimension=args.dimension,
        n_docs=args.n_docs
    )


if __name__ == "__main__":
    main()
