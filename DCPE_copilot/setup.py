"""
Encrypted Milvus 安装配置

pip install -e .
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="encrypted-milvus",
    version="1.0.0",
    author="Encrypted Milvus Team",
    description="透明加密的Milvus客户端，支持DCPE向量加密和AES内容加密",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/encrypted-milvus/encrypted-milvus",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Security :: Cryptography",
    ],
    python_requires=">=3.9",
    install_requires=[
        "pymilvus>=2.5.0",
        "numpy>=1.20.0",
        "cryptography>=3.0.0",
        "requests>=2.25.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
        ],
        "local-embedding": [
            "sentence-transformers>=2.2.0",
        ],
    },
    keywords=[
        "milvus",
        "vector-database",
        "encryption",
        "dcpe",
        "rag",
        "embedding",
        "security",
        "privacy",
    ],
    project_urls={
        "Bug Reports": "https://github.com/encrypted-milvus/encrypted-milvus/issues",
        "Source": "https://github.com/encrypted-milvus/encrypted-milvus",
        "Documentation": "https://github.com/encrypted-milvus/encrypted-milvus#readme",
    },
)
