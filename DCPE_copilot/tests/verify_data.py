
import sys
import os
sys.path.insert(0, '/root/encrypted_milvus')
from client import EncryptedMilvusClient, DCPEConfig

def verify_data():
    config = DCPEConfig(dimension=4096, scale=1000.0, beta=0.99)
    client = EncryptedMilvusClient(
        uri="./e2e_test.db",
        config=config,
        key_id="test_key_id",
        key_secret="test_key_secret_123456"
    )
    
    res = client.client.query(
        collection_name="test_kb",
        filter="",
        output_fields=["count(*)"]
    )
    print(f"Data count: {res}")
    client.close()

if __name__ == "__main__":
    verify_data()
