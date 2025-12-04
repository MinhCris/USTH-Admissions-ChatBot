from pymilvus import MilvusClient, DataType

CLUSTER_ENDPOINT = "YOUR_CLUSTER_ENDPOINT"
TOKEN = "beb92f486d1ea76edebab6f30908779df31bf3f9a3f07f6c035c9cc63a0eced172fef5507eee04681852b90e7c2d5d2fb39bd676" 
# A valid token could be either
# - An API key, or 
# - A colon-joined cluster username and password, as in `user:pass`

# 1. Set up a Milvus client
# client = MilvusClient(
#     uri=CLUSTER_ENDPOINT,
#     token=TOKEN 
# )

from pymilvus import MilvusClient

milvus_client = MilvusClient(uri="./milvus_demo.db")

collection_name = "my_rag_collection"