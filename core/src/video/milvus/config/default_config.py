# config.py
MILVUS_HOST = "milvus-5io9azu0hs-proxy.milvus-5io9azu0hs-hb-public.jvessel2.jdcloud.com"
MILVUS_PORT = "19530"
MILVUS_USER = "admin"
MILVUS_PASSWORD = "123456@Qwe"

DIM = 768
INDEX_TYPE = "IVF_PQ"
METRIC_TYPE = "IP"  # 向量已归一化，相当于 cosine

NLIST = 10000
PQ_M = 96
PQ_NBITS = 8

# 搜索参数
NPROBE = 128

# 拆分策略：例如按时间 10 个 Collection
# COLLECTION_NAMES = [f"vec_1b_part_{i:02d}" for i in range(50)]
COLLECTION_NAMES = [f"video_key_frame_vec_part_{i:02d}" for i in range(50)]

# 如果还按时间/业务再拆 Partition，可以类似定义：
PARTITIONS_PER_COLLECTION = ["p_2025_01", "p_2025_02"]