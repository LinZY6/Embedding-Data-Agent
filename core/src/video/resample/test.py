

import megfile
import pyarrow.parquet as pq
import pyarrow as pa
import numpy as np
from megfile import S3Path
from typing import List
from collections import defaultdict
import os
import json
import megfile  
from .....api_key.api_keys import S3_ENVS
os.environ['AWS_ACCESS_KEY_ID']     = S3_ENVS['AWS_ACCESS_KEY_ID']
os.environ['AWS_SECRET_ACCESS_KEY'] = S3_ENVS['AWS_SECRET_ACCESS_KEY']
os.environ['OSS_ENDPOINT']          = S3_ENVS['OSS_ENDPOINT']
os.environ['ARROW_S3_ENDPOINT'] = 'https://s3.bj.bcebos.com'
os.environ['AWS_ENDPOINT_URL'] = 'https://s3.bj.bcebos.com'

if __name__ == '__main__':
    # path = 's3://multimodal2025-processed/cql_process/embedding_retrieval/20251225_multi_frame_embedding_retrieval/cluster_classify/20251226_v0.0.2/deduped_classify_k100_t0.98/label_1/deduped_classify.parquet'
    # with megfile.smart_open(path, 'rb') as f:
    #     table = pq.read_table(f)
    #     data = table.to_pylist()
    #     import pdb; pdb.set_trace()
    #     data = table.to_pydict()
    # print(len(data))
    # path = 's3://multimodal2025-processed/cql_process/embedding_retrieval/20251225_key_frame_embedding_retrieval/redup_threshold/20251226_v0.0.2/redup_threshold-0.98/label_0/redup_data.json'
    # with megfile.smart_open(path, 'r') as f:
    #     data = json.load(f)
    # print(len(data))
    # import pdb; pdb.set_trace()


    # from redis_client import RedisClient
    # redis_info = {
    #     'redis_url': 'redis://redis.hskwzhzeeifh.scs.bj.baidubce.com/1',
    #     'redis_password': '123456qwe',
    #     'max_pool_size': 100
    # }
    # redis_client = RedisClient(redis_info)
    # print(redis_client._rpop('s3://video-train/lance/t2v_256p_epoch2_supp_1/animation_20251206/20251212/278267dc-9187-4dba-ab15-58ae95269ed2_1765509489.lance'))
    # 清空当前数据库
    # def clear_current_db():
    #     try:
    #         redis_client._redis_client.flushdb()  # 使用 Redis 的 `FLUSHDB` 命令清空当前 DB
    #         print("Current database has been cleared.")
    #     except Exception as e:
    #         print(f"An error occurred while clearing the database: {e}")

    # # 执行删除操作
    # clear_current_db()
    # 替代 FLUSHDB 的清空方法
    # def clear_current_db_manually(redis_client):
    #     try:
    #         cursor = '0'
    #         while cursor != '0':  # 当 cursor 不为 0 时，继续扫描
    #             cursor, keys = redis_client._redis_client.scan(cursor=cursor, count=1000)  # 每次最多扫描 1000 个 Key
    #             if keys:
    #                 redis_client.delete(*keys)  # 删除这些 Key
    #         print("Current database has been cleared (manually).")
    #     except Exception as e:
    #         print(f"An error occurred while clearing the database: {e}")

    # # 执行清空逻辑
    # clear_current_db_manually(redis_client)
    # lance_path = 's3://video-train/lance/t2v_256p_epoch2_supp_2_new/youtube_20251212/20251225/2ae923ed-3e43-414b-bc4f-33ecc8e8c400_1766597573.lance'
    # embedding_path = 's3://multimodal2025-processed/cql_process/embedding_retrieval/20251225_multi_frame_embedding_retrieval/video_embedding/20251228/embedding_info_100.parquet'
    # with megfile.smart_open(embedding_path, 'rb') as f:
    #     table = pq.read_table(f)
    #     data = table.to_pylist()
    #     for i, item in enumerate(data):
    #         if 't2v_256p_epoch2_supp_2_new' in item['lance_path']:
    #             if item['rowid'] < 40000:
    #                 continue
    #             # import pdb; pdb.set_trace()    
    #             print(i, item['lance_path'], item['rowid'], item['uuid'])
    # print(len(data))
    
    # path = '/pfs/lijundao/Task_20250115/merged_LLM_labels_final_with_examples.csv'
    # with megfile.smart_open(path, 'r') as f:
    #     import csv
    #     reader = csv.DictReader(f)
    #     data = []
    #     for row in reader:
    #         import pdb; pdb.set_trace()
    #         data.append(row)
    #     print(len(data))
  
    # path = '/pfs/shaonan/projects/vid_retag/output/20M_video_sample_weights/sft_20M_video_sample_scores_alpha1_beta0.5.jsonl'
    # with megfile.smart_open(path, 'r') as f:
    #     data = []
    #     for line in f:
    #         data.append(json.loads(line))
    #     print(len(data))
    #     import pdb; pdb.set_trace()

    path = '/pfs/shaonan/projects/vid_retag/output/20M_video_sample_weights/sft_20M_video_sample_scores_alpha1_beta0.5.jsonl'
    with megfile.smart_open(path, 'r') as f:
        data = []
        for line in f:
            data.append(json.loads(line))
        print(len(data))
        import pdb; pdb.set_trace()