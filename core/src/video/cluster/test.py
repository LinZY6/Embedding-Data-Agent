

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
    path = 's3://multimodal2025-processed/cql_process/embedding_retrieval/20260117_multi_frame_embedding_retrieval/video_embedding/20260117_sft_multishot_v2/embedding_info_0.parquet'
    with megfile.smart_open(path, 'rb') as f:
        table = pq.read_table(f)
        data = table.to_pydict()
        import pdb; pdb.set_trace()
    print(len(data))
    # path = '/pfs2/tianxuchun/datapack/t2v_480p_epoch1_20251202_v3.json'
    # with megfile.smart_open(path, 'r') as f:
    #     data = json.load(f)
    # print(len(data))
    # import pdb; pdb.set_trace()
    # path = '/pfs2/tianxuchun/datapack/pack_left/t2v_256p_pack_left_1230.json'
    # with megfile.smart_open(path, 'r') as f:
    #     data = json.load(f)
    #     import pdb; pdb.set_trace()

    # path = '/pfs/chenqianli/embedding_retrieval/output/stats/deduped_and_resample_stats.csv'
    # with megfile.smart_open(path, 'r') as f:
    #     lines = f.readlines()
    #     all_num = 0
    #     for line in lines[1:]:
    #         # print(line.strip())
    #         label, cluster_cnt, resample_cnt = line.strip().split(',')
    #         all_num += int(cluster_cnt)
    #     print(all_num)
    #     print(len(lines))
    #     import pdb; pdb.set_trace()