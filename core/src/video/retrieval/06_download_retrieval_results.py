
import os
from megfile import s3_copy
import megfile
import pyarrow.parquet as pq
import json
from collections import defaultdict
import random


from .....api_key.api_keys import S3_ENVS
os.environ['AWS_ACCESS_KEY_ID'] = S3_ENVS['AWS_ACCESS_KEY_ID']
os.environ['AWS_SECRET_ACCESS_KEY'] = S3_ENVS['AWS_SECRET_ACCESS_KEY']
os.environ['OSS_ENDPOINT'] = S3_ENVS['OSS_ENDPOINT']
os.environ['ARROW_S3_ENDPOINT'] = 'https://s3.bj.bcebos.com'
os.environ['AWS_ENDPOINT_URL'] = 'https://s3.bj.bcebos.com'

if __name__ == '__main__':
    path = 's3://multimodal2025-processed/cql_process/embedding_retrieval/20260117_multi_frame_embedding_retrieval/retrieval/20260120_SFT_key_frame/SFT_key_frame_retrieval_v2'
    
    
    root_dir = '/pfs/chenqianli/embedding_retrieval/output/video_query_prompt/SFT_key_frame_retrieval_v2'
    sample_num = 2646
    
    random.seed(42)
    selected_indices = random.sample(range(sample_num), 20)
    
    ori_data = defaultdict(str)
    ori_data_path = '/pfs/lijundao/Task_20250120/output.jsonl'
    with megfile.smart_open(ori_data_path, 'r') as f:
        for i, line in enumerate(f.readlines()):
            data = json.loads(line)
            ori_data[i] = data['prompt']

    for i in selected_indices:
        sample_dir = f'{path}/sample_{i}'
        similar_parquet = f'{sample_dir}/topN_results/similar.parquet'
        
        # save_path = f'{save_dir}/similar.parquet'
        # with megfile.smart_open(similar_parquet, 'rb') as fsrc, megfile.smart_open(save_path, 'wb') as fdst:
        #     fdst.write(fsrc.read())

        with megfile.smart_open(similar_parquet, 'rb') as fsrc:
            table = pq.read_table(fsrc)
            data = table.to_pylist()
            # cn_caption = data[0]['cn_caption']
            save_dir = f'{root_dir}/sample_{i}'
            save_path = f'{save_dir}/similar.json'
            
            prompt = ori_data.get(i, "N/A")
            # data['ori_prompt'] = prompt
            # import pdb; pdb.set_trace()
            with megfile.smart_open(save_path, 'w') as fdst:
                json.dump(data, fdst)
            
            prompt_path = f'{save_dir}/ori_prompt.txt'
            with megfile.smart_open(prompt_path, 'w') as fdst:
                fdst.write(prompt)
            # megfile.fs_rename(old_path, new_path)
            # fdst.write(data)