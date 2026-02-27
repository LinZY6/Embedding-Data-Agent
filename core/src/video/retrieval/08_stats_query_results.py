
import megfile
import os
import json
import pyarrow.parquet as pq
import pyarrow as pa
from collections import defaultdict


path = '/pfs/chenqianli/embedding_retrieval/output/video_query_prompt/sft_query_list_2000_embedding_with_labels.parquet'

if __name__ == '__main__':
    import pyarrow.parquet as pq

    with megfile.smart_open(path, 'rb') as f:
        table = pq.read_table(f)
        data = table.to_pylist()
    total_num = len(data)
    task_name = '20260117_multi_frame_embedding_retrieval'
    DATE = '20260120_SFT_key_frame'
    OUTPUT_DIR = f's3://multimodal2025-processed/cql_process/embedding_retrieval/{task_name}'
    root_dir = f'{OUTPUT_DIR}/retrieval/{DATE}/SFT_key_frame_retrieval_v2'
    
    path = '/pfs/lijundao/Task_20250120/output.jsonl'
    with megfile.smart_open(path, 'r') as f:
        ori_data = []
        for i, line in enumerate(f.readlines()):
            item = json.loads(line)
            ori_data.append(item['prompt'])
    
    
    for i in range(total_num):
        sample_dir = f'{root_dir}/sample_{i}'
        similar_parquet = f'{sample_dir}/topN_results/similar.parquet'
        print(f'Sample {i}: {similar_parquet}')
        with megfile.smart_open(similar_parquet, 'rb') as fsrc:
            table = pq.read_table(fsrc)
            num_rows = table.num_rows
            print(f'  Retrieved {num_rows} results.')
        data[i]['query_result_nums'] = num_rows
        data[i]['prompt'] = ori_data[i]
    
    
    save_path = f'/pfs/chenqianli/embedding_retrieval/output/video_query_prompt/sft_query_list_2000_embedding_with_result_stats.parquet'
    table = pa.Table.from_pylist(data)
    pq.write_table(table, save_path)
    print(f'Saved stats to {save_path}')
        