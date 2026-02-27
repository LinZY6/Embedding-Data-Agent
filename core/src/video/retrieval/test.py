


# path = '/pfs/chenqianli/embedding_retrieval/output/video_query_prompt/duomi_query_prompt_duomi_with_labels.parquet'

# if __name__ == '__main__':
#     import megfile
#     import json
#     import pyarrow as pa
#     import pyarrow.parquet as pq
    
#     with megfile.smart_open(path, 'rb') as f:
#         table = pq.read_table(f)
#         data = table.to_pydict()    
        
#         data['caption'] = data['描述']
#         del data['描述']
        
#     table = pa.Table.from_pydict(data)
#     with megfile.smart_open(path, 'wb') as f:
#         pq.write_table(table, f)

if __name__ == '__main__':
    import megfile
    import json
    path = '/pfs/shaonan/projects/vid_retag/output/retrieve/bad_prompts_retrieved_videos_0121_top5cat_top50vid_threshold_0.5.json'
    
    with megfile.smart_open(path, 'r') as f:
        data = json.load(f)
        import pdb; pdb.set_trace()