from transformers import CLIPProcessor, CLIPModel
from transformers.image_utils import load_image
import torch
from collections import defaultdict
import os
import numpy as np
import json
from utils import load_centroids_from_s3, predict_labels, build_index_and_search_cpu, list_s3_files, mt_load_data

def generate_text_embeddings(texts, model, processor):
    """
    生成文本的 CLIP embeddings。

    参数:
        texts (List[str]): 输入文本列表。

    返回:
        torch.Tensor: 文本 embeddings，形状为 (batch_size, embedding_dim)。
    """
    text_kwargs = {
        "padding": "max_length",
        "max_length": 77,
        "truncation": True,  # 建议加上
    }

    # 文本预处理
    inputs = processor(
        text=texts,
        return_tensors="pt",  # 返回 PyTorch 的 Tensor
        text_kwargs=text_kwargs,
    )

    # 模型前向传播，生成文本 embeddings
    with torch.no_grad():
        outputs = model.get_text_features(**inputs)  # 仅计算文本 embeddings

    return outputs


if __name__ == "__main__":
    # 输入文本
    import megfile
    import pyarrow.parquet as pq
    import pyarrow as pa

    parquet_file = '/pfs/chenqianli/embedding_retrieval/output/video_query_prompt/balanced_v2_merged_caption_and_baike_with_desc_embed_label_top128.parquet'
    with megfile.smart_open(parquet_file, 'rb') as f:
        table = pq.read_table(f)
        data = table.to_pylist()
    
    chunk_size = 100_000
    for i in range(0, len(data), chunk_size):
        chunk = data[i:i+chunk_size]
        output_path = f'/pfs/chenqianli/embedding_retrieval/output/video_query_prompt/balanced_v2/balanced_v2_merged_caption_and_baike_with_desc_embed_label_top128_chunk_{i//chunk_size}.parquet'
        chunk_table = pa.Table.from_pylist(chunk)
        with megfile.smart_open(output_path, 'wb') as f:
            pq.write_table(chunk_table, f)
        print(f'Wrote chunk {i//chunk_size} to {output_path}')