import os
# 环境变量
os.environ["HF_HOME"] = "/pfs/chenqianli/.cache/huggingface"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_CACHE"] = "/pfs/chenqianli/.cache/huggingface/transformers"
proxy_url = "http://10.184.64.107:18000"
os.environ["http_proxy"] = proxy_url
os.environ["https_proxy"] = proxy_url

from transformers import CLIPProcessor, CLIPModel
from transformers.image_utils import load_image
import torch
from collections import defaultdict
import numpy as np
from megfile import S3Path, s3_copy
from utils import load_centroids_from_s3, predict_labels, build_index_and_search_cpu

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

def load_desc_data(path):
    if path.endswith('.parquet'):
        with megfile.smart_open(path, 'rb') as f:
            table = pq.read_table(f)
            data = table.to_pydict()
            description_en = data['description_en']
            texts = [desc['video_caption_04b'] for desc in description_en if desc['video_caption_04b'] != None]
    elif path.endswith('.csv'):
        import csv
        with megfile.smart_open(path, 'rt') as f:
            reader = csv.DictReader(f)
            data = {field: [] for field in reader.fieldnames}
            texts = []
            for row in reader:
                for field in reader.fieldnames:
                    data[field].append(row[field])
                    if field == '描述':
                        texts.append(row[field])
    elif path.endswith('.jsonl'):
        import json
        data = defaultdict(list)
        texts = []
        with megfile.smart_open(path, 'rt') as f:
            for line in f:
                item = json.loads(line)
                data['idx'].append(item['idx'])
                data['short_prompt'].append(item['short_prompt'])
                texts.append(item['short_prompt'])
    elif path.endswith('.json'):
        import json
        # 初始化
        data = defaultdict(list)
        texts = []
        idx_counter = 0
        with megfile.smart_open(path, 'rt') as f:
            # 1. 加载整个 JSON 列表
            try:
                items = json.load(f)
            except json.JSONDecodeError as e:
                print(f"解析 JSON 失败: {e}")
                return None, None
            # 2. 遍历每个运动分类
            for entry in items:
                sport_name = entry.get('sport', 'unknown')
                prompts = entry.get('prompts', [])
                # 3. 遍历该运动下的所有 prompt
                for prompt in prompts:
                    # 填充 data 字典
                    data['idx'].append(idx_counter)
                    data['short_prompt'].append(prompt)
                    # 填充文本列表
                    texts.append(prompt)
                    # 更新索引
                    idx_counter += 1
    else:
        raise ValueError("Unsupported file format")
    return data, texts

if __name__ == "__main__":
    # 输入文本
    import megfile
    import pyarrow.parquet as pq
    import pyarrow as pa

    # parquet_file = '/pfs/chenqianli/embedding_retrieval/output/video_query_prompt/filtered_sports_words_lite.parquet'
    # parquet_file = '/pfs/chenqianli/embedding_retrieval/output/video_query_prompt/filtered_sports_words_lite_100.parquet'

    # json_path = '/pfs/shuailu/code/github/XVideo-Bamboo-Tag/quality_assess/bad_prompts.jsonl'
    save_path = '/pfs/lijundao/workspace/Semi_Automatic_Data_Processing/output/video_query_prompt/sports_prompt_embedding.parquet'
    if True:
        # path = '/pfs/chenqianli/embedding_retrieval/output/video_query_prompt/duomi_query_prompt.csv'
        path = '/pfs/lijundao/Task_20250120/output.jsonl'
        path = '/pfs/lijundao/workspace/file_dir/sport_prompts.json'
        data, texts = load_desc_data(path)

        print(f"Loaded {len(texts)} captions from {path}")
        # 加载 CLIP 模型和处理器
        model_name = "openai/clip-vit-large-patch14-336"
        model = CLIPModel.from_pretrained(model_name, local_files_only=True)  # 强制使用本地文件
        processor = CLIPProcessor.from_pretrained(model_name, local_files_only=True)  # 强制使用本地文件
        text_embeddings = generate_text_embeddings(texts, model, processor).cpu().detach().numpy()
        print("Text Embeddings Shape:", len(text_embeddings), len(text_embeddings[0]))  # 输出 embeddings 的形状
        data['embedding'] = text_embeddings.tolist()

        # os.makedirs(save_path, exist_ok=True)
        with megfile.smart_open(save_path, 'wb') as f:
            import pyarrow as pa
            import pyarrow.parquet as pq
            table = pa.Table.from_pydict(data)
            pq.write_table(table, f)
        print(f"Saved embeddings to {save_path}")
    else:
        print(f"Embeddings already exist at {save_path}, skipping generation.")
        with megfile.smart_open(save_path, 'rb') as f:
            import pyarrow.parquet as pq
            table = pq.read_table(f)
            data = table.to_pydict()

    all_embeddings = data['embedding']

    labels_type = 'topN' # top1 topN
    cluster_center_path = 's3://multimodal2025-processed/cql_process/embedding_retrieval/20260205_mixed_dataset_embedding_retrieval/cluster_model/20260205_sports_retrieval/final_cluster_centroids.npy'
    print('load cluster centers')
    cluster_center = load_centroids_from_s3(cluster_center_path)
    print("Cluster Centers Shape:", cluster_center.shape)

    labels = []
    chunk_size = 10000

    for i in range(0, len(all_embeddings), chunk_size):
        batch_embeddings = all_embeddings[i:i+chunk_size]
        if labels_type == 'top1':
            batch_labels = predict_labels(batch_embeddings, cluster_center)
            labels.extend(batch_labels)
        elif labels_type == 'topN':
            distances, neighbors = build_index_and_search_cpu(cluster_center, np.asarray(batch_embeddings), k=128)
            for m in range(neighbors.shape[0]):
                batch_labels = []
                for n in range(neighbors.shape[1]):
                    idx = int(neighbors[m][n])
                    distance = float(distances[m][n])
                    if idx == -1:
                        continue
                    batch_labels.append(idx)
                labels.append(batch_labels)

    print("Predicted Labels num:", len(labels))
    data['labels'] = labels
    save_table = pa.Table.from_pydict(data)
    save_path = save_path.replace('.parquet', '_with_labels.parquet')
    with megfile.smart_open(save_path, 'wb') as f:
        pq.write_table(save_table, f)
    print(f"Saved video embeddings with labels to {save_path}")