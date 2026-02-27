import megfile
from megfile import s3_listdir, s3_isdir
from collections import defaultdict
import os
import io
import numpy as np
import pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict
import json

def save_centroids_to_s3(centroids, s3_path):
    """将聚类中心保存到 S3"""
    buffer = io.BytesIO()
    np.save(buffer, centroids)
    with megfile.smart_open(s3_path, 'wb') as f:
        f.write(buffer.getvalue())

def load_centroids_from_s3(s3_path):
    """从 S3 加载聚类中心"""
    with megfile.smart_open(s3_path, 'rb') as f:
        buffer = io.BytesIO(f.read())
    return np.load(buffer)

def ray_aws_config_init():
    from .....api_key.api_keys import S3_ENVS
    config = {
        "PYTHONUNBUFFERED" : "1",
        "AWS_ACCESS_KEY_ID" : S3_ENVS['AWS_ACCESS_KEY_ID'],
        "AWS_SECRET_ACCESS_KEY" : S3_ENVS['AWS_SECRET_ACCESS_KEY'],
        "OSS_ENDPOINT" : 'https://s3.bj.bcebos.com',
        "ARROW_S3_ENDPOINT" : 'https://s3.bj.bcebos.com',
        "AWS_ENDPOINT_URL" : 'https://s3.bj.bcebos.com',
    }
    return config

def aws_config_init():
    from .....api_key.api_keys import S3_ENVS
    os.environ['AWS_ACCESS_KEY_ID'] = S3_ENVS['AWS_ACCESS_KEY_ID']
    os.environ['AWS_SECRET_ACCESS_KEY'] = S3_ENVS['AWS_SECRET_ACCESS_KEY']
    os.environ['OSS_ENDPOINT'] = 'https://s3.bj.bcebos.com'
    os.environ['ARROW_S3_ENDPOINT'] = 'https://s3.bj.bcebos.com'
    os.environ['AWS_ENDPOINT_URL'] = 'https://s3.bj.bcebos.com'

def list_s3_files(s3_dir: str) -> List[str]:
    """递归列出 S3 目录下所有文件"""
    files = []
    for entry in s3_listdir(s3_dir):
        path = f"{s3_dir.rstrip('/')}/{entry}"
        if s3_isdir(path):
            files.extend(list_s3_files(path))  # 递归
        else:
            files.append(path)
    return files

def get_batch_task_data(data, batch_size, task_idx = None):
    if task_idx is None:
        task_idx = 0
    record_count = 0
    idx_point = 0
    start = 0
    end = 0
    lance_paths = []
    for lance_info in data:
        lance_path = lance_info['lance_path']
        lance_paths.append(lance_path)
        num_records = lance_info['num_records']
        record_count += num_records
        while record_count >= batch_size:
            redundance = record_count - batch_size
            end = num_records - redundance
            yield {
                'task_idx' : task_idx,
                'lance_paths': lance_paths.copy(),
                'start': start,
                'end': end,
                'limit': batch_size
            }
            task_idx += 1
            lance_paths.clear()
            if redundance > 0:
                lance_paths.append(lance_path)
                start = end
            else:
                start = 0
            record_count = redundance
    if lance_paths:
        yield {
            'task_idx' : task_idx,
            'lance_paths': lance_paths.copy(),
            'start': start,
            'end': num_records,
            'limit': record_count
        }
    return None

import torch
import gc

def l2_normalize_torch(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    对最后一维做 L2 归一化。
    x: (..., dim)
    """
    norm = torch.norm(x, dim=-1, keepdim=True).clamp_min(eps)
    return x / norm

def mini_batch_kmeans_gpu(
    X,
    n_clusters: int = 5,
    batch_size: int = 1000,
    max_iters: int = 100,
    lr: float = 0.01,
    normalize: bool = True,
):
    """
    使用 GPU 进行 Mini-Batch K-Means 聚类，仅返回聚类中心。
    可选对输入和聚类中心做 L2 normalize（推荐用于 embedding）。

    Args:
        X: 输入数据，shape (n_samples, n_features)，numpy array / torch.Tensor
        n_clusters: 聚类数量
        batch_size: 每次采样的样本数
        max_iters: 最大迭代次数
        lr: 学习率（更新步长）
        normalize: 是否对 X 和 centroids 做 L2 归一化

    Returns:
        centroids: 聚类中心，numpy array，shape (n_clusters, n_features)
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 确保输入是 tensor，并移到 device
    if not isinstance(X, torch.Tensor):
        X = torch.as_tensor(X, dtype=torch.float32)
    else:
        X = X.detach().to(torch.float32)

    X = X.to(device)

    # 对输入做 L2 归一化（如果需要）
    if normalize:
        X = l2_normalize_torch(X)

    n_samples, n_features = X.shape

    # 初始化聚类中心：从数据中随机选 k 个点
    centroids = X[torch.randperm(n_samples, device=device)[:n_clusters]].clone()

    # 对初始中心再归一化一次（防止数值累积误差）
    if normalize:
        centroids = l2_normalize_torch(centroids)

    for _ in range(max_iters):
        # 随机采样一个 batch（注意可能 n_samples < batch_size）
        cur_bs = min(batch_size, n_samples)
        idx = torch.randint(0, n_samples, (cur_bs,), device=device)
        X_batch = X[idx]

        # 计算 batch 中每个样本到各个中心的距离
        dist = torch.cdist(X_batch, centroids)  # (cur_bs, n_clusters)

        # 最近中心
        closest = torch.argmin(dist, dim=1)     # (cur_bs,)

        # 更新统计
        X_sum = torch.zeros_like(centroids)     # (k, dim)
        counts = torch.zeros(n_clusters, device=device)

        X_sum.index_add_(0, closest, X_batch)
        counts.index_add_(0, closest, torch.ones(cur_bs, device=device))

        # 只对至少被分配到一个样本的中心做更新
        update_mask = counts > 0
        if update_mask.any():
            avg = X_sum[update_mask] / counts[update_mask].unsqueeze(1)
            centroids[update_mask] += lr * (avg - centroids[update_mask])

        # 每轮迭代后保持中心单位范数（如果 normalize=True）
        if normalize:
            centroids = l2_normalize_torch(centroids)

        # 释放中间变量
        del X_batch, dist, closest, X_sum, counts, update_mask
        if device.type == "cuda":
            torch.cuda.empty_cache()

    cpu_centroids = centroids.cpu().numpy().copy()
    del centroids, X
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return cpu_centroids

import numpy as np
import torch

def predict_labels(
    X,
    centroids,
    batch_size: int = 4096,
    use_gpu: bool = True,
    dtype: torch.dtype = torch.float16,  # torch.float32 / torch.float16 / torch.bfloat16
    normalize: bool = True,              # 是否对 X 和 centroids 做 L2 归一化
):
    """
    使用聚类中心预测标签（分批 + 可调精度 + 可选归一化）

    Args:
        X: 新数据，shape (n_samples, n_features)，list / numpy / torch
        centroids: 聚类中心，shape (n_clusters, n_features)
        batch_size: 每批处理的样本数
        use_gpu: 是否使用 GPU（如果可用）
        dtype: 计算使用的精度（torch.float32 / torch.float16 / torch.bfloat16）
        normalize: 是否对 X 和 centroids 做 L2 归一化（推荐用于 embedding）

    Returns:
        labels: numpy.ndarray, shape (n_samples,)
    """
    # 先在 CPU 上创建 tensor，用 float32 避免加载时精度损失
    if isinstance(X, torch.Tensor):
        X_cpu = X.detach().cpu().to(torch.float32)
    else:
        X_cpu = torch.as_tensor(X, dtype=torch.float32)

    if isinstance(centroids, torch.Tensor):
        C_cpu = centroids.detach().cpu().to(torch.float32)
    else:
        C_cpu = torch.as_tensor(centroids, dtype=torch.float32)

    # 归一化（在 CPU 上做一次即可）
    if normalize:
        X_cpu = l2_normalize_torch(X_cpu)
        C_cpu = l2_normalize_torch(C_cpu)

    n_samples = X_cpu.shape[0]
    labels = np.empty(n_samples, dtype=np.int64)

    # 设备选择
    if use_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # centroids 搬到目标设备，并转成目标精度
    C = C_cpu.to(device=device, dtype=dtype)

    start = 0
    while start < n_samples:
        end = min(start + batch_size, n_samples)
        xb = X_cpu[start:end].to(device=device, dtype=dtype)  # 当前 batch

        # 计算欧氏距离（如果已归一化，相当于余弦距离的单调变换）
        dist = torch.cdist(xb, C)  # (batch_size, n_clusters)

        # 最近中心的 index
        batch_labels = torch.argmin(dist, dim=1).cpu().numpy()
        labels[start:end] = batch_labels

        del xb, dist, batch_labels
        if device.type == "cuda":
            torch.cuda.empty_cache()

        start = end

    del X_cpu, C_cpu, C
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return labels

def build_index_and_search(embeddings, search_indices=None, k=50):
    import faiss
    # 1. 构建索引
    d = embeddings.shape[1]  # 向量维度
    res = faiss.StandardGpuResources()  # GPU 资源管理器
    index = faiss.IndexFlatIP(d)  # 这里用内积，相当于归一化后余弦相似度
    index = faiss.index_cpu_to_gpu(res, 0, index)
    # 2. 归一化（CLIP embedding 推荐先归一化）
    faiss.normalize_L2(embeddings)
    # 3. 添加数据到索引
    index.add(embeddings)
    # 4. 检索每个向量的最近邻（不包括自身）
    if search_indices is not None:
        if isinstance(search_indices[0], list):
            distances = []
            neighbors = []
            for search_batch in search_indices:
                search_embeddings = embeddings[search_batch[0] : search_batch[1]]
                d, n = index.search(search_embeddings, k)
                distances.append(d)
                neighbors.append(n)
            distances = np.vstack(distances)
            neighbors = np.vstack(neighbors)
        else:
            search_embeddings = embeddings[search_indices[0] : search_indices[1]]
            distances, neighbors = index.search(search_embeddings, k)
    else:
        distances, neighbors = index.search(embeddings, k)
    return distances, neighbors

def get_lance_filters() -> str:
    """Get filter for lance."""
    min_width_filter = 256
    min_height_filter = 256
    min_duration_filter = 3
    max_duration_filter = 20
    min_frames_filter = 33
    # min_laplace_filter = 3.0
    # min_dover_filter = 3.0
    # min_motion_filter = 0.5
    # min_width_filter = config_loader._get_config_value(self._task_name).get('min_width_filter')
    width_filter = f'width >= {min_width_filter}'
    # min_height_filter = config_loader._get_config_value(self._task_name).get('min_height_filter')
    height_filter = f'height >= {min_height_filter}'
    # min_duration_filter = config_loader._get_config_value(self._task_name).get('min_duration_filter')
    # max_duration_filter = config_loader._get_config_value(self._task_name).get('max_duration_filter')
    duration_filter = f'duration - high_quality_frame_index / fps >= {min_duration_filter} AND \
                        duration - high_quality_frame_index / fps <= {max_duration_filter}'
    # min_frames_filter = config_loader._get_config_value(self._task_name).get('min_frames_filter')
    frames_filter = f'end_frame - start_frame - high_quality_frame_index >= {min_frames_filter}'
    # min_laplace_filter = config_loader._get_config_value(self._task_name).get('min_laplace_filter')
    # laplace_filter = f'tag_laplace_score >= {min_laplace_filter}'
    # min_dover_filter = config_loader._get_config_value(self._task_name).get('min_dover_filter')
    # dover_filter = f'quality_score_dover >= {min_dover_filter}'
    # min_motion_filter = config_loader._get_config_value(self._task_name).get('min_motion_filter')
    # motion_filter = f'motion_score_raft >= {min_motion_filter}'
    # border_filter = f'tag_exist_border == false'
    
    filters = ' AND '.join(
        [
            width_filter, height_filter, duration_filter, frames_filter
        ]
    )
    # TODO: Add other filter
    return filters

def build_index_and_search_cpu(embeddings, search_embeddings=None, k=50):
    import faiss
    # 1. 构建索引
    d = embeddings.shape[1]  # 向量维度
    index = faiss.IndexFlatIP(d)  # 这里用内积，相当于归一化后余弦相似度
    # 2. 归一化（CLIP embedding 推荐先归一化）
    faiss.normalize_L2(embeddings)
    # 3. 添加数据到索引
    index.add(embeddings)
    # 4. 检索每个向量的最近邻（不包括自身）
    if search_embeddings is not None:
        faiss.normalize_L2(search_embeddings)
        distances, neighbors = index.search(search_embeddings, k)
    else:
        distances, neighbors = index.search(embeddings, k)
    return distances, neighbors

def _read_single_parquet(path):
    try:
        if path.endswith('.parquet'):
            with megfile.smart_open(path, 'rb') as f:
                table = pq.read_table(f)
                return table.to_pylist()
        elif path.endswith('.json'):
            with megfile.smart_open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            print(f"Unsupported file format for {path}", flush=True)
            return []
    except Exception as e:
        print(f"Error reading {path}: {str(e)}", flush=True)
        return []

def mt_load_data(paths: List[str], max_workers: int = 8) -> List[Dict]:
    """高效并发加载多个 Parquet 文件的数据"""
    labels_data = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_path = {executor.submit(_read_single_parquet, path): path for path in paths}
        for future in as_completed(future_to_path):
            data = future.result()
            if data:
                labels_data.extend(data)
    return labels_data