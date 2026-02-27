
import megfile
import pyarrow.parquet as pq
import pyarrow as pa
import numpy as np
from megfile import S3Path, s3_copy, s3_listdir, s3_isdir
import os
from utils import load_centroids_from_s3, predict_labels, build_index_and_search_cpu, save_centroids_to_s3

def extract_redup_group(neighbors, distances, threshold, labels_data):
    visited = set()
    groups = []
    n_images = len(neighbors)
    for idx in range(n_images):
        if idx in visited:
            continue
        visited.add(idx)
        group = [idx]
        for jdx in range(len(neighbors[idx])):
            neighbor_idx = neighbors[idx][jdx]
            distance = distances[idx][jdx]
            if distance > threshold:
                if neighbor_idx not in visited:
                    group.append(neighbor_idx)
                    visited.add(neighbor_idx)
            else:
                break  # 因为是按距离排序的，后面的距离会更小，直接跳出
        if len(group) > 1:
            group = [(int(idx), labels_data[idx]) for idx in group]
            groups.append(group)
    return groups

if __name__ == '__main__':
    parquet_file = '/pfs/chenqianli/embedding_retrieval/output/video_query_prompt/balanced_v4_merged_caption_and_baike_with_desc_embed_label_top128.parquet'
    # with megfile.smart_open(parquet_file, 'wb') as f:
    #     table = pa.Table.from_pylist(data)
    #     pq.write_table(table, f)
    with megfile.smart_open(parquet_file, 'rb') as f:
        table = pq.read_table(f)
        data = table.to_pylist()
        embeddings = [item['embedding'] for item in data if item['embedding'] != None]
        embeddings = np.asarray(embeddings, dtype=np.float32)
        save_path_distance = '/pfs/chenqianli/embedding_retrieval/output/video_query_prompt/balanced_v4_distance.npy'
        save_path_neighbors = '/pfs/chenqianli/embedding_retrieval/output/video_query_prompt/balanced_v4_neighbors.npy'
        if os.path.exists(save_path_distance) and os.path.exists(save_path_neighbors):
            with megfile.smart_open(save_path_distance, 'rb') as f:
                distances = np.load(f)
            with megfile.smart_open(save_path_neighbors, 'rb') as f:
                neighbors =  np.load(f)
            print("Loaded precomputed distances and neighbors")
        else:
            distances, neighbors = build_index_and_search_cpu(embeddings, None, k=128)
            with megfile.smart_open(save_path_distance, 'wb') as f:
                np.save(f, distances)
            with megfile.smart_open(save_path_neighbors, 'wb') as f:
                np.save(f, neighbors)
        print("Calculated distances and neighbors")
        groups = extract_redup_group(neighbors, distances, 0.95, data)
        print("Extracted redundancy groups")
        print(' groups size:', len(groups))
        redup_num = sum([len(group) for group in groups])
        print(' total redundancy items:', redup_num)