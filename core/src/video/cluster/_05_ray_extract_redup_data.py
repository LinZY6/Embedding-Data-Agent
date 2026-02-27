import sys
import os
import tempfile
from cv2 import threshold
import megfile
from megfile import S3Path, s3_copy, s3_listdir, s3_isdir
from collections import defaultdict, deque
import ray
import datetime
from typing import Dict, Any, Tuple, Optional, List
import json
import numpy as np
import logging
from typing import BinaryIO, cast
import shutil
from concurrent.futures import ThreadPoolExecutor
import time
import pyarrow.parquet as pq
import pyarrow as pa
from tqdm import tqdm
from ray.experimental import tqdm_ray
from ray.util.placement_group import placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
import concurrent
import concurrent.futures
import random
from .utils import list_s3_files
logger = logging.getLogger(__name__)
from .....api_key.api_keys import S3_ENVS
os.environ['AWS_ACCESS_KEY_ID']     = S3_ENVS['AWS_ACCESS_KEY_ID']
os.environ['AWS_SECRET_ACCESS_KEY'] = S3_ENVS['AWS_SECRET_ACCESS_KEY']
os.environ['OSS_ENDPOINT']          = S3_ENVS['OSS_ENDPOINT']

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

def load_data(paths: str, cluster_key) -> List[Dict]:
    """加载单个 Parquet 文件的数据"""
    labels_data = []
    if isinstance(paths, str):
        paths = [paths]
    for path in paths:
        try:
            if not path:
                continue
            if path.endswith('.json'):
                with megfile.smart_open(path, 'r') as f:
                    data = json.load(f)
            else:
                table = pq.read_table(path)
                data = table.to_pylist()
                for item in data:
                    if cluster_key in item:
                        del item[cluster_key] # 删除 embedding，减小存储空间
            labels_data.extend(data)
        except Exception as e:
            print(f"Error reading {path}: {str(e)}", flush=True)
    return labels_data

@ray.remote
class ProgressReporter:
    """集中式进度报告器"""
    def __init__(self, total_tasks: int):
        self.total_tasks = total_tasks
        self.completed_tasks = 0
        self.failed_tasks = 0
        self.processing_tasks = {}
        self.start_time = time.time()

    def report_start(self, task_id: str, tar_path_batch_size: int):
        """报告任务开始"""
        self.processing_tasks[task_id] = {
            'tar_path_batch_size': tar_path_batch_size,
            'start_time': time.time(),
            'status': 'processing'
        }
        return True

    def report_complete(self, task_id: str, success: bool, message: str):
        """报告任务完成"""
        if task_id in self.processing_tasks:
            task_info = self.processing_tasks[task_id]
            task_info['end_time'] = time.time()
            task_info['duration'] = task_info['end_time'] - task_info['start_time']
            task_info['status'] = 'completed' if success else 'failed'
            task_info['message'] = message
            
            if success:
                self.completed_tasks += 1
            else:
                self.failed_tasks += 1
                
            del self.processing_tasks[task_id]
        return True
    
    def get_progress(self):
        """获取当前进度"""
        elapsed_time = time.time() - self.start_time
        completed = self.completed_tasks + self.failed_tasks
        remaining = self.total_tasks - completed
        
        if completed > 0:
            avg_time = elapsed_time / completed
            eta = avg_time * remaining
        else:
            eta = 0
            
        return {
            'total': self.total_tasks,
            'completed': self.completed_tasks,
            'failed': self.failed_tasks,
            'processing': len(self.processing_tasks),
            'remaining': remaining,
            'elapsed_time': elapsed_time,
            'eta': eta,
            'progress_percentage': (completed / self.total_tasks * 100) if self.total_tasks > 0 else 0
        }
    
    def get_processing_tasks(self):
        """获取正在处理的任务列表"""
        return list(self.processing_tasks.values())


@ray.remote(num_cpus=1)
class TarProcessor:
    """改进的 Ray Actor，支持进度报告"""
    
    def __init__(self, worker_id: int, progress_reporter: ray.ObjectRef, threshold: float = 0.985, output_dir: str = '', cluster_key:str = 'tag_embedding_vclip'):
        """初始化处理器"""
        self.worker_id = worker_id
        self.progress_reporter = progress_reporter
        self.threshold = threshold
        self.output_dir = output_dir
        self.cluster_key = cluster_key

    def process_tar_file(self, task_id: str, tasks: List[Tuple[int, str, str]]) -> Tuple[bool, str]:
        """处理单个 TAR 文件，带进度报告"""
        try:
            # 报告开始处理
            ray.get(self.progress_reporter.report_start.remote(task_id, 0))
            start_time = time.time()
            processed_count = 0
            skipped_count = 0
            before_images_count = 0
            after_keys_count = 0
            after_images_count = 0

            for label_idx, distance_neighbors_dir, cluster_classify_dir, old_deduped_dir in tasks:
                try:
                    save_path = f'{self.output_dir}/label_{label_idx}/redup_data.json'
                    # if S3Path(save_path).exists():
                    #     print(f"Worker {self.worker_id}: Output file {save_path} already exists. Skipping.", flush=True)
                    #     skipped_count += 1
                    #     continue

                    path_distance = f'{distance_neighbors_dir}/distance.npy'
                    path_neighbors = f'{distance_neighbors_dir}/neighbors.npy'
                    # if not S3Path(path_distance).exists() and not S3Path(path_neighbors).exists():
                    #     print(f"Worker {self.worker_id}: Output files {path_distance} not exist. Skipping.", flush=True)
                    #     continue

                    classify_data_path = f'{cluster_classify_dir}/merged_classify.parquet'
                    old_dedup_file_path = f'{old_deduped_dir}/deduped_classify.parquet' if old_deduped_dir else None
                    cluster_data = load_data([classify_data_path, old_dedup_file_path], self.cluster_key)
                    print(f"Worker {self.worker_id}: Total records loaded: {len(cluster_data)}", flush=True)
                    if len(cluster_data) == 0:
                        print(f"Worker {self.worker_id}: No data found in classify data file {classify_data_path}. Skipping.", flush=True)
                        skipped_count += 1
                        continue

                    t1 = time.time()
                    k = 200  # 返回最近的 200 个（第一个是自己）
                    with megfile.smart_open(path_distance, 'rb') as f:
                        distances = np.load(f)
                    with megfile.smart_open(path_neighbors, 'rb') as f:
                        neighbors = np.load(f)
                    t2 = time.time()
                    # print(f'Worker {self.worker_id}: FAISS index and search done in {t2 - t1:.2f} seconds.', flush=True)

                    if len(distances) != len(cluster_data) or len(neighbors) != len(cluster_data):
                        error_message = (f"Worker {self.worker_id}: Data size mismatch for label_idx {label_idx}: "
                                         f"distances size {len(distances)}, neighbors size {len(neighbors)}, "
                                         f"cluster_data size {len(cluster_data)}")
                        print(error_message, flush=True)
                        skipped_count += 1
                        continue

                    threshold = self.threshold
                    # 遍历每个图像的近邻
                    t1 = time.time()
                    groups = extract_redup_group(neighbors, distances, threshold, cluster_data)
                    t2 = time.time()
                    print(f'Worker {self.worker_id}: Adjacency list built in {t2 - t1:.2f} seconds.', flush=True)

                    del neighbors
                    del distances
                    import gc
                    gc.collect()

                    before_images_count += len(cluster_data)
                    after_keys_count += len(groups)
                    after_images_count += sum(len(v) for v in groups)

                    if len(groups) > 0:
                        # 写入结果
                        with megfile.smart_open(save_path, 'w') as f:
                            json.dump(groups, f)
                        print(f"Worker {self.worker_id}: Written redup keys to {save_path}", flush=True)
                    else:
                        print(f"Worker {self.worker_id}: No redup keys found for {task_id}", flush=True)
                    processed_count += 1
                    del cluster_data
                    del groups
                    gc.collect()

                except Exception as e:
                    error_message = f"Worker {self.worker_id}: Error processing label_idx {label_idx}: {str(e)}"
                    print(error_message, flush=True)
                    skipped_count += 1
                    continue

            elapsed_time = time.time() - start_time
            message = (f"Worker {self.worker_id}: Successfully dedup label_idx {label_idx} ori {before_images_count} images to {after_keys_count} group {after_images_count} redup images, "
                        f"Processed: {processed_count}, Skipped: {skipped_count}, "
                        f"Time: {elapsed_time:.2f}s")

            # 报告完成
            ray.get(self.progress_reporter.report_complete.remote(task_id, True, message))
            return True, message, before_images_count

        except Exception as e:
            error_message = f"Worker {self.worker_id}: {task_id} Error processing tar path batch: {str(e)}"
            ray.get(self.progress_reporter.report_complete.remote(task_id, False, error_message))
            return False, error_message, before_images_count

@ray.remote
class TaskScheduler:
    """任务调度器，负责分配任务给空闲的 Worker"""
    
    def __init__(self, tasks: List[Tuple], num_workers: int):
        self.pending_tasks = list(tasks)
        self.num_workers = num_workers
        self.task_index = 0
        
    def get_next_task(self):
        """获取下一个待处理任务"""
        if self.task_index < len(self.pending_tasks):
            task = self.pending_tasks[self.task_index]
            task_id = f"task_{self.task_index}"
            self.task_index += 1
            return task_id, task
        return None, None


class ParallelStdTarConverter:
    """改进的并行 TAR 转换器，支持进度显示"""
    
    def __init__(self, 
                 output_dir: str,
                 distance_neighbors_dir: str,
                 cluster_classify_dir: str,
                 old_deduped_dir: str,
                 cluster_num: int,
                 threshold: float,
                 cpu_per_actor = 1,
                 cluster_key:str = 'tag_embedding_vclip',
                 num_workers: int = None,
                 show_progress: bool = True):
        """
        初始化并行转换器
        
        Args:
            s3_input_dir_dict: 输入目录字典 {路径: 源标识}
            num_workers: 并行工作器数量
            show_progress: 是否显示进度条
        """
        self.num_workers = num_workers or min(os.cpu_count(), 32)
        self.show_progress = show_progress
        self.distance_neighbors_dir = distance_neighbors_dir
        self.cluster_classify_dir = cluster_classify_dir
        self.old_deduped_dir = old_deduped_dir
        self.cluster_num = cluster_num
        self.output_dir = output_dir
        self.threshold = threshold
        self.cluster_key = cluster_key
        self.cpu_per_actor = cpu_per_actor
        logger.info(f"Initialized: {self.num_workers} workers, show_progress={self.show_progress}")
        logger.info(f"cluster_num : {self.cluster_num}")
        logger.info(f"output_dir : {self.output_dir}")
        logger.info(f"distance_neighbors_dir : {self.distance_neighbors_dir}")
        logger.info(f"cluster_classify_dir : {self.cluster_classify_dir}")
        logger.info(f"old_deduped_dir : {self.old_deduped_dir}")
        logger.info(f"threshold : {self.threshold}")

    def convert_with_progress(self):
        """使用改进的并行转换，带进度显示"""
        # 初始化 Ray
        if not ray.is_initialized():
            from .....api_key.api_keys import S3_ENVS
            ray.init(
                dashboard_host='0.0.0.0',  # 允许外部访问 Dashboard
                include_dashboard=True,     # 确保启用 Dashboard
                _metrics_export_port=8090,  # Metrics 端口
                # local_mode=True,
                log_to_driver=True,
                runtime_env={"env_vars": {
                    "PYTHONUNBUFFERED"      : "1",
                    "AWS_ACCESS_KEY_ID"     : S3_ENVS["AWS_ACCESS_KEY_ID"],
                    "AWS_SECRET_ACCESS_KEY" : S3_ENVS["AWS_SECRET_ACCESS_KEY"],
                    "OSS_ENDPOINT"          : 'https://s3.bj.bcebos.com',
                    "ARROW_S3_ENDPOINT"     : 'https://s3.bj.bcebos.com',
                    "AWS_ENDPOINT_URL"      : 'https://s3.bj.bcebos.com',
                }}
            )

        tasks = [(i, f'{self.distance_neighbors_dir}/label_{i}', f'{self.cluster_classify_dir}/label_{i}', f'{self.old_deduped_dir}/label_{i}' if self.old_deduped_dir else None) for i in range(self.cluster_num)]
        random.shuffle(tasks)
        chunk_size = 10  # 每个任务包含的标签数量
        tasks = [tasks[i:i + chunk_size] for i in range(0, len(tasks), chunk_size)]
        # tasks = [(i, f'{self.distance_neighbors_dir}/label_{i}', f'{self.cluster_classify_dir}/label_{i}') for i in [5053]]
        total_tasks = len(tasks)
        logger.info(f'Total tasks : {total_tasks}')

        # 创建进度报告器
        progress_reporter = ProgressReporter.remote(total_tasks)
        
        # 创建任务调度器
        task_scheduler = TaskScheduler.remote(tasks, self.num_workers)

        # 创建处理器 Actors
        processors = [TarProcessor.options(num_cpus = self.cpu_per_actor).remote(i, progress_reporter, self.threshold, self.output_dir, self.cluster_key) for i in range(self.num_workers)]
        
        # 使用动态任务分配
        futures = []
        active_tasks = {}

        # 初始分配任务
        for processor in processors:
            task_id, task = ray.get(task_scheduler.get_next_task.remote())
            if task:
                future = processor.process_tar_file.remote(task_id, task)
                futures.append(future)
                active_tasks[future] = (processor, task_id)

        # 进度条设置
        if self.show_progress:
            pbar = tqdm(total=total_tasks, desc="Processing TAR files")
        
        completed_count = 0
        results = []
        
        # 处理任务完成和分配新任务
        while futures:
            # 等待任何一个任务完成
            ready_futures, futures = ray.wait(futures, num_returns=1)
            
            for future in ready_futures:
                # 获取结果
                success, message, images_count = ray.get(future)
                results.append((success, message, images_count))
                
                # 更新进度条
                if self.show_progress:
                    pbar.update(1)
                    progress = ray.get(progress_reporter.get_progress.remote())
                    pbar.set_postfix({
                        'Success': progress['completed'],
                        'Failed': progress['failed'],
                        'Processing': progress['processing'],
                        'ETA': f"{progress['eta']:.1f}s"
                    })
                
                completed_count += 1
                
                # 记录结果
                if success:
                    logger.info(message)
                else:
                    logger.error(message)
                
                # 为该 Worker 分配新任
                processor, _ = active_tasks[future]
                del active_tasks[future]
                
                task_id, task = ray.get(task_scheduler.get_next_task.remote())
                if task:
                    new_future = processor.process_tar_file.remote(task_id, task)
                    futures.append(new_future)
                    active_tasks[new_future] = (processor, task_id)
        
        if self.show_progress:
            pbar.close()
        
        # 最终统计
        final_progress = ray.get(progress_reporter.get_progress.remote())
        logger.info(f"Conversion completed: {final_progress['completed']} succeeded, "
                   f"{final_progress['failed']} failed, "
                   f"Total time: {final_progress['elapsed_time']:.2f}s")
        
        # 清理
        ray.shutdown()
        
        return results
    
    def convert(self, method='progress'):
        """
        执行转换
        
        Args:
            method: 'progress' 使用自定义进度跟踪, 'ray_tqdm' 使用 Ray 内置 tqdm
        """
        start_time = time.time()
        
        logger.info("Using custom progress tracking")
        results = self.convert_with_progress()
        all_images_count = sum(item[2] for item in results)
        logger.info(f"Total images processed: {all_images_count}")
        print(f"Total images processed: {all_images_count}", flush=True)

        elapsed_time = time.time() - start_time
        logger.info(f"Total conversion time: {elapsed_time:.2f} seconds")
        print(f"Total conversion time: {elapsed_time:.2f} seconds", flush=True)
        return results

from core.my_class.auto_woker import Auto_Worker
def main(auto_data_worker: Auto_Worker, cpu_per_actor = 1, dry_run = True):
# def main(task_name, date, n_clusters, num_workers, cluster_key, s3_path, neighbors_k = 100, threshold = '0.98', logger = None):
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout
    )
    task_name   = auto_data_worker.task_name
    version     = auto_data_worker.version
    s3_path     = auto_data_worker.s3_path
    num_workers = auto_data_worker.smart_num_workers(cpu_per_actor)
    logger      = auto_data_worker.logger
    n_clusters  = auto_data_worker.n_clusters
    cluster_key = auto_data_worker.cluster_key
    neighbors_k = auto_data_worker.neighbors_k
    threshold   = auto_data_worker.threshold

    # 创建并行转换器
    # OUTPUT_DIR = f'{s3_path}/{task_name}'
    # output_dir=f'{OUTPUT_DIR}/redup_threshold/{version}/redup_threshold-{threshold}'
    # distance_neighbors_dir=f'{OUTPUT_DIR}/distance_neighbors/{version}/distance_neighbors_k{neighbors_k}'
    # cluster_classify_dir=f'{OUTPUT_DIR}/cluster_classify/{version}/merged_classify'

    cluster_classify_dir    = auto_data_worker.delivery_data_dir
    distance_neighbors_dir  = auto_data_worker.cluster_distance_dir
    output_dir = os.path.join(s3_path, task_name, 'redup_threshold', version, f'redup_threshold-{threshold}') 

    if logger:
        logger.info('')
        logger.info('[正在针对重复视频进行分组]')
        logger.info('参与去重的数据')
        logger.info(f'- {cluster_classify_dir}')
        logger.info('去重依赖的数据')
        logger.info(f'- {distance_neighbors_dir}')
    if not dry_run:
        converter = ParallelStdTarConverter(
            output_dir              =   output_dir,
            distance_neighbors_dir  =   distance_neighbors_dir,
            cluster_classify_dir    =   cluster_classify_dir,
            old_deduped_dir         =   None,
            cluster_num             =   n_clusters,
            threshold               =   float(threshold),
            num_workers             =   num_workers,
            show_progress           =   True,  # 开启进度显示
            cluster_key             =   cluster_key,
            cpu_per_actor           =   cpu_per_actor
        )
        # 执行并行转换（使用自定义进度跟踪）
        print("Starting parallel conversion with progress tracking...")
        print(f"Ray Dashboard URL: http://localhost:8265")
        converter.convert(method='progress')  # 或使用 'ray_tqdm'
    auto_data_worker.redup_data_dir = output_dir
    if logger:
        logger.info(f'重复数据保存完成：')
        logger.info(f'- {auto_data_worker.redup_data_dir}')

if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout
    )