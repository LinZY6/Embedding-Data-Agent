import sys
from megfile import S3Path, s3_copy
from collections import defaultdict
import ray
import datetime
from typing import Dict, Any, Tuple, Optional, List
import json
import numpy as np
import logging
from typing import BinaryIO, cast
import shutil
import time
import pyarrow.parquet as pq
import pyarrow as pa
from tqdm import tqdm
from PIL import Image
import joblib
import lance
import tempfile
import os
import megfile
from pathlib import Path
import concurrent
import traceback
import torch
import io
import random
import gc
from .utils import (
                    load_centroids_from_s3,
                    save_centroids_to_s3,
                    mini_batch_kmeans_gpu,
                   )
logger = logging.getLogger(__name__)

@ray.remote
class ProgressReporter:
    """集中式进度报告器"""
    def __init__(self, total_tasks: int):
        self.total_tasks = total_tasks
        self.completed_tasks = 0
        self.failed_tasks = 0
        self.processing_tasks = {}
        self.start_time = time.time()

    def report_start(self, task_id: str):
        """报告任务开始"""
        self.processing_tasks[task_id] = {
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


@ray.remote(num_cpus=4, num_gpus=0)
class TarProcessor:
    """改进的 Ray Actor，支持进度报告"""
    
    def __init__(self, worker_id: int, progress_reporter: ray.ObjectRef, target_suffix: str, output_dir: str, n_clusters: int, cluster_key: str):
        """初始化处理器"""
        self.worker_id = worker_id
        self.progress_reporter = progress_reporter
        self.target_suffix = target_suffix
        self.output_dir = output_dir
        self.n_clusters = n_clusters
        self.cluster_key = cluster_key

    def load_embeddings_from_parquet(self, paths) -> List[np.ndarray]:
        def load_embedding(path):
            try:
                with megfile.smart_open(path, 'rb') as f:
                    table = pq.read_table(f, columns=[self.cluster_key])
                    embeddings = table.column(self.cluster_key).to_pylist()
                    embeddings = [emded for emded in embeddings if len(emded) == 768]
            except Exception as e:
                print(f"Worker {self.worker_id}: Error loading embeddings from {path}: {str(e)}", flush=True)
                embeddings = []
            return embeddings

        processed_count, skipped_count = 0, 0
        t1 = time.time()
        all_embeddings = []
        max_workers = 10
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_lance = [executor.submit(load_embedding, path)  for path in paths]
            for future in concurrent.futures.as_completed(future_to_lance):
                embeddings = future.result()
                if embeddings:
                    processed_count += 1
                else:
                    skipped_count += 1
                all_embeddings.extend(embeddings)
        t2 = time.time()
        print(f"Worker {self.worker_id}: Total records {len(all_embeddings)} Data loading time: {t2 - t1:.2f}s", flush=True)
        all_embeddings = np.array(all_embeddings)
        return all_embeddings, processed_count, skipped_count

    def load_embeddings_from_centers(self, paths: List) -> List[np.ndarray]:
        def load_centroids(path):
            try:
                centroids = load_centroids_from_s3(path)
            except Exception as e:
                print(f"Worker {self.worker_id}: Error loading centroids from {path}: {str(e)}", flush=True)
                centroids = []
            return centroids

        max_workers = 10
        all_embeddings = []
        processed_count, skipped_count = 0, 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_lance = {executor.submit(load_centroids, path): path for path in paths}
            for future in concurrent.futures.as_completed(future_to_lance):
                embeddings = future.result()
                if len(embeddings) > 0:
                    processed_count += 1
                else:
                    skipped_count += 1
                all_embeddings.extend(embeddings)
        all_embeddings = np.array(all_embeddings)
        return all_embeddings, processed_count, skipped_count

    def process_tar_file(self, task_id: str, task: Dict | List, source: str) -> Tuple[bool, str]:
        """处理单个 TAR 文件，带进度报告"""
        try:
            # 报告开始处理
            ray.get(self.progress_reporter.report_start.remote(task_id))
            save_cluster_center_path = f'{self.output_dir}/{task_id}{self.target_suffix}'
            # if S3Path(save_cluster_center_path).exists():
            #     message = f"Worker {self.worker_id}: Cluster model already exists at {save_cluster_center_path}, skipping."
            #     ray.get(self.progress_reporter.report_complete.remote(task_id, True, message))
            # # #     with megfile.smart_open(save_cluster_center_path, 'rb') as cf:
            # # #         cluster_model = joblib.load(cf)
            # #         # cluster_centers = cluster_model.cluster_centers_
            #     return True, message, save_cluster_center_path

            start_time = time.time()
            processed_count = 0
            skipped_count = 0
            image_count = 0
            # print('task_info:', task_info, flush=True)
            all_embeddings = []
            idx, paths = task
            if source == 'lance':
                all_embeddings, processed_count, skipped_count = self.load_embeddings_from_parquet(paths)
            elif source == 'centers':
                all_embeddings, processed_count, skipped_count = self.load_embeddings_from_centers(paths)
            else:
                raise ValueError(f"Worker {self.worker_id}: task_id {task_id} Unknown source type: {source}")

            if len(all_embeddings) == 0:
                raise ValueError(f"Worker {self.worker_id}: task_id {task_id} No embeddings were processed.")

            t1 = time.time()
            cluster_centers = mini_batch_kmeans_gpu(all_embeddings, n_clusters=min(self.n_clusters, len(all_embeddings)), batch_size=len(all_embeddings) // 100, max_iters=50, lr=0.01)
            t2 = time.time()
            print(f"Worker {self.worker_id}: task_id {task_id} KMeans clustering time: {t2 - t1:.2f}s", flush=True)

            image_num = len(all_embeddings)
            del all_embeddings
            gc.collect()
            save_centroids_to_s3(cluster_centers, save_cluster_center_path)

            elapsed_time = time.time() - start_time
            message = (f"Worker {self.worker_id}: task_id {task_id} Successfully save {image_num} images embedding to {save_cluster_center_path}, "
                        f"Processed: {processed_count}, Skipped: {skipped_count}, "
                        f"Time: {elapsed_time:.2f}s")

            # 报告完成
            ray.get(self.progress_reporter.report_complete.remote(task_id, True, message))
            return True, message, save_cluster_center_path

        except Exception as e:
            logging.exception("发生异常")
            error_message = f"Worker {self.worker_id}: Error processing tar path batch: {str(e)}"
            ray.get(self.progress_reporter.report_complete.remote(task_id, False, error_message))
            return False, error_message, None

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
                 json_paths: str,
                 target_suffix: str,
                 batch_size: int,
                 n_clusters: int,
                 cpu_per_actor = 1,
                 cluster_key: str = 'tag_embedding_vclip',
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
        self.json_paths = json_paths
        self.target_suffix = target_suffix
        self.output_dir = output_dir
        self.n_clusters = n_clusters
        self.batch_size = batch_size
        self.cluster_key = cluster_key
        self.cpu_per_actor = cpu_per_actor
        logger.info(f"Initialized ParallelStdTarConverter with parameters:")
        logger.info(f"num_workers : {self.num_workers}")
        logger.info(f"json_paths : {self.json_paths}")
        logger.info(f"show_progress : {self.show_progress}")
        logger.info(f"target_suffix : {self.target_suffix}")
        logger.info(f"output_dir : {self.output_dir}")
        logger.info(f"n_clusters : {self.n_clusters}")
        logger.info(f"batch_size : {self.batch_size}")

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

        
        all_path_data = []
        for json_path in self.json_paths:
            with megfile.smart_open(json_path, 'r') as json_file:
                path_data = json.load(json_file)
                all_path_data.extend(path_data)

        total_records = len(all_path_data)
        logger.info(f"Total lance datasets loaded: {total_records}")

        batch_size = self.batch_size  # 每个 TAR 文件包含约 100 万条记录

        random.seed(42)
        random.shuffle(all_path_data)
        grouped_tasks_info = [all_path_data[i:i + batch_size] for i in range(0, total_records, batch_size)]
        grouped_tasks_info = [(idx, group) for idx, group in enumerate(grouped_tasks_info)]
        print('Total grouped tasks:', len(grouped_tasks_info), flush=True)

        batch_idx = 1
        save_dir = f'{self.output_dir}/batch_{batch_idx}'
        results = self.task_management(grouped_tasks_info, save_dir=save_dir, source='lance')
        centers_paths = [result[2] for result in results if result[0]]

        chunk_size = 10
        while centers_paths and len(centers_paths) > 2:
            batch_idx += 1
            random.shuffle(centers_paths)
            group_centers_paths = [centers_paths[i:i + chunk_size] for i in range(0, len(centers_paths), chunk_size)]
            if len(group_centers_paths[-1]) < 5 and len(group_centers_paths) > 1:
                group_centers_paths[-2].extend(group_centers_paths[-1])
                group_centers_paths = group_centers_paths[:-1]
            tasks_data = [(idx, center_paths) for idx, center_paths in enumerate(group_centers_paths)]
            save_dir = f'{self.output_dir}/batch_{batch_idx}'
            results = self.task_management(tasks_data, save_dir=save_dir, source='centers')
            centers_paths = [result[2] for result in results if result[0]]

        if centers_paths:
            final_center_path = centers_paths[0]
            print(f'Final cluster centers saved at: {final_center_path}', flush=True)
            final_center_save_path = f'{self.output_dir}/final_cluster{self.target_suffix}'
            s3_copy(final_center_path, final_center_save_path)
            print(f'Final cluster centers copied to: {final_center_save_path}', flush=True)

        # 清理
        ray.shutdown()
        return centers_paths

    def task_management(self, tasks_info, save_dir, source='lance'):
        total_tasks = len(tasks_info)
        progress_reporter = ProgressReporter.remote(total_tasks)

        # 任务序列：tasks_info 已经是 [(...task...), ...]
        tasks = list(tasks_info)

        # 任务下标
        next_task_idx = 0

        # 当前正在运行的 {future: (actor, task_id)}
        running = {}

        # 进度条
        if self.show_progress:
            pbar = tqdm(total=total_tasks, desc="Processing TAR files")

        results = []

        # 主循环：直到所有任务都启动且全部完成
        while next_task_idx < total_tasks or running:
            # 尽量启动新任务，直到并发数达到 self.num_workers
            while next_task_idx < total_tasks and len(running) < self.num_workers:
                task = tasks[next_task_idx]
                task_id = f"task_{next_task_idx}"
                next_task_idx += 1

                # 为这个任务创建一个新的 actor（高内存安全：任务结束后 actor 生命周期结束）
                processor = TarProcessor.options(num_cpus = self.cpu_per_actor).remote(next_task_idx, progress_reporter, self.target_suffix, save_dir, self.n_clusters, self.cluster_key)
                future = processor.process_tar_file.remote(task_id, task, source)
                running[future] = (processor, task_id)

            if not running:
                # 没有在跑的任务且没有剩余任务，跳出
                break

            # 等待任意一个任务完成
            ready_futures, _ = ray.wait(list(running.keys()), num_returns=1)
            if not ready_futures:
                continue

            for future in ready_futures:
                processor, task_id = running.pop(future)

                # 获取结果
                success, message, cluster_centers_path = ray.get(future)
                results.append((success, message, cluster_centers_path))

                # 更新进度
                if self.show_progress:
                    pbar.update(1)
                    progress = ray.get(progress_reporter.get_progress.remote())
                    pbar.set_postfix({
                        'Success': progress['completed'],
                        'Failed': progress['failed'],
                        'Processing': progress['processing'],
                        'ETA': f"{progress['eta']:.1f}s"
                    })

                if success:
                    logger.info(message)
                else:
                    logger.error(message)

                # 不再复用 processor，这里让引用消失，Ray 后台会清理 actor
                del processor

        if self.show_progress:
            pbar.close()

        # 最终统计
        final_progress = ray.get(progress_reporter.get_progress.remote())
        logger.info(
            f"Conversion completed: {final_progress['completed']} succeeded, "
            f"{final_progress['failed']} failed, "
            f"Total time: {final_progress['elapsed_time']:.2f}s"
        )
        return results

    def convert(self, method='progress'):
        """
        执行转换
        
        Args:
            method: 'progress' 使用自定义进度跟踪, 'ray_tqdm' 使用 Ray 内置 tqdm
        """
        start_time = time.time()
        
        if method == 'progress':
            logger.info("Using custom progress tracking")
            results = self.convert_with_progress()
        else:
            # 回退到原始方法
            logger.info("Using original method")
            self.convert_with_actors()
            return
        
        elapsed_time = time.time() - start_time
        logger.info(f"Total conversion time: {elapsed_time:.2f} seconds")
        
        return results
def collect_json_paths(input_list):
    """
    解析输入列表：
    1. 如果是 .json 文件，直接加入结果。
    2. 如果是文件夹，搜索其下（包括子文件夹）所有的 .json 文件。
    """
    json_files = []
    
    for item in input_list:
        # 移除可能的首尾空格
        item = item.strip()
        
        if not os.path.exists(item):
            print(f"⚠️ 路径不存在，已跳过: {item}")
            continue
            
        if os.path.isfile(item):
            # 情况 1: 直接是 json 文件
            if item.lower().endswith('.json'):
                json_files.append(os.path.abspath(item))
            else:
                print(f"ℹ️ 跳过非 JSON 文件: {item}")
                
        elif os.path.isdir(item):
            # 情况 2: 是文件夹，使用 os.walk 递归搜索
            print(f"📂 正在扫描文件夹: {item}")
            for root, dirs, files in os.walk(item):
                for file in files:
                    if file.lower().endswith('.json'):
                        full_path = os.path.join(root, file)
                        json_files.append(os.path.abspath(full_path))
                        
    # 去重（防止输入列表中有重复路径或包含关系）
    return list(set(json_files))

from core.my_class.auto_woker import Auto_Worker
def main(auto_data_worker: Auto_Worker, cpu_per_actor = 1, batch_size = 5, dry_run = True):
# def main(task_name, date, json_paths, cluster_key, num_workers, n_clusters, s3_path, batch_size = 5, logger = None):
    # 配置日志
    logging.basicConfig(
        level=logging.ERROR,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout,
    )

    task_name   = auto_data_worker.task_name
    version     = auto_data_worker.version
    s3_path     = auto_data_worker.s3_path
    num_workers = auto_data_worker.smart_num_workers(cpu_per_actor)
    n_clusters  = auto_data_worker.n_clusters
    logger      = auto_data_worker.logger
    cluster_key = auto_data_worker.cluster_key
    json_paths  = auto_data_worker.embedding_data_list

    # 创建并行转换器
    OUTPUT_DIR = f'{s3_path}/{task_name}'
    json_paths = collect_json_paths(json_paths)

    if logger:
        logger.info(f'[开始进行 {n_clusters} 聚类]')
        logger.info(f'参与聚类的数据：')
        if len(json_paths) != 0:
            for json_file in json_paths:
                logger.info(f'- {json_file}')
        else:
            logger.info(f'- None')
    if not dry_run: # 运行
        converter = ParallelStdTarConverter(
            output_dir      =   f'{OUTPUT_DIR}/cluster_model/{version}',
            json_paths      =   json_paths,
            target_suffix   =   '_centroids.npy',
            batch_size      =   batch_size,
            n_clusters      =   n_clusters,
            num_workers     =   num_workers,
            show_progress   =   True,  # 开启进度显示
            cluster_key     =   cluster_key,
            cpu_per_actor   =   cpu_per_actor
        )
        
        # 执行并行转换（使用自定义进度跟踪）
        print("Starting parallel conversion with progress tracking...")
        print(f"Ray Dashboard URL: http://localhost:8265")
        converter.convert(method='progress')
    auto_data_worker.cluster_center_dir = os.path.join(s3_path, task_name, 'cluster_model', version)
    output_centor = os.path.join(auto_data_worker.cluster_center_dir, 'final_cluster_centroids.npy')
    if logger:
        logger.info(f'聚类中心已保存： ')
        logger.info(f'- {output_centor}')

if __name__ == "__main__":
    # 配置日志
    main()