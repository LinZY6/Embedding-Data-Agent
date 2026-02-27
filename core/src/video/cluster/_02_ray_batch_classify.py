import sys
import os
import tempfile
from langsmith import expect
import megfile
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
from ray.experimental import tqdm_ray
from PIL import Image
import tarfile
from io import BytesIO
from base64 import b64encode
import joblib
import random
import lance
import concurrent.futures
import io
from .utils import get_batch_task_data, predict_labels, load_centroids_from_s3, get_lance_filters
import torch
import pyarrow.compute as pc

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

    def __init__(self, worker_id: int, progress_reporter: ray.ObjectRef, output_dir: str, cluster_model_path: str, cluster_key: str):
        """初始化处理器"""
        self.worker_id = worker_id
        self.progress_reporter = progress_reporter
        self.output_dir = output_dir
        self.cluster_model_path = cluster_model_path
        self.cluster_key = cluster_key
        # 加载聚类模型
        cluster_centers = load_centroids_from_s3(self.cluster_model_path)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.cluster_centers = cluster_centers
        print(f"Worker {self.worker_id}: Loaded cluster model with {self.cluster_centers.shape[0]} clusters", flush=True)

    def load_embeddings_from_parquet(self, paths) -> List[np.ndarray]:
        def load_embedding(path):
            try:
                with megfile.smart_open(path, 'rb') as f:
                    table = pq.read_table(f)
                    data = table.to_pydict()
                    # del data['include_human']
                    # del data['tag_qalign_score_full']
                    # del data['tag_stable_vqa_score']
                    return data
            except Exception as e:
                print(f"Worker {self.worker_id}: Error loading embeddings from {path}: {str(e)}", flush=True)
                return None

        t1 = time.time()
        all_data = defaultdict(list)
        all_uuids = []
        max_workers = 10
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_lance = [executor.submit(load_embedding, path)  for path in paths]
            for future in concurrent.futures.as_completed(future_to_lance):
                result = future.result()
                if result is not None:
                    for key, values in result.items():
                        all_data[key].extend(values)
        t2 = time.time()
        print(f"Worker {self.worker_id}: Total records {len(all_data.get('uuid', []))} Data loading time: {t2 - t1:.2f}s", flush=True)
        # all_data = {key: all_data[key] for key in sorted(all_data.keys())}
        return all_data

    def process_tar_file(self, task_id: str, task_info: List[str], required_cols = None) -> Tuple[bool, str]:
        """处理单个 TAR 文件，带进度报告"""
        try:
            # 报告开始处理
            ray.get(self.progress_reporter.report_start.remote(task_id))

            start_time = time.time()
            image_count = 0
            processed_count = 0
            skipped_count = 0
            task_idx, paths = task_info
            all_data = self.load_embeddings_from_parquet(paths)
            
            if len(all_data.get('uuid', [])) == 0:
                message = f"Worker {self.worker_id}: No valid embeddings found in {task_id}"
                ray.get(self.progress_reporter.report_complete.remote(task_id, True, message))
                return True, message
            embeddings = all_data.get(self.cluster_key, [])
            # embeddings = [emded for emded in embeddings if len(emded) == 768]
            predicted_labels = predict_labels(np.array(embeddings), self.cluster_centers)

            all_labels_data = defaultdict(list)
            for idx in range(len(predicted_labels)):
                label = predicted_labels[idx]
                data = {key: all_data[key][idx] for key in all_data.keys()}
                all_labels_data[int(label)].append(data)

            image_count = len(all_data.get('uuid', []))
            del all_data
            import gc
            gc.collect()

            # 写入结果
            # save_path = f'{self.output_dir}/mixed_classify/{task_id}_classify.json'
            # with megfile.smart_open(save_path, 'w', encoding='utf-8') as f:
            #     json.dump(all_labels_data, f)
            # print(f"Worker {self.worker_id}: Saved label paths to {save_path}", flush=True)

            # with megfile.smart_open(save_path, 'r', encoding='utf-8') as f:
            #     all_labels_data = json.load(f)

            split_save_dir = f'{self.output_dir}/split_classify'
            print(f"Worker {self.worker_id}: Saved label paths to {split_save_dir}", flush=True)
            def upload_embedding(all_labels_data, label_ids, required_cols=None):
                for label_id in label_ids:#
                    # print(f'正在处理{label_id}')
                    # import pdb;pdb.set_trace()
                    try:
                        label_data = all_labels_data[label_id]#
                        save_dir = f'{split_save_dir}/label_{label_id}'#
                        save_path = f'{save_dir}/{task_id}_classify.parquet'#

                        table = pa.Table.from_pylist(label_data)#
                        '''新加的代码'''
                        if required_cols is None:
                            required_cols = table.column_names
                        target_intersection = [col for col in table.column_names if col in required_cols]
                        if not target_intersection:
                            print(f"Warning: Label {label_id} contains no columns from required_cols. Skipping.")
                            continue
                        table = table.select(target_intersection)

                        with megfile.smart_open(save_path, 'wb') as f:#
                            pq.write_table(table, f)#
                    except Exception as e:
                        print(f'{label_id}有问题{type(e).__name__}：{e}')

            max_workers = 10
            chunk_size = 10
            label_ids = list(all_labels_data.keys())
            label_id_chunks = [label_ids[i:i + chunk_size] for i in range(0, len(label_ids), chunk_size)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                for label_ids in label_id_chunks:
                    executor.submit(upload_embedding, all_labels_data, label_ids, required_cols)

            # import pdb;pdb.set_trace()
            del all_labels_data
            import gc
            gc.collect()

            elapsed_time = time.time() - start_time
            message = (f"Worker {self.worker_id}: Successfully save {image_count} images embedding to {self.output_dir}, "
                        f"Processed: {processed_count}, Skipped: {skipped_count}, "
                        f"Time: {elapsed_time:.2f}s")

            # 报告完成
            ray.get(self.progress_reporter.report_complete.remote(task_id, True, message))
            return True, message

        except Exception as e:
            error_message = f"Worker {self.worker_id}: Error processing tar path batch: {str(e)}"
            ray.get(self.progress_reporter.report_complete.remote(task_id, False, error_message))
            return False, error_message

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
                 cluster_model_path: str,
                 json_paths: str,
                 batch_size: int,
                 required_cols = None,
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
        self.output_dir = output_dir
        self.cluster_model_path = cluster_model_path
        self.batch_size = batch_size
        self.cpu_per_actor = cpu_per_actor
        self.cluster_key = cluster_key
        self.required_cols = required_cols
        logger.info(f"output_dir : {self.output_dir}")
        logger.info(f"json_paths : {self.json_paths}")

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
        results = self.task_management(grouped_tasks_info, save_dir=self.output_dir)

    def task_management(self, tasks_info, save_dir):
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
                processor = TarProcessor.options(num_cpus = self.cpu_per_actor).remote(next_task_idx, progress_reporter, save_dir, self.cluster_model_path, self.cluster_key)
                future = processor.process_tar_file.remote(task_id, task, self.required_cols)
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
                success, message = ray.get(future)
                results.append((success, message))
                # ray.kill(processor) # 确保资源被杀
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
        
        results = self.convert_with_progress()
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
def main(auto_data_worker: Auto_Worker, cpu_per_actor = 1, batch_size = 1, dry_run = True):
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout,
    )
    # 这个输入聚类中心，输出分类结果
    # # 输入地址
    # cluster_model_path = f'{auto_data_worker.cluster_center_path}/final_cluster_centroids.npy'

    task_name   = auto_data_worker.task_name
    version     = auto_data_worker.version
    s3_path     = auto_data_worker.s3_path
    num_workers = auto_data_worker.smart_num_workers(cpu_per_actor)
    required_cols = auto_data_worker.required_cols
    logger      = auto_data_worker.logger
    cluster_key = auto_data_worker.cluster_key
    json_paths  = auto_data_worker.embedding_data_list
    json_paths  = collect_json_paths(json_paths)

    # 输出地址
    # OUTPUT_DIR = f'{s3_path}/{task_name}'
    # output_dir = f'{OUTPUT_DIR}/cluster_classify/{version}'
    # auto_data_worker.native_split_path = f'{output_dir}/split_classify'
    # cluster_model_path=f'{OUTPUT_DIR}/cluster_model/{version}/final_cluster_centroids.npy'
    output_dir = os.path.join(s3_path, task_name, 'cluster_classify', version)
    cluster_model_path = os.path.join(auto_data_worker.cluster_center_dir, 'final_cluster_centroids.npy')

    if logger:
        logger.info(f'')
        logger.info(f'[开始进行 分类]')
        logger.info('聚类中心依赖于')
        logger.info(f'- {cluster_model_path}')
        logger.info('参与的分类的数据')
        if len(json_paths) != 0:
            for json_file in json_paths:
                logger.info(f'- {json_file}')
        else:
            logger.info(f'- None')
    if not dry_run:
        converter = ParallelStdTarConverter(
            output_dir          = output_dir,
            cluster_model_path  = cluster_model_path,
            cluster_key         = cluster_key,
            json_paths          = json_paths,
            batch_size          = batch_size,
            num_workers         = num_workers, # 270
            show_progress       = True,  # 开启进度显示
            cpu_per_actor       = cpu_per_actor,
            required_cols       = required_cols
        )
        # 执行并行转换（使用自定义进度跟踪）
        print("Starting parallel conversion with progress tracking...")
        print(f"Ray Dashboard URL: http://localhost:8265")
        converter.convert(method='progress')
    auto_data_worker.native_split_dir = os.path.join(output_dir, 'split_classify')
    if logger:
        logger.info(f'分类已完成：')
        logger.info(f'- {auto_data_worker.native_split_dir}')
    return True, output_dir



if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout,
    )

    bos_path  = '/pfs/lijundao/Auto_Data_Worker'
    s3_path   = 's3://multimodal2025-processed/cql_process/embedding_retrieval'
    cpu_per_actor = 6
    task_name = '20260211_chunjie_70M'
    version   = 'chunjie_v2'
    num_workers = 5502 // cpu_per_actor
    n_clusters = 100_000
    cluster_key = 'tag_embedding_vclip'
    batch_size = 1
    json_paths  = ['/pfs/lijundao/Auto_Data_Worker/output/scan_tar_paths/embedding_retrieval_tar_list/20260211_chunjie_70M/video_embedding/chunjie_v2/chunjie_v2_tar_list.json']


    OUTPUT_DIR = f'{s3_path}/{task_name}'
    json_paths = collect_json_paths(json_paths)
    # output_dir = f'{OUTPUT_DIR}/cluster_classify/{version}'
    output_dir = f'{OUTPUT_DIR}/cluster_classify/chunjie_v3'
    cluster_model_path=f'{OUTPUT_DIR}/cluster_model/{version}/final_cluster_centroids.npy'
    # cluster_model_path = f'{auto_data_worker.cluster_center_path}/final_cluster_centroids.npy'

    converter = ParallelStdTarConverter(
        output_dir          = output_dir,
        cluster_model_path  = cluster_model_path,
        cluster_key         = cluster_key,
        json_paths          = json_paths,
        batch_size          = batch_size,
        num_workers         = num_workers, # 270
        show_progress       = True,  # 开启进度显示
        cpu_per_actor       = cpu_per_actor
    )
    # 执行并行转换（使用自定义进度跟踪）
    print("Starting parallel conversion with progress tracking...")
    print(f"Ray Dashboard URL: http://localhost:8265")
    converter.convert(method='progress')
    