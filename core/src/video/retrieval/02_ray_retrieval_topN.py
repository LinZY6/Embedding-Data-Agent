import sys
from megfile import S3Path, s3_copy, s3_isdir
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pyarrow.parquet import ParquetFile
import sys
sys.path.append('/pfs/chenqianli/video_similarity_dedup/src/')
from utils import build_index_and_search_cpu, predict_labels

logger = logging.getLogger(__name__)
global_index = 0

def _read_single_parquet(path):
    try:
        pf = ParquetFile(path)  # 触发元数据生成
        metadata = pf.metadata
        schema = pf.schema_arrow
    except Exception as e:
        print(f"Worker Error processing parquet file {path} : {str(e)}", flush=True)
        return None, None
    return schema, metadata

def mt_load_data(paths: List[str], max_workers: int = 10) -> List[Dict]:
    """高效并发加载多个 Parquet 文件的数据"""
    schema = None
    metadata_collector = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_path = {executor.submit(_read_single_parquet, path): path for path in paths}
        for i, future in enumerate(as_completed(future_to_path)):
            if i % 10 == 0:
                print(f"Main Thread: Completed {i} / {len(paths)} parquet files", flush=True)
            data = future.result()
            if data and data[0] is not None:
                if schema is None:
                    schema = data[0]
                metadata_collector.append(data[1])
    return schema, metadata_collector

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


@ray.remote(num_cpus=5)
class TarProcessor:
    """改进的 Ray Actor，支持进度报告"""
    
    def __init__(self, worker_id: int, progress_reporter: ray.ObjectRef, output_dir : str, deduped_data_dir: str = None):
        """初始化处理器"""
        self.worker_id = worker_id
        self.progress_reporter = progress_reporter
        self.output_dir = output_dir
        self.deduped_data_dir = deduped_data_dir

    def process_tar_file(self, task_id: str, tasks: Tuple[int, List[float], str], retrieval_threshold = 0.2, top_N = -1) -> Tuple[bool, str]:
        """处理单个 TAR 文件，带进度报告"""
        try:
            
            # 报告开始处理
            ray.get(self.progress_reporter.report_start.remote(task_id))
            processed_count = 0
            skipped_count = 0
            start_time = time.time()
            repeat_search_times = 0
            for task in tasks:
                (
                    query_idx,
                    caption,
                    caption_en,
                    video_path,
                    search_embedding,
                    heat
                ) = (
                    task['query_idx'], 
                    task['caption'], 
                    task['caption_en'], 
                    task['video_path'], 
                    task['embedding'], 
                    task['heat'],
                )
                # 这段代码是因为第一次运行出现了网络波动导致没上传上，所以第二次运行可以跳过已经完成的
                # save_path = f'{self.output_dir}/sample_{query_idx}/topN_results/similar.parquet'
                # if S3Path(save_path).exists() is True:
                #     skipped_count += 1
                #     continue
                input_dir = f'{self.output_dir}/sample_{query_idx}/split_results'
                if s3_isdir(input_dir) is False:
                    print(f"Worker {self.worker_id}: Input directory {input_dir} does not exist, skipping.", flush=True)
                    continue

                metadata_path = f'{input_dir}/_metadata'
                if not S3Path(metadata_path).exists():
                    parquet_paths = megfile.smart_glob(f"{input_dir}/**/*.parquet")  # 递归匹配
                    if len(parquet_paths) == 0:
                        print(f"Worker {self.worker_id}: No parquet files found in {input_dir}, skipping metadata writing.", flush=True)
                        continue
                    schema, metadata_collector = mt_load_data(parquet_paths, max_workers=10)
                    pq.write_metadata(schema, metadata_path, metadata_collector=metadata_collector)

                table = pq.read_table(input_dir)
                images_info = table.to_pylist()
                # for item in images_info:
                #     if 'tag_embedding_vclip' in item:
                #         del item['tag_embedding_vclip']

                # search_embeddings = np.asarray([search_embedding]).astype('float32')
                # repeat_flag = True
                all_images = []
                # retrieval_threshold = 0.2
                # batch_size = 2048
                def find_last_ge_manual(arr, threshold):
                    low, high = 0, len(arr) - 1
                    ans = -1
                    while low <= high:
                        mid = (low + high) // 2
                        if arr[mid] >= threshold:
                            ans = mid      # 暂时记录这个角标，继续向右找更大的角标
                            low = mid + 1
                        else:
                            high = mid - 1 # 太小了，往左找
                    return ans
                images_info.sort(key=lambda x: x['distance'], reverse=True)
                last_idx = find_last_ge_manual([x['distance'] for x in images_info], retrieval_threshold)
                top_idx = last_idx if -1 == top_N else min(top_N, last_idx+1)
                all_images = images_info[:top_idx]
                save_path = f'{self.output_dir}/sample_{query_idx}/topN_results/similar.parquet'
                with megfile.smart_open(save_path, 'wb') as f:
                    table = pa.Table.from_pylist(all_images)
                    pq.write_table(table, f)
                # 保存视频
                # if video_path:
                #     save_video_path = f'{self.output_dir}/sample_{task_idx}/video.mp4'
                #     with megfile.smart_open(save_video_path, 'wb') as f:
                #         with megfile.smart_open(video_path, 'rb') as vf:
                #             shutil.copyfileobj(vf, f)

                del all_images
                gc.collect()

                processed_count += 1

            elapsed_time = time.time() - start_time
            message = (f"Worker {self.worker_id}: task_id {task_id} Successfully, "
                        f"Processed: {processed_count}, Skipped: {skipped_count}, "
                        f"Time: {elapsed_time:.2f}s")

            # 报告完成
            ray.get(self.progress_reporter.report_complete.remote(task_id, True, message))
            return True, message, repeat_search_times

        except Exception as e:
            logging.exception("发生异常")
            error_message = f"Worker {self.worker_id}: Error processing tar path batch: {str(e)}"
            ray.get(self.progress_reporter.report_complete.remote(task_id, False, error_message))
            return False, error_message, 0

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
                 batch_size: int,
                 output_dir: str,
                 data_paths: str,
                 retrieval_threshold = 0.2,
                 top_N = -1,
                 deduped_data_dir: str = None,
                 num_workers: int = None,
                 show_progress: bool = True):
        """
        初始化并行转换器
        
        Args:
            s3_input_dir_dict: 输入目录字典 {路径: 源标识}
            num_workers: 并行工作器数量
            show_progress: 是否显示进度条
        """
        self.output_dir = output_dir
        self.data_paths = data_paths
        self.num_workers = num_workers if num_workers else os.cpu_count()
        self.show_progress = show_progress
        self.batch_size = batch_size
        self.deduped_data_dir = deduped_data_dir
        self.retrieval_threshold = retrieval_threshold
        self.top_N = top_N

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
        # 加载所有数据
        # merged_data_dirs = [f'{merged_labels_data_root_path}/label_{label_id}' for label_id in labels]
        all_path_data = []
        for data_path in self.data_paths:
            with megfile.smart_open(data_path, 'rb') as f:
                table = pq.read_table(f)
                data = table.to_pylist()
                for i, row in enumerate(data):
                    if row['embedding'] is None:
                        continue
                    heat_map = {'high': 1024, 'middle': 512, 'low': 256}
                    all_path_data.append({
                        'query_idx': i,
                        'caption': row.get('short_prompt', {}),
                        'cn_caption' : row.get('二级', {}),
                        'video_path': row.get('video_path', ''),
                        'embedding': row['embedding'],
                        'label': row.get('labels', '')[:1],
                        # 'heat': heat_map[row.get('heat', 'high')],
                        'heat' : 2048,
                    })

        total_records = len(all_path_data)
        logger.info(f"Total lance datasets loaded: {total_records}")
        random.seed(42)
        random.shuffle(all_path_data)
        chunk_size = self.batch_size
        all_path_data = [all_path_data[i:i + chunk_size] for i in range(0, len(all_path_data), chunk_size)]
        print("Total task batches created:", len(all_path_data), flush=True)

        save_dir = self.output_dir
        results = self.task_management(all_path_data, save_dir=save_dir, source='lance')
        # 清理
        ray.shutdown()
        return results

    def task_management(self, tasks_info, save_dir, source='lance'):
        total_tasks = len(tasks_info)
        progress_reporter = ProgressReporter.remote(total_tasks)
        # 创建任务调度器
        task_scheduler = TaskScheduler(tasks_info, self.num_workers)
        # 创建处理器 Actors
        processors = [TarProcessor.remote(i, progress_reporter, save_dir, self.deduped_data_dir) for i in range(self.num_workers)]
        # 使用动态任务分配
        futures = []
        active_tasks = {}
        # 初始分配任务
        for processor in processors:
            task_id, task = task_scheduler.get_next_task()
            if task:
                # import pdb; pdb.set_trace()
                future = processor.process_tar_file.remote(task_id, task, self.retrieval_threshold, self.top_N)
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
                success, message, repeat_search_times = ray.get(future)
                results.append((success, message, repeat_search_times))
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
                task_id, task = task_scheduler.get_next_task()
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
        
        repeat_search_times = sum([res[2] for res in results if res[0]])
        logger.info(f"Total repeat search times: {repeat_search_times}")

        elapsed_time = time.time() - start_time
        logger.info(f"Total conversion time: {elapsed_time:.2f} seconds")
        
        return results


from my_class.auto_woker import Auto_Worker
def main(auto_data_worker: Auto_Worker, cpu_per_actor = 1, batch_size = 1, dry_run = True):
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout,
    )
    task_name   = auto_data_worker.task_name
    version     = auto_data_worker.version
    s3_path     = auto_data_worker.s3_path
    num_workers = auto_data_worker.smart_num_workers(cpu_per_actor)
    logger      = auto_data_worker.logger
    neighbors_k = auto_data_worker.neighbors_k
    threshold   = auto_data_worker.threshold
    cluster_key = auto_data_worker.cluster_key
    
    retrieval_threshold = auto_data_worker.retrieval_threshold
    top_N       = auto_data_worker.top_N

    querys_parquet = auto_data_worker.querys_parquet
    retrieval_name = auto_data_worker.retrieval_name
    retrieval_dataset = auto_data_worker.remove_dup_data_dir # 使用去重后的数据进行检索，避免召回相似度过高


    if logger:
        logger.info('正在检索数据集上进行相似度计算')
        logger.info('检索数据集：')
        logger.info(f'- {retrieval_dataset}')
    
    OUTPUT_DIR = f'{s3_path}/{task_name}'
    output_dir = f'{OUTPUT_DIR}/retrieval/{version}/{retrieval_name}'
    if logger:
        logger.info('针对相似度进行检索')

    if not dry_run:
        for data_path in querys_parquet:
            print(f'Processing data path: {data_path}')
            converter = ParallelStdTarConverter(
                output_dir          =   output_dir,
                data_paths          =   [data_path], 
                deduped_data_dir    =   retrieval_dataset,
                num_workers         =   num_workers, #18 * 61,  # 假设每个节点16核，6个节点
                batch_size          =   batch_size,
                show_progress       =   True,  # 开启进度显示
                retrieval_threshold =   retrieval_threshold,
                top_N               =   top_N
            )
            # 执行并行转换（使用自定义进度跟踪）
            print("Starting parallel conversion with progress tracking...")
            print(f"Ray Dashboard URL: http://localhost:8265")
            converter.convert(method='progress')
    if logger:
        logger.info('检索完毕：')


if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout,
    )
    
    data_paths = [
        # '/pfs/chenqianli/embedding_retrieval/output/video_query_prompt/filtered_sports_words_lite_100.parquet',
        # '/pfs/chenqianli/embedding_retrieval/output/video_query_prompt/merged_caption_and_baike_with_desc_embed_label.parquet',
        # '/pfs/chenqianli/embedding_retrieval/output/video_query_prompt/balanced_v2_merged_caption_and_baike_with_desc_embed_label_top128.parquet',
        # '/pfs/chenqianli/embedding_retrieval/output/video_query_prompt/balanced_v4_merged_caption_and_baike_with_desc_embed_label_top128.parquet',
        # '/pfs/chenqianli/embedding_retrieval/output/video_query_prompt/duomi_query_prompt_duomi_with_labels.parquet',
        # '/pfs/chenqianli/embedding_retrieval/output/video_query_prompt/sft_query_list_2000_embedding_with_labels.parquet'
        '/pfs/lijundao/workspace/Semi_Automatic_Data_Processing/output/video_query_prompt/sports_prompt_embedding_with_labels.parquet'
    ]
    # dir = '/pfs/chenqianli/embedding_retrieval/output/video_query_prompt/balanced_v2'
    
    # for file in os.listdir(dir):
    #     if file.endswith('.parquet'):
    #         data_paths.append(f'{dir}/{file}')
    # # 创建并行转换器
    # task_name = 'video_retrieval_20251226'
    # OUTPUT_DIR = f'/pfs/chenqianli/embedding_retrieval/output/{task_name}'
    # task_name = '20251225_multi_frame_embedding_retrieval'
    # task_name = '20260117_multi_frame_embedding_retrieval'
    # DATE = '20260120_SFT_key_frame'

    task_name = '20260205_mixed_dataset_embedding_retrieval_v2'
    DATE = '20260205_sports_retrieval'
    OUTPUT_DIR = f's3://multimodal2025-processed/cql_process/embedding_retrieval/{task_name}'
    for data_path in data_paths:
        print(f'Processing data path: {data_path}')
        converter = ParallelStdTarConverter(
            output_dir=f'{OUTPUT_DIR}/retrieval/{DATE}/sport_prompt_retrieval',
            data_paths=[data_path], 
            deduped_data_dir=f'{OUTPUT_DIR}/cluster_classify/{DATE}/merged_classify',
            num_workers= 3800//5, #18 * 61,  # 假设每个节点16核，6个节点
            batch_size=1,
            show_progress=True,  # 开启进度显示
            retrieval_threshold=0.2,
            top_N=5
        )
        # 执行并行转换（使用自定义进度跟踪）
        print("Starting parallel conversion with progress tracking...")
        print(f"Ray Dashboard URL: http://localhost:8265")
        converter.convert(method='progress')