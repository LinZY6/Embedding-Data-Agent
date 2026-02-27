import sys
import os
import megfile
from megfile import S3Path, s3_copy
from collections import defaultdict
import ray
from datetime import datetime
from typing import Dict, Any, Tuple, Optional, List, Iterable
import json
import json_repair
import numpy as np
import logging
from webdataset.writer import TarWriter
from typing import BinaryIO, cast
import shutil
from tqdm.auto import tqdm
from ray.experimental import tqdm_ray
import imagehash
from PIL import Image
import tarfile
import requests
from io import BytesIO
from base64 import b64encode
import pandas as pd
import lance
import pyarrow as pa
import cv2
import base64
import tempfile
import concurrent.futures as cf
import time
import random
import gc

logger = logging.getLogger(__name__)
from ....api_key.api_keys import S3_ENVS
os.environ['AWS_ACCESS_KEY_ID'] = S3_ENVS['AWS_ACCESS_KEY_ID']
os.environ['AWS_SECRET_ACCESS_KEY'] = S3_ENVS['AWS_SECRET_ACCESS_KEY']
os.environ['OSS_ENDPOINT'] = S3_ENVS['OSS_ENDPOINT']

def chunked(it: Iterable, size: int):
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf

def extract_key_frame_from_video_bytes(video_bytes: bytes, frame_index: int) -> Optional[bytes]:
    """从视频字节中提取关键帧"""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmpf:
        tmpf.write(video_bytes)
        tmp_path = tmpf.name

    cap = cv2.VideoCapture(tmp_path)
    if not cap.isOpened():
        print(f"Warning: failed to open video")
        cap.release()
        os.remove(tmp_path)
        return None

    # 跳到指定帧
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ret, frame = cap.read()
    cap.release()
    os.remove(tmp_path)  # 删除临时文件

    if not ret or frame is None:
        print(f"Warning: failed to extract frame {frame_index} for row_id={_rowid}")
        key_frame = None
    else:
        key_frame = frame  # BGR 的 numpy 数组
    return key_frame

def get_tag_return_batch(base64_images: List[str],
                         tag_type: str = 'clip_embedding',
                         max_attempts: int = 5,
                         base_sleep: float = 1.0,
                         max_sleep: float = 15.0) -> Optional[dict]:
    """
    批量请求：一次发送多张 base64 图片。
    返回结构期望包含 key: 'embeddings'，其长度与输入一致。
    失败时返回 None。
    """
    api_key = ''
    request_url = 'http://120.48.140.83:688/predict'
    headers = {'Authorization': api_key, 'Content-Type': 'application/json'}
    payload = {'images': base64_images}

    attempt = 0
    while attempt < max_attempts:
        attempt += 1
        try:
            resp = requests.post(request_url, json=payload, headers=headers, timeout=(5, 120))
            if 200 <= resp.status_code < 300:
                try:
                    data = resp.json()
                except Exception as je:
                    logger.warning(f'[{tag_type}] JSON parse error on attempt {attempt}: {je}')
                    data = None
                if data and isinstance(data, dict) and 'embeddings' in data:
                    # 可按需校验长度一致
                    if isinstance(data['embeddings'], list) and len(data['embeddings']) == len(base64_images):
                        return data
                    else:
                        logger.warning(f'[{tag_type}] embeddings size mismatch: '
                                       f'{len(data.get("embeddings", []))} vs {len(base64_images)}')
                        return None
                else:
                    logger.warning(f'[{tag_type}] invalid response structure: {data}')
            else:
                logger.warning(f'[{tag_type}] HTTP {resp.status_code}: {resp.text[:200]}')

        except requests.Timeout:
            logger.warning(f'[{tag_type}] timeout on attempt {attempt}')
        except requests.RequestException as re:
            logger.warning(f'[{tag_type}] request error on attempt {attempt}: {re}')

        # 退避
        sleep_s = min(base_sleep * (2 ** (attempt - 1)), max_sleep)
        time.sleep(sleep_s)

    logger.error(f'[{tag_type}] failed after {max_attempts} attempts')
    return None


def get_tag_return(base64_images: list[str], tag_type: str = 'clip_embedding') -> dict:
    """
    Get tag return on sampled frames.
    This function can be used for: Aesthetic, Watermark, etc.

    Args:
        base64_images (list[str]): List of sampled base64 frames.
        tag_ype (str): Tag type.

    Returns:
        float: Tag result dict.
    """
    all_try_count = 0  # All request times
    exception_count = 0  # Exception times
    max_sleep_time = 15  # Max sleep time

    data = {'images': base64_images}
    max_retry_count = 3

    while exception_count < max_retry_count:
        api_key = ''
        # request_url = 'http://10.184.64.192:8209/predict'
        # request_url = 'http://10.184.64.192:1582/predict'
        request_url = 'http://10.184.65.39:6567/predict'
        # Prepare headers
        headers = {
            'Authorization': api_key,
            'Content-Type': 'application/json'
        }
        try:
            all_try_count += 1
            response = requests.post(request_url, json=data, headers=headers, timeout=120)
            try:
                if response.status_code == 200:
                    return response.json()
                else:
                    logger.warning(
                        f'API request failed in {tag_type} with status {response.status_code}: {response.text}.')
            except Exception as e:
                exception_count += 1
                logger.error(f'Error to get {tag_type}: {e}.')
        except Exception as e:
            logger.error(f'Error to get {tag_type}: {e}.')
        time.sleep(min(all_try_count * 3, max_sleep_time))

    logger.error(f'Request failed after {all_try_count} tries for {tag_type}.')
    return {}


def get_jpeg_base64(image: Image.Image) -> str:
    """
    Get the jpeg base64 of the image.

    Args:
        image (Image.Image): The image.

    Returns:
        str: The jpeg base64 of the image.
    """
    buffer = BytesIO()

    # Method 1: Simply discard alpha channel by converting to RGB
    # This is the simplest approach - PIL will handle the conversion
    if image.mode not in ('RGB', 'L'):
        image = image.convert('RGB')  # Convert other modes to RGB

    image.save(buffer, format='JPEG', quality=90)
    return b64encode(buffer.getvalue()).decode('utf-8')


def resize_image(image: Image.Image, max_size: int = 480) -> Image.Image:
    """
    Resize the image to the maximum size.
    If the image is smaller than the maximum size, return the original image.

    Args:
        image (Image.Image): The image.
        max_size (int): The maximum size.

    Returns:
        Image.Image: The resized image.
    """
    width, height = image.size
    if min(width, height) > max_size:
        resize_ratio = max_size / min(width, height)
        return image.resize((int(width * resize_ratio), int(height * resize_ratio)))
    return image

@ray.remote
class ErrorLogger:
    def __init__(self, out_path: str):
        self.out_path = out_path
        with open(self.out_path, "a", encoding="utf-8") as f:
            f.write("")

    def log(self, tar_path: str, err_msg: str):
        rec = {
            "ts": datetime.utcnow().isoformat() + "Z",
            "tar_path": tar_path,
            "error": err_msg,
        }
        with open(self.out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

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

    def __init__(self, worker_id: int, progress_reporter: ray.ObjectRef, error_logger: ray.ObjectRef):
        """初始化处理器"""
        self.worker_id = worker_id
        self.progress_reporter = progress_reporter
        self.error_logger = error_logger

    def add_columns_skip_existing(self, ds, tbl: pa.Table):
        existing = set(f.name for f in ds.schema)
        to_add_idx = [i for i, name in enumerate(tbl.column_names) if name not in existing]
        if not to_add_idx:
            print("All columns exist, Skipp")
            return
        tbl_filtered = tbl.select(to_add_idx)
        # print("Add column：", [tbl_filtered.field(i).name for i in range(len(to_add_idx))])
        ds.add_columns(tbl_filtered)

    def post_json(self, url, payload, timeout=(5, 1200), max_retries=5, backoff_base=1.0):
        """
        带重试的请求函数：
        - max_retries: 最大重试次数（含首次）
        - backoff_base: 重试等待基数（秒），每次指数增加并加随机抖动
        """
        HEADERS = {"Content-Type": "application/json"}
        for attempt in range(1, max_retries + 1):
            try:
                with requests.Session() as s:
                    s.headers.update(HEADERS)
                    resp = s.post(url, json=payload, timeout=timeout)
                    resp.raise_for_status()
                    return resp.json()
            except Exception as e:
                if attempt == max_retries:
                    raise
                else:
                    sleep_time = backoff_base * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
                    time.sleep(sleep_time)

    def safe_int(self, x, default=0):
        try:
            if isinstance(x, str) and x.strip() == "":
                return default
            return int(float(x))
        except (ValueError, TypeError):
            return default

    def safe_float(self, x, default=0.0):
        try:
            if isinstance(x, str) and x.strip() == "":
                return default
            return float(x)
        except (ValueError, TypeError):
            return default



    def process_tar_file(self, task_id: str, tar_path_batch: List[str]) -> Tuple[bool, str]:
        """处理单个 TAR 文件，带进度报告"""
        BATCH_SIZE = 50

        from ....api_key.api_keys import S3_ENVS
        storage_options = {
            'access_key_id': S3_ENVS["AWS_ACCESS_KEY_ID"],
            'secret_access_key': S3_ENVS["AWS_SECRET_ACCESS_KEY"],
            'aws_endpoint': 'https://s3.bj.bcebos.com',
            'region': 'shanghai',
            'timeout': '600s'
        }
        need_processed_count = 0
        try:
            ray.get(self.progress_reporter.report_start.remote(task_id, len(tar_path_batch)))

            start_time = time.time()
            processed_count = 0
            skipped_count = 0

            for tar_path_dict in tar_path_batch:
                try:
                    # print(f"Worker {self.worker_id}: Processing {tar_path_dict}", flush=True)

                    ds = lance.dataset(tar_path_dict, storage_options=storage_options)
                    num_rows = ds.count_rows()
                    if num_rows == 0:
                        print(f"[Skip] {tar_path_dict} is empty, skipping.", flush=True)
                        skipped_count += 1
                        continue

                    # existing_cols = {field.name for field in ds.schema}
                    # required_cols = {"key_frame_tag_embedding_vclip"}
                    # if required_cols.issubset(existing_cols):
                    #     print(f"[Skip] {tar_path_dict} already has all required columns, skipping.", flush=True)
                    #     skipped_count += 1
                    #     continue

                    need_processed_count += 1
                    # _rowids = []
                    rowids = []
                    all_embedding = []
                    for batch in ds.to_batches(columns=['video_bytes', 'high_quality_frame_index', 'key_frame_tag_embedding_vclip'], with_row_id=True):
                        row_nums = batch.num_rows
                        key_frames = []
                        for i in range(row_nums):
                            _rowid = batch['_rowid'][i].as_py()
                            rowids.append(_rowid)
                            key_frame_embedding = batch['key_frame_tag_embedding_vclip'][i].as_py()
                            if key_frame_embedding is not None:
                                continue
                            frame_index = batch['high_quality_frame_index'][i].as_py()
                            video_bytes = batch['video_bytes'][i].as_py()
                            key_frame = extract_key_frame_from_video_bytes(video_bytes, frame_index)
                            if key_frame is None:
                                continue
                            key_frame = cv2.cvtColor(key_frame, cv2.COLOR_BGR2RGB)
                            pil_image = Image.fromarray(key_frame)
                            pil_image = resize_image(pil_image, max_size=336)
                            pil_image_base64 = get_jpeg_base64(pil_image)
                            key_frames.append(pil_image_base64)
                        batch_embedding = get_tag_return_batch(key_frames)
                        all_embedding.extend(batch_embedding['embeddings'])
                    if not all_embedding:
                        print(f"[Skip] {tar_path_dict} has no valid key frames, skipping.", flush=True)
                        skipped_count += 1
                        continue

                    del key_frames, key_frame, pil_image
                    gc.collect()

                    emb_dim = len(all_embedding[0])
                    flat = np.asarray(all_embedding, dtype=np.float32).reshape(-1)
                    values = pa.array(flat, type=pa.float32())
                    embedding_col = pa.FixedSizeListArray.from_arrays(values, list_size=emb_dim)

                    tbl = pa.Table.from_arrays(
                        [embedding_col],
                        names=["key_frame_tag_embedding_vclip"]
                    )
                    # self.add_columns_skip_existing(ds, tbl)
                    # 用 merge_update 按 _rowid 更新到 ds，而不是 add_columns 整列追加
                    # ds.merge_update(
                    #     updates=tbl,
                    #     on="_rowid",
                    #     when_matched={"key_frame_tag_embedding_vclip": "updates.key_frame_tag_embedding_vclip"},
                    #     when_not_matched=None,
                    # )

                    del tbl, rowids, flat, values, embedding_col
                    gc.collect()
                    processed_count += 1

                except Exception as e:
                    skipped_count += 1
                    err_msg = f"{type(e).__name__}: {e}"
                    print(f"Error reading {tar_path_dict}: {err_msg}", flush=True)
                    self.error_logger.log.remote(tar_path_dict, err_msg)

            elapsed_time = time.time() - start_time
            message = (
                f"Worker {self.worker_id}: "
                f"Processed: {processed_count}, Skipped: {skipped_count}, "
                f"Time: {elapsed_time:.2f}s")

            # 报告完成
            ray.get(self.progress_reporter.report_complete.remote(task_id, True, message))
            return True, message, need_processed_count

        except Exception as e:
            error_message = f"Worker {self.worker_id}: Error processing tar path batch: {str(e)}"
            ray.get(self.progress_reporter.report_complete.remote(task_id, False, error_message))
            return False, error_message, need_processed_count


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
                 s3_tar_path_data: List[str],
                 error_log_path: str,
                 chunk_size: int = 1,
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
        self.s3_tar_path_data = s3_tar_path_data
        self.chunk_size = chunk_size
        self.error_log_path = error_log_path
        logger.info(
            f"Initialized ParallelStdTarConverter: {self.num_workers} workers, show_progress={self.show_progress}")

    def convert_with_progress(self):
        """使用改进的并行转换，带进度显示"""
        # 初始化 Ray
        if not ray.is_initialized():
            from ....api_key.api_keys import S3_ENVS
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

        logger.info(f'load tar path from {self.s3_tar_path_data}')
        tar_paths_data = self.s3_tar_path_data
        all_tar_paths = []
        for tar_path in tar_paths_data:
            with megfile.smart_open(tar_path, 'r', encoding='utf-8') as f:
                tar_path_data = json.load(f)
                all_tar_paths.extend(tar_path_data)

        logger.info(f"Total {len(all_tar_paths)} parquet files to process.")

        # 准备任务列表：每个元素是一个 tar_path_batch (List[str])
        tasks = all_tar_paths
        random.seed(42)
        random.shuffle(tasks)
        tasks = [tasks[i:i + self.chunk_size]
                 for i in range(0, len(tasks), self.chunk_size)]
        # 例如你之前的切片:
        # tasks = tasks[230000 + 200000:]

        total_tasks = len(tasks)
        logger.info(f'Total tasks (batches of {self.chunk_size}): {total_tasks}')

        # 创建进度报告器 & 错误报告器
        progress_reporter = ProgressReporter.remote(total_tasks)
        error_logger = ErrorLogger.remote(self.error_log_path)

        # 任务队列索引
        next_task_idx = 0

        # 正在运行的 {future: (actor, task_id)}
        running = {}

        # 进度条设置
        if self.show_progress:
            pbar = tqdm(total=total_tasks, desc="Processing TAR files",
                        dynamic_ncols=True, maxinterval=1)
            pbar.update(0)
            pbar.refresh()

        start_time = time.time()
        results = []

        # 主循环：直到所有任务都启动且完成
        while next_task_idx < total_tasks or running:
            # 如果还有空位可以启动新任务，则尽量启动
            while next_task_idx < total_tasks and len(running) < self.num_workers:
                task = tasks[next_task_idx]
                task_id = f"task_{next_task_idx}"
                next_task_idx += 1

                # 为这个任务创建一个新的 actor
                processor = TarProcessor.remote(
                    next_task_idx, progress_reporter, error_logger
                )
                future = processor.process_tar_file.remote(task_id, task)
                running[future] = (processor, task_id)

            if not running:
                # 没有在跑的任务且没有剩余任务
                break

            # 等待任意一个任务完成
            ready_futures, _ = ray.wait(
                list(running.keys()), num_returns=1, timeout=5.0
            )
            if not ready_futures:
                continue

            for future in ready_futures:
                processor, task_id = running.pop(future)

                # 获取结果
                success, message, need_processed_count = ray.get(future)
                results.append((success, message, need_processed_count))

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

                # 这里不需要手动 kill actor，函数返回后 actor 自然会结束，
                # 当没有引用时会被 Ray 清理。
                del processor  # 可选：显式删除本地引用

        end_time = time.time()
        total_time = end_time - start_time
        print("total_time: ", total_time)

        if self.show_progress:
            pbar.close()

        final_progress = ray.get(progress_reporter.get_progress.remote())
        logger.info(
            f"Conversion completed: {final_progress['completed']} succeeded, "
            f"{final_progress['failed']} failed, "
            f"Total time: {final_progress['elapsed_time']:.2f}s"
        )

        ray.shutdown()
        return results

    def convert(self):
        start_time = time.time()

        logger.info("Using custom progress tracking")
        results = self.convert_with_progress()
        
        all_need_processed_count = sum(r[2] for r in results)
        logger.info(f"Total need processed count: {all_need_processed_count}")

        elapsed_time = time.time() - start_time
        logger.info(f"Total conversion time: {elapsed_time:.2f} seconds")

        return results


if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout,
        force=True,
    )
    root_dir = '/pfs/lijundao/Task_20250114/output'

    tar_paths = megfile.smart_glob(f"{root_dir}/**/*.json")

    # 创建并行转换器
    error_log_path = "/pfs/chenqianli/video_similarity_dedup/output/ray_generate_embedding/error_log.jsonl"

    # 创建并行转换器
    converter = ParallelStdTarConverter(
        s3_tar_path_data=tar_paths,
        error_log_path=error_log_path,
        chunk_size=100,
        num_workers=18 * 61,
        show_progress=True,  # 开启进度显示
    )
    # 执行并行转换（使用自定义进度跟踪）
    print("Starting parallel conversion with progress tracking...")
    print(f"Ray Dashboard URL: http://localhost:8265")
    converter.convert()