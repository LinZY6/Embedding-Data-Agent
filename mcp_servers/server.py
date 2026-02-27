import os
import sys
from streamlit import status
import uvicorn
from mcp.server.fastmcp import FastMCP
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.my_class.auto_woker import Auto_Worker  # 确保路径正确
import uuid
import logging
from typing import List

# 配置日志格式
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    filename='/pfs/lijundao/Multimodal-Data-Worker/logs/mcp_workers.log'
)
logger = logging.getLogger("DataCleaningAgent")


from core.src.video.cluster._00_ray_batch_extract_embedding import main as extract_embedding
from core.src.preprocess.scan_extract_embedding_paths import main as extract_tar_list
from core.src.video.cluster._01_ray_batch_cluster import main as batch_cluster
from core.src.video.cluster._02_ray_batch_classify import main as batch_classify
from core.src.video.cluster._03_ray_merge_data import main as merge_data
from core.src.video.cluster._04_ray_calculate_distance import main as calc_dist
from core.src.video.cluster._05_ray_extract_redup_data import main as extract_redup_data
from core.src.video.cluster._06_ray_delete_redup_data import main as delete_redup_data
from core.src.video.resample._00_0_ray_get_resample_threshold import main as get_resample_threshold
from core.src.video.resample._01_ray_resample_clusters import main as resample_clusters


# 创建 MCP 服务
mcp = FastMCP("DataCleaningServer")

# 存储活跃的 worker 实例
active_workers = dict()

@mcp.resource("config://agent_skills")
def get_agent_skills() -> str:
    """获取 Agent 的操作规范和技能手册"""
    with open("docs/agent_skills.md", "r") as f:
        return f.read()


@mcp.tool()
def build_worker(
    task_name: str,
    version: str = "v1",
    s3_path: str = "s3://multimodal2025-processed/default",
    bos_path: str = "/pfs/lijundao/Auto_Data_Worker",
    num_ray_cpus: int = 610,
    n_clusters: int = 100000,
    threshold: str = "0.98",
    exp_num: int = 10000000
) -> str:
    """根据参数构建并初始化一个 Auto_Worker 实例。
    
    """
    try:
        # 1. 这里的 filter_func 暂时使用你定义的固定逻辑
        from configs.filter_rules import default_filter_func 
        
        # 2. 实例化 Worker
        worker = Auto_Worker(
            task_name=task_name,
            version=version,
            s3_path=s3_path,
            bos_path=bos_path,
            num_ray_cpus=num_ray_cpus,
            n_clusters=n_clusters,
            threshold=threshold,
            exp_num=exp_num,
            filter_func=default_filter_func,
            required_cols=["tag_embedding_vclip", "width", "height", "uuid", "fps"],
            lance_list=[],
            embedding_data_list = ['/pfs/lijundao/Auto_Data_Worker/output/scan_tar_paths/embedding_retrieval_tar_list/20260211_chunjie_70M/video_embedding']
        )
        
        # 3. 存储实例以便后续步骤（如 extract_embedding）调用
        worker_id = f"worker_{uuid.uuid4().hex[:8]}"
        active_workers[worker_id] = (worker, "等待任务")
        logger.info(f"[BUILD_SUCCESS] ID: {worker_id} | Config: {worker.__dict__}")
        # print(worker)
        # return f"✅ Worker 构建成功！\nID: {worker_id}\n任务名: {task_name}\n阈值: {threshold}\nRay CPUs: {num_ray_cpus}"
        return f"✅ Worker 构建成功！\n"+f"worker_id: {worker_id}\n"
    
    except Exception as e:
        return f"❌ Worker 构建失败: {str(e)}"

@mcp.tool()
def get_worker_status(worker_id: str) -> str:
    """查询指定 Worker 的配置和就绪状态"""
    worker, status = active_workers.get(worker_id)
    if not worker:
        return "未找到该 Worker 实例。"
    return f"Worker {worker_id} 隶属于任务: {worker.task_name}, 版本: {worker.version}, 当前状态: {status}"


@mcp.tool()
def cluster_data(worker_id: str) -> str:
    """让指定Worker进行数据聚类"""
    worker, _ = active_workers.get(worker_id)
    # worker = Auto_Worker()
    if not worker:
        return "未找到该 Worker 实例。"
    # 数据核验
    if worker.n_clusters is None:
        return f"[ERROR]Worker {worker_id} 不存在聚类数量，无法聚类，请向用户确认聚类数量。"
    if worker.embedding_data_list is None:
        return f"[ERROR]Worker {worker_id} 不存在聚类数据，无法聚类，请向用户确认聚类数据。"

    batch_cluster(worker, dry_run=True)
    batch_classify(worker, dry_run=True)
    merge_data(worker, dry_run=True)
    logger.info(f"[CLUSTER_SUCCESS] ID: {worker_id} | Config: {worker.__dict__}")
    return f"Worker {worker_id} 已完成聚类任务: 聚类数据位于{worker.native_merge_dir}"

@mcp.tool()
def rebalance_data(worker_id: str) -> str:
    """让指定Worker进行数据rebalance"""
    worker, _ = active_workers.get(worker_id)
    if not worker:
        return "未找到该 Worker 实例。"
    get_resample_threshold(worker, dry_run=True)
    resample_clusters(worker, dry_run = True)
    logger.info(f"[REBALANCE_SUCCESS] ID: {worker_id} | Config: {worker.__dict__}")
    return f"Worker {worker_id} 已完成rebalance任务: rebalance数据位于{worker.rebalance_data_dir}"

if __name__ == "__main__":
    mcp.run(transport="sse")