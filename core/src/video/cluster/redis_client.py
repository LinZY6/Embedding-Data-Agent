import json
from typing import cast
import os
from loguru import logger
from typing import Dict, Iterator, Optional
from redis import StrictRedis, ConnectionPool, Redis
from tenacity import retry, wait_fixed, before_sleep_log


class RedisClient:
    """
    The Redis Configuration.
    
    Args:
        redis_conf (dict): The Redis configuration from the YAML file.
    """
    def __init__(self, redis_conf: dict):
        self.redis_url = redis_conf['redis_url']
        self.redis_password = redis_conf['redis_password']
        self.max_pool_size = redis_conf['max_pool_size']
        redis_pool = ConnectionPool.from_url(
            self.redis_url,
            password=self.redis_password,
            max_connections=self.max_pool_size,
            decode_responses=True
        )
        # self._redis_client = StrictRedis(connection_pool=redis_pool)
        self._redis_client = Redis(connection_pool=redis_pool)

    def iter_hash_large(self,
                        key: str,
                        batch: int = 10_000,
                        cursor_file: Optional[str] = None) -> Iterator[tuple[str, str]]:
        """
        流式遍历大 hash，支持断点续扫
        :param key:        Redis hash key
        :param batch:      每批 HSCAN 条数
        :param cursor_file: 保存光标文件路径，None=不续扫
        :yield: (field, value)
        """
        cursor = 0
        if cursor_file and os.path.exists(cursor_file):
            cursor = int(open(cursor_file).read().strip())

        while True:
            cursor, data = self._redis_client.hscan(key, cursor, count=batch)
            for field, value in data.items():
                yield field, value
            if cursor_file:        # 实时落盘，中断可续
                open(cursor_file, "w").write(str(cursor))
            if cursor == 0:
                break

    def write_hash_large(self,
                         key: str,
                         mapping: Dict[str, str],
                         batch: int = 10_000,
                         pipeline: bool = True) -> int:
        """
        批量写回大 hash，默认用 pipeline
        :param key:     Redis hash key
        :param mapping: {field: value} 字典
        :param batch:   每批写入条数
        :param pipeline:是否使用 pipeline
        :return:        已写入 field 总数
        """
        items = list(mapping.items())
        total = len(items)
        written = 0
        logger.info(f"开始批量写入 hash [{key}] 总条数: {total:,}")

        with tqdm(total=total, desc="Writing", unit="field", mininterval=1.0) as pbar:
            if pipeline:
                for i in range(0, total, batch):
                    pipe = self._redis_client.pipeline(transaction=False)
                    for field, value in items[i:i + batch]:
                        pipe.hset(key, field, value)
                    pipe.execute()

                    written += len(items[i:i + batch])
                    pbar.update(len(items[i:i + batch]))

                    # 每 5 万条打印一次心跳
                    if written % 50_000 == 0:
                        logger.info(f"已写入 {written:,} / {total:,}  速率: {pbar.format_dict['rate']:.0f} 条/秒")
            else:
                for field, value in items:
                    self._redis_client.hset(key, field, value)
                    written += 1
                    pbar.update(1)
        logger.info(f"✅ 写入完成，累计 {written:,} 条")
        return written


        # if pipeline:
        #     for i in range(0, len(items), batch):
        #         pipe = self._redis_client.pipeline(transaction=False)
        #         for field, value in items[i:i + batch]:
        #             pipe.hset(key, field, value)
        #         pipe.execute()
        #         total += len(items[i:i + batch])
        # else:
        #     for field, value in items:
        #         self._redis_client.hset(key, field, value)
        #         total += 1
        # return total

    def pipeline(self, transaction=True):
        return self._redis_client.pipeline(transaction=transaction)
    # For Redis List
    @retry(wait=wait_fixed(3), before_sleep=before_sleep_log(logger, 'ERROR'))
    def _llen(self, key: str) -> int:
        return cast(int, self._redis_client.llen(key))
    
    @retry(wait=wait_fixed(3), before_sleep=before_sleep_log(logger, 'ERROR'))
    def _hlen(self, key: str) -> int:
        return int(self._redis_client.hlen(key))

    @retry(wait=wait_fixed(3), before_sleep=before_sleep_log(logger, 'ERROR'))
    def _lrange(self, key: str, start: int, end: int) -> list[str]:
        return cast(list[str], self._redis_client.lrange(key, start, end))
    
    @retry(wait=wait_fixed(3), before_sleep=before_sleep_log(logger, 'ERROR'))
    def _lpush(self, key: str, values: list) -> int:
        return cast(int, self._redis_client.lpush(key, *values))

    @retry(wait=wait_fixed(3), before_sleep=before_sleep_log(logger, 'ERROR'))
    def _rpush(self, key: str, values: list) -> int:
        return cast(int, self._redis_client.rpush(key, *values))

    @retry(wait=wait_fixed(3), before_sleep=before_sleep_log(logger, 'ERROR'))
    def _lpop(self, key: str) -> str:
        return cast(str, self._redis_client.lpop(key))
    
    @retry(wait=wait_fixed(3), before_sleep=before_sleep_log(logger, 'ERROR'))
    def _rpop(self, key: str) -> str:
        return cast(str, self._redis_client.rpop(key))
    
    @retry(wait=wait_fixed(3), before_sleep=before_sleep_log(logger, 'ERROR'))
    def _blpop(self, key: str, timeout: int) -> tuple[str, str]:
        return cast(tuple, self._redis_client.blpop([key], timeout=timeout))
    
    @retry(wait=wait_fixed(3), before_sleep=before_sleep_log(logger, 'ERROR'))
    def _brpop(self, key: str, timeout: int) -> tuple[str, str]:
        return cast(tuple, self._redis_client.brpop([key], timeout=timeout))

    # For Redis Str
    @retry(wait=wait_fixed(3), before_sleep=before_sleep_log(logger, 'ERROR'))
    def _get(self, key: str) -> str:
        return cast(str, self._redis_client.get(key))
    
    @retry(wait=wait_fixed(3), before_sleep=before_sleep_log(logger, 'ERROR'))
    def _set(self, key: str, value: str) -> bool:
        return cast(bool, self._redis_client.set(key, value))

    # For Redis Hash
    @retry(wait=wait_fixed(3), before_sleep=before_sleep_log(logger, 'ERROR'))
    def _hget(self, key: str, key_name: str) -> str:
        return cast(str, self._redis_client.hget(key, key_name))
    
    @retry(wait=wait_fixed(3), before_sleep=before_sleep_log(logger, 'ERROR'))
    def _hset(self, key: str, key_name: str, value: str) -> int:
        return cast(int, self._redis_client.hset(key, key_name, value))

    @retry(wait=wait_fixed(3), before_sleep=before_sleep_log(logger, 'ERROR'))
    def _hdel(self, key: str, key_name: str) -> int:
        return cast(int, self._redis_client.hdel(key, key_name))