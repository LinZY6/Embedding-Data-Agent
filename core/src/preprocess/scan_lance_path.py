# src/preprocess/scan_lance_path.py

import os
import json
import argparse
import megfile
from megfile import S3Path
import multiprocessing
from functools import partial


def scan_restore_tar_paths(input_tuple, dry_run=False):
    output_dir, source_dir = input_tuple

    save_path = f'{output_dir}_lance_list.json'

    if dry_run:
        print(f"[DRY-RUN] 跳过写入 → 目标文件: {save_path}")
        print(f"[DRY-RUN] 来源: {source_dir}")
        # 可以选择真的扫描一下数量，但不写文件
        try:
            all_paths = megfile.smart_glob(f"{source_dir}/**/*.lance")
            paths = [p for p in all_paths if "/data/" not in p]
            print(f"[DRY-RUN] 预计找到 {len(paths)} 个 .lance 文件")
        except Exception as e:
            print(f"[DRY-RUN] 扫描失败: {e}")
        return

    # 正常逻辑
    print(f'Scanning lance paths in {source_dir}...')
    if os.path.exists(save_path):
        print(f'{save_path} already exists, skipping...')
        return

    if source_dir.endswith('/'):
        source_dir = source_dir[:-1]

    all_paths = megfile.smart_glob(f"{source_dir}/**/*.lance")
    paths = [p for p in all_paths if "/data/" not in p]

    print('Total lance files found:', len(paths))
    if len(paths) == 0:
        print(f'No lance files found in {source_dir}, skipping saving.')
        return

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with megfile.smart_open(save_path, 'w') as f:
        json.dump(paths, f)
    print(f'Saved lance paths from {source_dir} to {save_path}')


def main():
    parser = argparse.ArgumentParser(description="扫描 S3 中的 lance 文件并生成列表")
    parser.add_argument('--root-dirs', nargs='+', required=True,
                        help="要扫描的根目录列表")
    parser.add_argument('--output-dir', required=True,
                        help="json 文件存放根目录")
    parser.add_argument('--workers', type=int, default=multiprocessing.cpu_count(),
                        help="并行进程数")
    parser.add_argument('--force', action='store_true',
                        help="强制重新扫描")
    parser.add_argument('--dry-run', action='store_true',
                        help="模拟运行，不写入任何文件")

    args = parser.parse_args()

    source_dir_list = []
    output_dir_list = []

    for root_dir in args.root_dirs:
        root_dir = root_dir.rstrip('/')
        try:
            sub_dirs = megfile.s3_listdir(root_dir + '/')
        except Exception as e:
            print(f"无法列出 {root_dir} 子目录: {e}")
            continue

        root_name = root_dir.split('/')[-1]

        for sub in sub_dirs:
            full_source = f"{root_dir}/{sub}"
            full_output_prefix = f"{args.output_dir}/{root_name}/{sub}"
            source_dir_list.append(full_source)
            output_dir_list.append(full_output_prefix)

    if not source_dir_list:
        print("没有找到任何子目录，退出")
        return

    print(f'共发现 {len(source_dir_list)} 个子目录，开始扫描...')

    if not args.force:
        first_save = f"{output_dir_list[0]}_lance_list.json"
        if os.path.exists(first_save):
            print(f"已有输出 {first_save}，且未使用 --force，跳过")
            return

    os.makedirs(args.output_dir, exist_ok=True)

    with multiprocessing.Pool(args.workers) as pool:
        list(pool.imap_unordered(
            lambda t: scan_restore_tar_paths(t, dry_run=args.dry_run),
            zip(output_dir_list, source_dir_list),
            chunksize=1
        ))

    print('Scan complete')


if __name__ == '__main__':
    main()