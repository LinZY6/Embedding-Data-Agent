


big_rowid_path = '/pfs/chenqianli/embedding_retrieval/output/big_rowid_resampled_status/label_source_stats.json'

deduped_and_resample_stats_path = '/pfs/chenqianli/embedding_retrieval/output/stats/deduped_and_resample_stats.csv'

if __name__ == '__main__':
    
    import json
    import megfile
    import csv

    with open(big_rowid_path, 'r') as f:
        label_source_stats = json.load(f)

    with megfile.smart_open(deduped_and_resample_stats_path, 'r') as f:
        reader = csv.DictReader(f)
        deduped_data = {}
        for row in reader:
            deduped_data[row['label']] = row
    
    label_percent_stats = []
    cnt = 0
    for label, source_stats in label_source_stats.items():
        total_count = sum(source_stats.values())
        label = label.split('_')[1]
        label_percent_stats.append({
            'label': label,
            'total_count': total_count,
            'cluster_cnt': deduped_data.get(label, {}).get('cluster_cnt', 0),
            'big_rowid_cluster_percent': f'{total_count / int(deduped_data.get(label, {}).get("cluster_cnt", 0)):.2f}',
            'resampled_cnt': deduped_data.get(label, {}).get('resampled_cnt', 0),
            'big_rowid_resampled_percent': f'{total_count / int(deduped_data.get(label, {}).get("resampled_cnt", 0)):.2f}',
        })
        # import pdb; pdb.set_trace()
        if int(deduped_data.get(label, {}).get("cluster_cnt", 0)) < 3000:
            cnt += total_count
    print(f'Number of labels with cluster_cnt < 3000: {cnt}')
    # save_path = '/pfs/chenqianli/embedding_retrieval/output/big_rowid_resampled_status/big_rowid_percent_stats.parquet'
    # with megfile.smart_open(save_path, 'wb') as f:
    #     import pyarrow as pa
    #     import pyarrow.parquet as pq

    #     table = pa.Table.from_pylist(label_percent_stats)
    #     pq.write_table(table, f)