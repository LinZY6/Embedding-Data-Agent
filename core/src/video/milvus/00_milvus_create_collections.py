# create_collections.py
from pymilvus import (
    connections, FieldSchema, CollectionSchema, utility,
    DataType, Collection
)
from config import (
    MILVUS_HOST, MILVUS_PORT, MILVUS_USER, MILVUS_PASSWORD, DIM,
    COLLECTION_NAMES, PARTITIONS_PER_COLLECTION
)


def create_collection_if_not_exists(name: str):
    if name in utility.list_collections():
        print(f"Collection {name} already exists, delete.")
        utility.drop_collection(name)
    #     print(f"Collection {name} already exists.")
        # return Collection(name)

    row_id_field = FieldSchema(
        name="lance_path_row_id",
        dtype=DataType.VARCHAR,
        is_primary=True,
        auto_id=False,
        max_length=512,
    )

    embedding_field = FieldSchema(
        name="embedding",
        dtype=DataType.FLOAT_VECTOR,
        dim=DIM
    )

    width = FieldSchema(
        name="width",
        dtype=DataType.INT64,
        auto_id=False
    )

    height = FieldSchema(
        name="height",
        dtype=DataType.INT64,
        auto_id=False
    )

    duration = FieldSchema(
        name="duration",
        dtype=DataType.FLOAT,
        auto_id=False
    )

    # 你可以根据业务加更多字段，比如 user_id, ts, category 等
    fields = [row_id_field, embedding_field, width, height, duration]

    schema = CollectionSchema(
        fields=fields,
        description="1B-scale embedding collection (normalized, cosine via IP)"
    )

    coll = Collection(
        name=name,
        schema=schema
    )
    print(f"Created collection: {name}")
    return coll


def main():
    connections.connect("default", host=MILVUS_HOST, port=MILVUS_PORT, user=MILVUS_USER, password=MILVUS_PASSWORD)

    for coll_name in COLLECTION_NAMES:
        coll = create_collection_if_not_exists(coll_name)

        # 创建 Partition（可选）
        # for p in PARTITIONS_PER_COLLECTION:
        #     if not coll.has_partition(p):
        #         coll.create_partition(p)
        #         print(f"  Created partition {p} in {coll_name}")
        #     else:
        #         print(f"  Partition {p} already exists in {coll_name}")

    print("Done.")


if __name__ == "__main__":
    main()