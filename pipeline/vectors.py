"""Thin wrapper over the boto3 's3vectors' client. Every AWS call lives here."""

import time
from concurrent.futures import ThreadPoolExecutor

from botocore.exceptions import ClientError

BATCH = 500
FILTERABLE = ("year", "issue_date", "page")
NON_FILTERABLE = ["text", "bbox"]
MAX_TEXT_BYTES = 30_000
RETRYABLE = {
    "TooManyRequestsException", "ServiceUnavailableException",
    "InternalServerException", "RequestTimeoutException",
}
MAX_ATTEMPTS = 6
# Values are sent as JSON text: 5 decimals is about half the bytes of a full float repr,
# and moves a unit vector's cosine by < 1e-4. Storage is float32 either way.
DECIMALS = 5


def client_config(bulk: bool = False):
    from botocore.config import Config

    if bulk:
        # Uploads: multi-MB requests over a home uplink; a slow or dropped send is retried.
        return Config(connect_timeout=10, read_timeout=120,
                      retries={"max_attempts": 10, "mode": "standard"})
    # Fail fast: a hung query must not hold a worker thread for minutes.
    return Config(connect_timeout=3, read_timeout=10,
                  retries={"max_attempts": 3, "mode": "standard"})


def make_client(region: str, bulk: bool = False):
    import boto3

    return boto3.client("s3vectors", region_name=region, config=client_config(bulk))


def scans_client_config():
    from botocore.config import Config

    # The API's scan stage is optional and has its own budget (scan_timeout): one quick try.
    return Config(connect_timeout=2, read_timeout=5, retries={"total_max_attempts": 1})


def make_s3_client(region: str, bulk: bool = False):
    import boto3
    from botocore.config import Config

    # SigV4 for presigned page URLs. Uploads retry patiently; the API fails fast.
    base = client_config(bulk) if bulk else scans_client_config()
    return boto3.client("s3", region_name=region, config=base.merge(Config(signature_version="s3v4")))


def _code(e: ClientError) -> str:
    return e.response.get("Error", {}).get("Code", "")


def index_exists(client, bucket: str, index: str) -> bool:
    try:
        client.get_index(vectorBucketName=bucket, indexName=index)
        return True
    except ClientError as e:
        if _code(e) == "NotFoundException":
            return False
        raise


def create_index(client, bucket: str, index: str) -> None:
    try:
        client.create_vector_bucket(vectorBucketName=bucket)
    except ClientError as e:
        if _code(e) != "ConflictException":  # bucket already exists
            raise
    client.create_index(
        vectorBucketName=bucket,
        indexName=index,
        dataType="float32",
        dimension=1024,
        distanceMetric="cosine",
        metadataConfiguration={"nonFilterableMetadataKeys": NON_FILTERABLE},
    )


def _truncate_utf8(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore")


def chunk_metadata(chunk: dict) -> dict:
    return {
        "year": int(chunk["issue_date"][:4]),
        "issue_date": chunk["issue_date"],
        "page": chunk["page"],
        "text": _truncate_utf8(chunk["text_clean"], MAX_TEXT_BYTES),
        "bbox": chunk["bbox"],
    }


def _with_retry(call, sleep):
    for attempt in range(MAX_ATTEMPTS):
        try:
            return call()
        except ClientError as e:
            if _code(e) not in RETRYABLE or attempt == MAX_ATTEMPTS - 1:
                raise
            sleep(2 ** attempt)


def put_vectors(client, bucket: str, index: str, items, sleep=time.sleep, workers: int = 1) -> None:
    payload = []
    for key, vector, metadata in items:
        rounded = [round(float(x), DECIMALS) for x in vector]
        if any(x != 0 for x in rounded):
            payload.append({"key": key, "data": {"float32": rounded}, "metadata": metadata})
    batches = [payload[i : i + BATCH] for i in range(0, len(payload), BATCH)]

    def send(batch):
        _with_retry(lambda: client.put_vectors(
            vectorBucketName=bucket, indexName=index, vectors=batch), sleep)

    if workers <= 1 or len(batches) <= 1:
        for batch in batches:
            send(batch)
        return
    # Parallel requests fill the uplink; any failure is raised after the in-flight ones end.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in [pool.submit(send, b) for b in batches]:
            future.result()


def delete_keys(client, bucket: str, index: str, keys: list[str], sleep=time.sleep) -> None:
    for i in range(0, len(keys), BATCH):
        batch = keys[i : i + BATCH]
        _with_retry(lambda: client.delete_vectors(
            vectorBucketName=bucket, indexName=index, keys=batch), sleep)


def year_filter(year_from: int | None, year_to: int | None) -> dict | None:
    cond = {}
    if year_from is not None:
        cond["$gte"] = year_from
    if year_to is not None:
        cond["$lte"] = year_to
    return {"year": cond} if cond else None


def query(client, bucket: str, index: str, vector: list[float], top_k: int,
          flt: dict | None = None) -> list[dict]:
    kwargs = dict(vectorBucketName=bucket, indexName=index, topK=top_k,
                  queryVector={"float32": vector}, returnMetadata=True, returnDistance=True)
    if flt:
        kwargs["filter"] = flt
    resp = client.query_vectors(**kwargs)
    return [{"key": v["key"], "distance": v.get("distance"), "metadata": v.get("metadata", {})}
            for v in resp["vectors"]]
