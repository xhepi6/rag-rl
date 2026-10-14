"""Test doubles: no model downloads, no network, no AWS."""

import hashlib
import io
import math

import numpy as np
from botocore.exceptions import ClientError

DIM = 1024


class FakeEmbedder:
    name = "fake"

    def __init__(self):
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, text in enumerate(texts):
            seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "little")
            v = np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)
            out[i] = v / np.linalg.norm(v)
        return out


def client_error(code: str, op: str = "PutVectors") -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": code}}, op)


class FakeS3Vectors:
    """In-memory stand-in for boto3.client('s3vectors')."""

    def __init__(self):
        self.buckets: set[str] = set()
        self.indexes: dict[tuple[str, str], dict] = {}
        self.vectors: dict[tuple[str, str], dict[str, dict]] = {}
        self.calls: list[tuple[str, dict]] = []
        self.fail_next: list = []  # exceptions (or None) for the next put_vectors calls, in order

    def _log(self, name, kwargs):
        self.calls.append((name, kwargs))

    def get_index(self, vectorBucketName, indexName):
        self._log("get_index", {"vectorBucketName": vectorBucketName, "indexName": indexName})
        key = (vectorBucketName, indexName)
        if key not in self.indexes:
            raise client_error("NotFoundException", "GetIndex")
        return {"index": self.indexes[key]}

    def create_vector_bucket(self, vectorBucketName):
        self._log("create_vector_bucket", {"vectorBucketName": vectorBucketName})
        if vectorBucketName in self.buckets:
            raise client_error("ConflictException", "CreateVectorBucket")
        self.buckets.add(vectorBucketName)
        return {}

    def create_index(self, vectorBucketName, indexName, dataType, dimension,
                     distanceMetric, metadataConfiguration):
        self._log("create_index", {
            "vectorBucketName": vectorBucketName, "indexName": indexName, "dataType": dataType,
            "dimension": dimension, "distanceMetric": distanceMetric,
            "metadataConfiguration": metadataConfiguration,
        })
        if vectorBucketName not in self.buckets:
            raise client_error("NotFoundException", "CreateIndex")
        self.indexes[(vectorBucketName, indexName)] = {
            "dimension": dimension, "distanceMetric": distanceMetric,
            "metadataConfiguration": metadataConfiguration,
        }
        self.vectors[(vectorBucketName, indexName)] = {}
        return {"indexArn": f"arn:fake:{vectorBucketName}/{indexName}"}

    def put_vectors(self, vectorBucketName, indexName, vectors):
        self._log("put_vectors", {"vectorBucketName": vectorBucketName, "indexName": indexName,
                                  "count": len(vectors)})
        if self.fail_next:
            err = self.fail_next.pop(0)  # None = let this call succeed
            if err is not None:
                raise err
        assert len(vectors) <= 500
        store = self.vectors[(vectorBucketName, indexName)]
        for v in vectors:
            data = v["data"]["float32"]
            assert len(data) == DIM
            assert any(x != 0 for x in data)
            store[v["key"]] = {"data": data, "metadata": v.get("metadata", {})}
        return {}

    def delete_vectors(self, vectorBucketName, indexName, keys):
        self._log("delete_vectors", {"vectorBucketName": vectorBucketName, "indexName": indexName,
                                     "keys": list(keys)})
        assert len(keys) <= 500
        store = self.vectors[(vectorBucketName, indexName)]
        for k in keys:
            store.pop(k, None)
        return {}

    def query_vectors(self, vectorBucketName, indexName, topK, queryVector,
                      returnMetadata=False, returnDistance=False, filter=None):
        self._log("query_vectors", {"topK": topK, "filter": filter})
        q = np.array(queryVector["float32"], dtype=np.float32)
        results = []
        for key, item in self.vectors[(vectorBucketName, indexName)].items():
            meta = item["metadata"]
            if filter and not _matches(meta, filter):
                continue
            v = np.array(item["data"], dtype=np.float32)
            dist = 1.0 - float(q @ v / (np.linalg.norm(q) * np.linalg.norm(v)))
            results.append((dist, key, meta))
        results.sort(key=lambda r: r[0])
        out = []
        for dist, key, meta in results[:topK]:
            entry = {"key": key}
            if returnDistance:
                entry["distance"] = dist
            if returnMetadata:
                entry["metadata"] = meta
            out.append(entry)
        return {"vectors": out, "distanceMetric": "cosine"}


def _matches(meta: dict, flt: dict) -> bool:
    if "$and" in flt:
        return all(_matches(meta, f) for f in flt["$and"])
    for field, cond in flt.items():
        value = meta.get(field)
        if not isinstance(cond, dict):
            cond = {"$eq": cond}
        for op, arg in cond.items():
            if value is None:
                return False
            if op == "$eq" and value != arg:
                return False
            if op == "$gte" and not value >= arg:
                return False
            if op == "$lte" and not value <= arg:
                return False
    return True


def is_unit(v) -> bool:
    return math.isclose(float(np.linalg.norm(v)), 1.0, abs_tol=1e-3)


class FakeS3:
    """In-memory stand-in for the boto3 S3 client (only the calls this project makes)."""

    def __init__(self):
        self.buckets: dict[str, dict[str, bytes]] = {}
        self.public_access: dict[str, dict] = {}
        self.content_types: dict[str, str] = {}
        self.metadata: dict[str, dict] = {}
        self.calls: list[tuple[str, dict]] = []
        self.fail_next: list = []

    def _log(self, name, kwargs):
        self.calls.append((name, kwargs))
        if self.fail_next:
            err = self.fail_next.pop(0)
            if err is not None:
                raise err

    def head_bucket(self, Bucket):
        self._log("head_bucket", {"Bucket": Bucket})
        if Bucket not in self.buckets:
            raise client_error("404", "HeadBucket")
        return {}

    def create_bucket(self, Bucket, **kwargs):
        self._log("create_bucket", {"Bucket": Bucket, **kwargs})
        self.buckets.setdefault(Bucket, {})
        return {}

    def put_public_access_block(self, Bucket, PublicAccessBlockConfiguration):
        self._log("put_public_access_block", {"Bucket": Bucket})
        self.public_access[Bucket] = PublicAccessBlockConfiguration
        return {}

    def put_object(self, Bucket, Key, Body, ContentType=None, CacheControl=None, Metadata=None):
        self._log("put_object", {"Bucket": Bucket, "Key": Key})
        self.buckets[Bucket][Key] = bytes(Body)
        self.content_types[Key] = ContentType
        self.metadata[Key] = Metadata or {}
        return {}

    def head_object(self, Bucket, Key):
        self._log("head_object", {"Bucket": Bucket, "Key": Key})
        if Key not in self.buckets.get(Bucket, {}):
            raise client_error("403", "HeadObject")  # no ListBucket: S3 answers 403, not 404
        return {"Metadata": self.metadata.get(Key, {})}

    def get_object(self, Bucket, Key):
        self._log("get_object", {"Bucket": Bucket, "Key": Key})
        if Key not in self.buckets.get(Bucket, {}):
            raise client_error("NoSuchKey", "GetObject")
        return {"Body": io.BytesIO(self.buckets[Bucket][Key]), "Metadata": self.metadata.get(Key, {})}

    def generate_presigned_url(self, ClientMethod, Params, ExpiresIn):
        return (f"https://{Params['Bucket']}.s3.amazonaws.com/{Params['Key']}"
                f"?X-Amz-Expires={ExpiresIn}&X-Amz-Signature=fake")
