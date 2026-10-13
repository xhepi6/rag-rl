"""S3 Vectors cost estimates (us-east-1 prices, checked 2026-10-13)."""

import json
from dataclasses import dataclass

PUT_PER_GB = 0.20             # USD per logical GB uploaded
STORAGE_PER_GB_MONTH = 0.06   # USD per logical GB-month stored
QUERY_PER_MILLION = 2.50      # USD per million queries (plus negligible data processed)
GB = 1024 ** 3


def vector_bytes(key: str, metadata: dict, dim: int = 1024) -> int:
    meta = json.dumps(metadata, ensure_ascii=False).encode("utf-8")
    return 4 * dim + len(key.encode("utf-8")) + len(meta)


@dataclass(frozen=True)
class Estimate:
    vectors: int
    bytes: int

    @property
    def gb(self) -> float:
        return self.bytes / GB

    @property
    def put_usd(self) -> float:
        return self.gb * PUT_PER_GB

    @property
    def storage_usd_month(self) -> float:
        return self.gb * STORAGE_PER_GB_MONTH

    def __add__(self, other: "Estimate") -> "Estimate":
        return Estimate(self.vectors + other.vectors, self.bytes + other.bytes)

    def format(self) -> str:
        return (f"{self.vectors:,} vectors, {self.gb:.2f} GB logical: "
                f"upload ≈ ${self.put_usd:.2f} once, storage ≈ ${self.storage_usd_month:.2f}/month")
