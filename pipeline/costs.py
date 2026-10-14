"""S3 Vectors cost estimates (us-east-1 prices, checked 2026-10-13)."""

import json
from dataclasses import dataclass

PUT_PER_GB = 0.20             # USD per logical GB uploaded
STORAGE_PER_GB_MONTH = 0.06   # USD per logical GB-month stored
QUERY_PER_MILLION = 2.50      # USD per million queries (plus negligible data processed)
GB = 1024 ** 3
JSON_FLOAT_BYTES = 9          # "-0.01234," with values rounded to 5 decimals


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

    @property
    def wire_bytes(self) -> int:
        """Approximate request bytes: vectors travel as JSON text, not 4-byte floats."""
        return self.bytes + self.vectors * 1024 * (JSON_FLOAT_BYTES - 4)

    def hours_at(self, mbit_per_s: float) -> float:
        return self.wire_bytes * 8 / (mbit_per_s * 1e6) / 3600

    def __add__(self, other: "Estimate") -> "Estimate":
        return Estimate(self.vectors + other.vectors, self.bytes + other.bytes)

    def format(self) -> str:
        return (f"{self.vectors:,} vectors, {self.gb:.2f} GB logical: "
                f"upload ~ ${self.put_usd:.2f} once, storage ~ ${self.storage_usd_month:.2f}/month; "
                f"~{self.wire_bytes / GB:.1f} GB sent (~{self.hours_at(5):.1f} h at 5 Mbit/s)")


S3_PUT_PER_1000 = 0.005      # S3 Standard PUT, us-east-1
S3_STANDARD_GB_MONTH = 0.023


@dataclass
class PageEstimate:
    pages: int
    bytes: int

    @property
    def upload_usd(self) -> float:
        return self.pages / 1000 * S3_PUT_PER_1000

    @property
    def storage_usd_month(self) -> float:
        return self.bytes / 1e9 * S3_STANDARD_GB_MONTH

    def format(self) -> str:
        return (f"{self.pages:,} pages, {self.bytes / 1e9:.1f} GB: upload ~ ${self.upload_usd:.2f} once, "
                f"storage ~ ${self.storage_usd_month:.2f}/month")
