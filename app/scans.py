"""Page scans in S3: presigned URLs for the UI, article crops for the LLM."""

import asyncio
import logging

from botocore.exceptions import BotoCoreError, ClientError

from app.context import SourceImage
from app.retrieval import Hit
from pipeline.pages import crop, page_key

log = logging.getLogger(__name__)

# Short: a signed URL can be fetched any number of times until it expires (S3 egress).
URL_EXPIRES = 600


def page_url(client, bucket: str, issue_date: str, page: int) -> str:
    # Signed locally: no AWS call and no cost. The bucket itself stays private.
    return client.generate_presigned_url(
        "get_object", Params={"Bucket": bucket, "Key": page_key(issue_date, page)},
        ExpiresIn=URL_EXPIRES)


def _signed_if_exists(client, bucket: str, issue_date: str, page: int) -> str | None:
    try:
        # Without ListBucket a missing key is 403. Not uploaded yet: no broken image in the UI.
        client.head_object(Bucket=bucket, Key=page_key(issue_date, page))
        return page_url(client, bucket, issue_date, page)
    except (ClientError, BotoCoreError) as e:
        log.info("no scan for %s p%s: %s", issue_date, page, e)
        return None


async def page_urls(client, bucket: str, pages: list[tuple[str, int]]) -> dict[tuple[str, int], str]:
    """Signed URLs for the pages whose scan is in the bucket, checked in parallel."""
    unique = list(dict.fromkeys(pages))
    urls = await asyncio.gather(*(asyncio.to_thread(_signed_if_exists, client, bucket, d, p)
                                  for d, p in unique))
    return {key: url for key, url in zip(unique, urls) if url}


def _fetch_crop(client, bucket: str, rank: int, hit: Hit) -> SourceImage | None:
    try:
        obj = client.get_object(Bucket=bucket, Key=page_key(hit.issue_date, hit.page))
        rotation = int(obj.get("Metadata", {}).get("rotation", 0))
        return SourceImage(rank, hit.issue_date, hit.page, crop(obj["Body"].read(), hit.bbox, rotation=rotation))
    except (ClientError, BotoCoreError, OSError, ValueError) as e:
        log.warning("no scan crop for %s p%s: %s", hit.issue_date, hit.page, e)
        return None


async def source_images(client, bucket: str, hits: list[Hit], max_crops: int) -> list[SourceImage]:
    """Crops of the best hits that have a bbox, fetched in parallel. Missing scans are skipped."""
    picked = [(rank, h) for rank, h in enumerate(hits, 1) if h.bbox][:max_crops]
    found = await asyncio.gather(*(asyncio.to_thread(_fetch_crop, client, bucket, r, h)
                                   for r, h in picked))
    return [im for im in found if im is not None]
