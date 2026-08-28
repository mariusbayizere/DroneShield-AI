"""Read selected parquet row groups over HTTP Range requests.

The DADS release ships as 39 parquet shards of ~1.3 GB each (~50 GB total,
not the 6.8 GB the Hugging Face size endpoint reports). On a ~300 KB/s link
that is over a day of downloading, and the whole corpus is not needed to
train a small CPU model.

Parquet stores its footer at the end of the file, so a reader that can seek
can fetch the metadata (tens of KB) and then only the byte ranges holding the
row groups it wants. `HttpRangeFile` is the minimum seekable file object that
makes `pyarrow.parquet` do exactly that -- no new dependencies, just urllib.
"""

from __future__ import annotations

import http.client
import io
import time
import urllib.error
import urllib.request

RETRIES = 5
BACKOFF = 3.0


# IncompleteRead is an HTTPException, NOT an OSError, and it surfaces during
# read() rather than urlopen() -- so retrying only the connection misses it.
TRANSIENT = (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError)


def _request_with_retry(request, timeout: int, expected: int | None = None) -> bytes:
    """Open *and fully read* a request, with backoff on transient failures.

    Both halves must sit inside the retry: this link fails as often mid-body
    (IncompleteRead, connection reset) as at connect time, and a partial body
    is a corrupt read, not a short one. Verifying the length here means a
    truncated response is retried rather than silently handed to the parquet
    reader as valid bytes.
    """
    last = None
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = response.read()
            if expected is not None and len(data) != expected:
                raise http.client.IncompleteRead(data, expected - len(data))
            return data
        except TRANSIENT as exc:
            last = exc
            if attempt < RETRIES - 1:
                time.sleep(BACKOFF * (attempt + 1))
    raise last


def _urlopen_retry(request, timeout: int):
    """Open a request with backoff (headers only; see _request_with_retry)."""
    last = None
    for attempt in range(RETRIES):
        try:
            return urllib.request.urlopen(request, timeout=timeout)
        except TRANSIENT as exc:
            last = exc
            if attempt < RETRIES - 1:
                time.sleep(BACKOFF * (attempt + 1))
    raise last


class HttpRangeFile(io.RawIOBase):
    """Seekable, read-only file over a URL that honours HTTP Range.

    Counts requests and bytes so callers can report what a fetch actually
    cost rather than guessing.
    """

    def __init__(self, url: str, timeout: int = 180):
        self.url = url
        self.timeout = timeout
        self._pos = 0
        self.n_requests = 0
        self.n_bytes = 0
        request = urllib.request.Request(url, method="HEAD")
        with _urlopen_retry(request, timeout) as response:
            # HF serves LFS objects via redirect; x-linked-size is the real
            # object size, content-length would be the redirect body.
            size = response.headers.get("x-linked-size") or response.headers["content-length"]
        self.size = int(size)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self.size + offset
        else:
            raise ValueError(f"invalid whence {whence}")
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.size - self._pos
        if size == 0 or self._pos >= self.size:
            return b""
        end = min(self._pos + size, self.size) - 1
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self._pos}-{end}"}
        )
        data = _request_with_retry(request, self.timeout, expected=end - self._pos + 1)
        self.n_requests += 1
        self.n_bytes += len(data)
        self._pos += len(data)
        return data

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)
