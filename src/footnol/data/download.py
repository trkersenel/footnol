"""Shared, dependency-free file download with atomic writes."""

from __future__ import annotations

import logging
import shutil
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger(__name__)


class DownloadError(RuntimeError):
    """Network or HTTP failure while downloading."""


class RemoteFileNotFound(DownloadError):
    """The server answered 404: the file does not exist upstream."""


def download_file(url: str, dest: Path, timeout: float = 60.0,
                  validate: Callable[[Path], None] | None = None) -> Path:
    """Download ``url`` to ``dest`` via a ``.part`` file, then rename.

    ``validate`` may raise to reject the file (e.g. truncated JSON); the partial
    file is then removed, so a corrupt file is never left in the cache.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    logger.info("Downloading %s", url)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if validate is not None:
            validate(tmp)
    except urllib.error.HTTPError as exc:
        tmp.unlink(missing_ok=True)
        if exc.code == 404:
            raise RemoteFileNotFound(f"{url} does not exist (HTTP 404)") from exc
        raise DownloadError(f"HTTP {exc.code} while downloading {url}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        tmp.unlink(missing_ok=True)
        raise DownloadError(f"Could not download {url}: {exc}") from exc
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(dest)
    logger.info("Cached %s (%.1f KB)", dest, dest.stat().st_size / 1024)
    return dest
