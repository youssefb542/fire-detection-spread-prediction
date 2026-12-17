"""HTTP helper with retries: public APIs (Open-Meteo, Overpass) rate-limit bursts."""

from __future__ import annotations

import time

import requests

HEADERS = {"User-Agent": "firewatch-student-project"}


def request(method: str, url: str, retries: int = 4, backoff_s: float = 3.0, **kw) -> requests.Response:
    kw.setdefault("timeout", 90)
    headers = {**HEADERS, **kw.pop("headers", {})}
    last = None
    for attempt in range(retries):
        try:
            r = requests.request(method, url, headers=headers, **kw)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"{r.status_code} from {url}", response=r)
            r.raise_for_status()
            return r
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
            last = exc
            time.sleep(backoff_s * (2 ** attempt))
    raise last
