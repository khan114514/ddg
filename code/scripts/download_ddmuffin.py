#!/usr/bin/env python
"""Download DDMuffin datasets CSVs by parsing the official datasets page."""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from urllib.parse import urljoin, urlparse, parse_qs

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm


def _infer_filename(url: str, resp: requests.Response) -> str:
    cd = resp.headers.get("content-disposition", "")
    match = re.search(r"filename=\"?([^\";]+)\"?", cd, flags=re.IGNORECASE)
    if match:
        return match.group(1)
    parsed = urlparse(url)
    if parsed.path and parsed.path != "/":
        name = Path(parsed.path).name
        if name:
            return name
    qs = parse_qs(parsed.query)
    for key in ("file", "filename", "name"):
        if key in qs:
            return qs[key][0]
    return "download.csv"


def _download(url: str, out_path: Path, force: bool = False, timeout: int = 30) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not force:
        return

    headers = {}
    mode = "wb"
    existing = out_path.stat().st_size if out_path.exists() else 0
    if existing and not force:
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"

    with requests.get(url, stream=True, headers=headers, timeout=timeout) as r:
        r.raise_for_status()
        total = r.headers.get("content-length")
        total = int(total) if total else None
        if r.status_code == 200 and mode == "ab":
            # Server did not honor Range; restart download.
            mode = "wb"
            existing = 0
        desc = f"Downloading {out_path.name}"
        with open(out_path, mode) as f, tqdm(total=total, unit="B", unit_scale=True, desc=desc) as pbar:
            if existing:
                pbar.update(existing)
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))


def fetch_links(url: str) -> list[tuple[str, str]]:
    html = requests.get(url, timeout=30).text
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        href = a.get("href")
        text = a.get_text(strip=True)
        if not href:
            continue
        if "file_download" in href or href.lower().endswith(".csv"):
            links.append((text, urljoin(url, href)))
    # Deduplicate by URL
    seen = set()
    unique = []
    for text, href in links:
        if href in seen:
            continue
        seen.add(href)
        unique.append((text, href))
    return unique


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--out_dir", default="data/raw")
    parser.add_argument("--include", default=None, help="Regex to include links by text/url")
    parser.add_argument("--exclude", default=None, help="Regex to exclude links by text/url")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args()

    links = fetch_links(args.url)
    if not links:
        raise RuntimeError(f"No CSV download links found at {args.url}")

    include_re = re.compile(args.include, flags=re.IGNORECASE) if args.include else None
    exclude_re = re.compile(args.exclude, flags=re.IGNORECASE) if args.exclude else None

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for text, href in links:
        label = f"{text} {href}"
        if include_re and not include_re.search(label):
            continue
        if exclude_re and exclude_re.search(label):
            continue
        try:
            # Preflight request to get filename
            resp = requests.get(href, stream=True, timeout=args.timeout)
            resp.raise_for_status()
            filename = _infer_filename(href, resp)
            resp.close()
            out_path = out_dir / filename
            _download(href, out_path, force=args.force, timeout=args.timeout)
            print(f"Saved: {out_path}")
        except Exception as e:
            print(f"Failed: {href} ({e})")


if __name__ == "__main__":
    main()
