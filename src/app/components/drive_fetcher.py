"""Automatic Google Drive index discovery and video fetching for ISLRTC dataset."""

from __future__ import annotations

import argparse
import html as html_mod
from pathlib import Path
import re
from typing import Optional
import urllib.request

from src.numbers import SIGN_CLASSES, resolve_data_root

DEFAULT_ISLRTC_ROOT_ID = "1U-Pr4r1-cupgNOOq9NH_uTsQnPSVEKco"
DEFAULT_ISLRTC_ROOT_URL = f"https://drive.google.com/drive/folders/{DEFAULT_ISLRTC_ROOT_ID}"

CANONICAL_REL_PATHS: tuple[str, ...] = (
    "Z/Zero.mp4",
    "Numbers/1_One.mp4",
    "Numbers/2_Two.mp4",
    "Numbers/3_Three.mp4",
    "Numbers/4_Four.mp4",
    "Numbers/5_Five.mp4",
    "Numbers/6_Six.mp4",
    "Numbers/7_Seven.mp4",
    "Numbers/8_Eight.mp4",
    "Numbers/9_Nine.mp4",
    "Numbers/100_Hundred.mp4",
    "Numbers/1000_Thousand.mp4",
    "Numbers/100000_One_Lakh.mp4",
    "Numbers/10000000_One_Crore.mp4",
)

# Verified file IDs resolved from the root ISLRTC Drive folder (1U-Pr4r1-cupgNOOq9NH_uTsQnPSVEKco)
KNOWN_CANONICAL_DRIVE_IDS: dict[str, str] = {
    "Z/Zero.mp4": "1ur5X53RsOtHSBXMhl3gTTQyljhzsPhdt",
    "Numbers/1_One.mp4": "1kmOwFYzh-YaUkQULBV7JojDL7uYrhRI-",
    "Numbers/2_Two.mp4": "1Rgyx9vMZ--COqPVZ_BKgOQMqvZhMZ7jE",
    "Numbers/3_Three.mp4": "1WhV2nmw59Y8RvLKuKSMcwHnNb2Zi9lFY",
    "Numbers/4_Four.mp4": "1trajBXNBlgJThs0WvKz3PkgXsC1jz8EM",
    "Numbers/5_Five.mp4": "1oJGZT0Iqf4bqDA6SyKpPmHI0_G7kxRcG",
    "Numbers/6_Six.mp4": "1nQGP9_gf_LJ22Edc4g5mjJVQC6g1DqWc",
    "Numbers/7_Seven.mp4": "1UBUtqIlE23a4Ks0Ae18QMaZ4V6HVAA6r",
    "Numbers/8_Eight.mp4": "1KkuICacF46qd9qipHNuUuFpjD2WFfCSw",
    "Numbers/9_Nine.mp4": "1puaxVfOdV5KGwVokB6M-grQMuvUlpcB0",
    "Numbers/100_Hundred.mp4": "19LZSv-7oPZj_M4JHtNmwwSTrAo7K94li",
    "Numbers/1000_Thousand.mp4": "1c-BfjKl8GL4zesCePs3tyWLst0pw9xdl",
    "Numbers/100000_One_Lakh.mp4": "1vEdb747tBN_PTS1AkB3ndF0GK4b9FZYj",
    "Numbers/10000000_One_Crore.mp4": "1pfuRyqfZV4_q24u-NStjgCor-v0AyIau",
}

_FOLDER_RE = re.compile(r"/folders/([A-Za-z0-9_-]+)")
_FILE_RE = re.compile(r"/file/d/([A-Za-z0-9_-]+)")
_QUERY_ID_RE = re.compile(r"[?&]id=([A-Za-z0-9_-]+)")
_RAW_ID_RE = re.compile(r"^[A-Za-z0-9_-]{10,}$")
_CARD_RE = re.compile(
    r'data-id="([A-Za-z0-9_-]{15,})".*?aria-label="([^"]+)"',
    re.S,
)
_LABEL_SUFFIX_RE = re.compile(r"\s+(Shared folder|Video Shared|Video)$")

_INDEX_CACHE: dict[str, dict[str, str]] = {}


def extract_drive_id(url_or_id: str) -> str:
    """Extract a Google Drive file or folder ID from a Drive URL or raw ID."""
    text = url_or_id.strip()
    if not text:
        raise ValueError("Google Drive URL or ID cannot be empty.")

    for pattern in (_FOLDER_RE, _FILE_RE, _QUERY_ID_RE):
        match = pattern.search(text)
        if match:
            return match.group(1)

    if _RAW_ID_RE.match(text):
        return text

    raise ValueError(f"Could not extract a Google Drive ID from: {url_or_id}")


def parse_drive_folder_html(raw_html: str) -> dict[str, str]:
    """Parse ``{item_name: drive_id}`` pairs from a public Google Drive folder page."""
    decoded = html_mod.unescape(raw_html)
    items: dict[str, str] = {}
    seen_ids: set[str] = set()
    for fid, label in _CARD_RE.findall(decoded):
        if fid in seen_ids or label.startswith("Modified "):
            continue
        clean = _LABEL_SUFFIX_RE.sub("", label).strip()
        if clean:
            items[clean] = fid
            seen_ids.add(fid)
    return items


def list_drive_folder(folder_id: str, timeout_s: float = 20.0) -> dict[str, str]:
    """Fetch and parse entries inside a public Google Drive folder."""
    url = f"https://drive.google.com/drive/folders/{folder_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw_html = resp.read().decode("utf-8", "ignore")
    return parse_drive_folder_html(raw_html)


def build_islrtc_drive_index(
    root_folder_url_or_id: str = DEFAULT_ISLRTC_ROOT_ID,
    use_cache: bool = True,
) -> dict[str, str]:
    """Build ``{rel_path: drive_file_id}`` for ``Numbers/`` and ``Z/`` from the root Drive link."""
    root_id = extract_drive_id(root_folder_url_or_id)
    if use_cache and root_id in _INDEX_CACHE:
        return dict(_INDEX_CACHE[root_id])

    root_entries = list_drive_folder(root_id)
    index: dict[str, str] = {}

    for folder_name in ("Numbers", "Z"):
        sub_id = root_entries.get(folder_name)
        if not sub_id:
            continue
        sub_entries = list_drive_folder(sub_id)
        for fname, file_id in sub_entries.items():
            index[f"{folder_name}/{fname}"] = file_id

    if index and use_cache:
        _INDEX_CACHE[root_id] = dict(index)
    return index


def download_drive_file(file_id: str, dest_path: Path, timeout_s: float = 45.0) -> Path:
    """Download a single public Google Drive file directly into ``dest_path``."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/html" in ctype:
            snippet = resp.read(1024).decode("utf-8", "ignore")
            if "Quota exceeded" in snippet:
                raise RuntimeError(
                    f"Google Drive anonymous download quota exceeded for file ID {file_id}."
                )
            raise RuntimeError(
                f"Google Drive returned an HTML page instead of video bytes for file ID {file_id}."
            )
        with tmp_path.open("wb") as handle:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                handle.write(chunk)

    if not tmp_path.exists() or tmp_path.stat().st_size == 0:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded empty file from Google Drive for file ID {file_id}.")

    tmp_path.replace(dest_path)
    return dest_path


def get_drive_file_id(
    rel_path: str,
    root_folder_url_or_id: str = DEFAULT_ISLRTC_ROOT_ID,
) -> Optional[str]:
    """Return Google Drive file ID for ``rel_path`` using known IDs or root folder index."""
    if rel_path in KNOWN_CANONICAL_DRIVE_IDS:
        return KNOWN_CANONICAL_DRIVE_IDS[rel_path]
    try:
        index = build_islrtc_drive_index(root_folder_url_or_id=root_folder_url_or_id)
        return index.get(rel_path)
    except Exception:
        return None


def get_drive_preview_url(file_id: str) -> str:
    """Return the embeddable Google Drive video preview URL for ``file_id``."""
    return f"https://drive.google.com/file/d/{file_id}/preview"


def ensure_drive_video(
    rel_path: str,
    data_root: Optional[Path] = None,
    root_folder_url_or_id: str = DEFAULT_ISLRTC_ROOT_ID,
) -> Optional[Path]:
    """Return local path for ``rel_path``, auto-downloading from ISLRTC Drive if missing."""
    root = data_root or resolve_data_root()
    local_path = root / rel_path
    if local_path.exists() and local_path.stat().st_size > 0:
        return local_path

    file_id = get_drive_file_id(rel_path, root_folder_url_or_id=root_folder_url_or_id)
    if not file_id:
        return None
    return download_drive_file(file_id, local_path)


def fetch_all_canonical_videos(
    data_root: Optional[Path] = None,
    root_folder_url_or_id: str = DEFAULT_ISLRTC_ROOT_ID,
) -> list[Path]:
    """Download all 14 canonical ISL Number sign clips directly from the root Drive link."""
    root = data_root or resolve_data_root()
    index = build_islrtc_drive_index(root_folder_url_or_id=root_folder_url_or_id)
    downloaded: list[Path] = []
    for rel_path in CANONICAL_REL_PATHS:
        target = root / rel_path
        if target.exists() and target.stat().st_size > 0:
            downloaded.append(target)
            continue
        fid = index.get(rel_path)
        if fid:
            downloaded.append(download_drive_file(fid, target))
    return downloaded


def fetch_numbers_folder(
    numbers_folder_url: str = DEFAULT_ISLRTC_ROOT_ID,
    data_root: Optional[Path] = None,
) -> Path:
    """Download all ``Numbers/*.mp4`` videos directly into ``<data_root>/Numbers``."""
    root = data_root or resolve_data_root()
    folder_id = extract_drive_id(numbers_folder_url)
    root_entries = list_drive_folder(folder_id)
    sub_id = root_entries.get("Numbers", folder_id)
    entries = list_drive_folder(sub_id)
    target_dir = root / "Numbers"
    target_dir.mkdir(parents=True, exist_ok=True)
    for fname, fid in entries.items():
        if fname.lower().endswith(".mp4"):
            dest = target_dir / fname
            if not dest.exists():
                download_drive_file(fid, dest)
    return target_dir


def fetch_zero_video(
    zero_file_url: str = DEFAULT_ISLRTC_ROOT_ID,
    data_root: Optional[Path] = None,
) -> Path:
    """Download ``Zero.mp4`` from Google Drive into ``<data_root>/Z/Zero.mp4``."""
    root = data_root or resolve_data_root()
    dest = root / "Z" / "Zero.mp4"
    if dest.exists():
        return dest

    fid = extract_drive_id(zero_file_url)
    if "/folders/" in zero_file_url or fid == DEFAULT_ISLRTC_ROOT_ID:
        resolved = ensure_drive_video("Z/Zero.mp4", data_root=root, root_folder_url_or_id=fid)
        if resolved is None:
            raise RuntimeError("Could not locate Z/Zero.mp4 inside the Google Drive folder.")
        return resolved
    return download_drive_file(fid, dest)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automatically fetch ISLRTC Numbers/ and Z/Zero.mp4 from the root Drive link."
    )
    parser.add_argument(
        "--root-url",
        type=str,
        default=DEFAULT_ISLRTC_ROOT_URL,
        help="Root ISLRTC Google Drive folder URL/ID",
    )
    parser.add_argument("--data-root", type=str, default=None, help="Target raw dataset root")
    parser.add_argument(
        "--all-canonical",
        action="store_true",
        help="Download all 14 canonical sign videos (0-9, Hundred, Thousand, Lakh, Crore).",
    )
    args = parser.parse_args()

    root = Path(args.data_root).expanduser().resolve() if args.data_root else resolve_data_root()
    if args.all_canonical:
        paths = fetch_all_canonical_videos(data_root=root, root_folder_url_or_id=args.root_url)
        print(f"Synced {len(paths)}/{len(SIGN_CLASSES)} canonical videos into: {root}")
    else:
        num_dir = fetch_numbers_folder(args.root_url, data_root=root)
        zero_path = ensure_drive_video("Z/Zero.mp4", data_root=root, root_folder_url_or_id=args.root_url)
        print(f"Downloaded Numbers to {num_dir} and Zero.mp4 to {zero_path}")


if __name__ == "__main__":
    main()
