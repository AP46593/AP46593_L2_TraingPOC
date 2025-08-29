# helpers/yt_url_id.py
import re
from urllib.parse import urlparse, parse_qs

_YT_ID_RE = re.compile(r"(?:youtu\.be/|youtube\.com/(?:shorts/|embed/|v/|watch\?))([^?/&]{11})")

def extract_video_id(url: str) -> str:
    """Return 11-char YouTube video ID or raise ValueError."""
    if m := _YT_ID_RE.search(url):
        return m.group(1)

    # Fallback for watch?v= style
    parsed = urlparse(url)
    qs = parse_qs(parsed.query).get("v")
    if qs:
        return qs[0]

    raise ValueError(f"Could not parse video ID from {url!r}")
