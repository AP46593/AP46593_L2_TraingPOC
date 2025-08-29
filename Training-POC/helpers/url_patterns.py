import re

YOUTUBE_URL_RE = re.compile(
    r"https?://(?:www\.)?(?:youtube\.com|youtu\.be)[^\s]+",
    flags=re.IGNORECASE,
)
