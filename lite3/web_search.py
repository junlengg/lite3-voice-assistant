"""Minimal web search for the Lite3 assistant (no API key required).

Scrapes Bing (China endpoint) and falls back to Baidu. Returns short,
model-friendly snippets — never full pages, so the 4k context survives.
"""
import html
import logging
import re
import urllib.parse

import requests

logger = logging.getLogger(__name__)

UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/120.0.0.0 Safari/537.36")
TIMEOUT = 8


def _text(fragment: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", fragment)).strip()


def _bing(query: str, limit: int):
    r = requests.get(
        "https://cn.bing.com/search",
        params={"q": query, "setlang": "zh-Hans"},
        headers={"User-Agent": UA},
        timeout=TIMEOUT,
    )
    out = []
    for block in re.findall(r'<li class="b_algo".*?</li>', r.text, re.S):
        m = re.search(r'<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if not m:
            continue
        snippet = re.search(r"<p[^>]*>(.*?)</p>", block, re.S)
        out.append({
            "title": _text(m.group(2)),
            "url": m.group(1),
            "snippet": _text(snippet.group(1)) if snippet else "",
        })
        if len(out) >= limit:
            break
    return out


def _baidu(query: str, limit: int):
    r = requests.get(
        "https://www.baidu.com/s",
        params={"wd": query},
        headers={"User-Agent": UA},
        timeout=TIMEOUT,
    )
    out = []
    for block in re.findall(r'<div[^>]*class="result[^"]*".*?</div>\s*</div>', r.text, re.S):
        m = re.search(r'<h3[^>]*>.*?<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if not m:
            continue
        snippet = re.search(r'class="content-right[^"]*"[^>]*>(.*?)</div>', block, re.S)
        out.append({
            "title": _text(m.group(2)),
            "url": urllib.parse.unquote(m.group(1)),
            "snippet": _text(snippet.group(1)) if snippet else "",
        })
        if len(out) >= limit:
            break
    return out


def search(query: str, limit: int = 5):
    """Return [{title, url, snippet}] or [] on failure."""
    query = (query or "").strip()[:200]
    if not query:
        return []
    for engine, fn in (("bing", _bing), ("baidu", _baidu)):
        try:
            results = fn(query, limit)
            if results:
                logger.info(f"Web search [{engine}] '{query}' → {len(results)} results")
                return results
        except Exception as e:
            logger.warning(f"Web search via {engine} failed: {e}")
    return []


def format_for_llm(query: str, results) -> str:
    """Compact block injected back into the conversation."""
    if not results:
        return (f"[搜索结果] 没有找到关于“{query}”的可靠信息。"
                f"请诚实告诉用户你无法查证，并给出你能确定的建议。")
    lines = [f"[联网搜索结果] 查询：{query}"]
    for i, r in enumerate(results, 1):
        snippet = re.sub(r"\s+", " ", r["snippet"])[:220]
        lines.append(f"{i}. {r['title']}\n   {snippet}\n   来源: {r['url']}")
    lines.append("[请只用中文、一两句话回答用户；不要提到搜索过程，不要念网址，不要夹杂英文]")
    return "\n".join(lines)
