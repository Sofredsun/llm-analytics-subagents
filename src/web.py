import json
import socket
from datetime import date, datetime
from email.message import Message
from http.client import HTTPException
from ipaddress import ip_address
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from bs4 import BeautifulSoup
from pydantic import ValidationError

from .config import required_env
from .schema import PageRequest, PageResult, SearchHit, SearchQuery, SearchResult

HTTP_TIMEOUT = 30
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_PAGE_CHARS = 9000
MAX_TITLE_CHARS = 500
MAX_REDIRECTS = 4
MAX_SEARCH_RESULTS = 5


class WebToolError(RuntimeError):
    def __init__(self, code: str, http_status: int | None = None):
        super().__init__(code)
        self.code = code
        self.http_status = http_status


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_open = build_opener(_NoRedirect()).open


def _download(request: Request, operation: str) -> tuple[bytes | None, Message]:
    try:
        with _open(request, timeout=HTTP_TIMEOUT) as response:
            body = response.read(MAX_RESPONSE_BYTES + 1)
            if len(body) > MAX_RESPONSE_BYTES:
                raise WebToolError(f"{operation}_response_too_large")
            return body, response.headers
    except HTTPError as error:
        with error:
            if operation == "page" and error.headers.get("Location") and error.code in {301, 302, 303, 307, 308}:
                return None, error.headers
            raise WebToolError(f"{operation}_http_error", error.code) from None
    except (OSError, HTTPException) as error:
        cause = error.reason if isinstance(error, URLError) else error
        kind = "timeout" if isinstance(cause, TimeoutError) else "network_error"
        raise WebToolError(f"{operation}_{kind}") from None


def _srezai_json(endpoint: str, data: dict, operation: str) -> dict:
    try:
        token = required_env("SREZAI_API_KEY")
    except ValueError:
        raise WebToolError(f"{operation}_missing_token") from None

    request = Request(
        f"https://srezai.ru/api/v1/{endpoint}",
        data=json.dumps(data, ensure_ascii=False).encode("utf-8"),
        headers={
            "Accept": "application/json", "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )
    body, _ = _download(request, operation)
    try:
        payload = json.loads(body)
    except (ValueError, TypeError, RecursionError):
        raise WebToolError(f"{operation}_invalid_response") from None
    if not isinstance(payload, dict):
        raise WebToolError(f"{operation}_invalid_response")
    return payload


def search(provider: str, query: str) -> SearchResult:
    if provider == "disabled":
        raise WebToolError("search_disabled")
    if provider != "srezai":
        raise ValueError("Unsupported search provider.")
    query = SearchQuery(query=query).query
    payload = _srezai_json("search", {"query": query, "num": MAX_SEARCH_RESULTS}, "search")
    entries = payload.get("results")
    if not isinstance(entries, list):
        raise WebToolError("search_invalid_response") from None

    hits = []
    for entry in entries[:MAX_SEARCH_RESULTS]:
        try:
            hit = SearchHit(title=entry["title"], url=entry["url"], snippet=entry.get("content") or "")
        except (KeyError, TypeError, ValidationError):
            continue
        hit.title = hit.title[:MAX_TITLE_CHARS]
        hit.snippet = BeautifulSoup(hit.snippet, "html.parser").get_text(" ", strip=True)[:700]
        hits.append(hit)
    if entries and not hits:
        raise WebToolError("search_invalid_response")
    return SearchResult(query=query, hits=hits)


def _public_page_url(url: str) -> str:
    try:
        target = PageRequest(url=url).url
        parts = urlsplit(str(target))
        if parts.username is not None or parts.password is not None:
            raise WebToolError("page_invalid_url")
        addresses = socket.getaddrinfo(parts.hostname, parts.port or parts.scheme, type=socket.SOCK_STREAM)
        for *_, address in addresses:
            ip = ip_address(address[0])
            if not ip.is_global or ip.is_multicast:
                raise WebToolError("page_nonpublic_address")
    except (ValidationError, ValueError):
        raise WebToolError("page_invalid_url") from None
    except OSError as error:
        code = "page_timeout" if isinstance(error, TimeoutError) else "page_network_error"
        raise WebToolError(code) from None
    return parts._replace(fragment="").geturl()


def _publication_dates(soup: BeautifulSoup):
    for tag in soup.select(
        'meta[property="article:published_time"], meta[name="datePublished"], '
        '[itemprop="datePublished"], time[pubdate]'
    ):
        yield tag.get("content") or tag.get("datetime") or tag.get_text(strip=True)

    for script in soup.select('script[type="application/ld+json"]'):
        try:
            document = json.loads(script.string or "")
        except (ValueError, RecursionError):
            continue
        entries = document if isinstance(document, list) else [document]
        for item in entries:
            graph = item.get("@graph") if isinstance(item, dict) else None
            for entity in graph if isinstance(graph, list) else [item]:
                if not isinstance(entity, dict):
                    continue
                kinds = entity.get("@type")
                kinds = kinds if isinstance(kinds, list) else [kinds]
                if any(kind in ("Article", "NewsArticle", "BlogPosting", "Report", "WebPage") for kind in kinds):
                    yield entity.get("datePublished")


def _published_on(soup: BeautifulSoup) -> date | None:
    for value in _publication_dates(soup):
        if not isinstance(value, str):
            continue
        value = value.strip()
        try:
            return date.fromisoformat(value)
        except ValueError:
            try:
                return datetime.fromisoformat(value).date()
            except ValueError:
                continue
    return None


def read_page(request: PageRequest, *, provider: str = "disabled") -> PageResult:
    try:
        return _read_page_direct(request)
    except WebToolError as error:
        if provider != "srezai" or error.code not in {
            "page_network_error", "page_timeout", "page_response_too_large",
        }:
            raise
    return _read_page_via_srezai(request)


def _read_page_via_srezai(request: PageRequest) -> PageResult:
    url = urlsplit(str(request.url))._replace(fragment="").geturl()
    # Провайдер выполняет проверку DNS и перенаправление на своей стороне, даже если локальный DNS недоступен
    payload = _srezai_json("read", {"url": url, "maxChars": MAX_PAGE_CHARS, "engine": "fast"}, "page_service")
    meta = payload.get("meta") or {}
    if not isinstance(meta, dict):
        raise WebToolError("page_service_invalid_response")
    if (
        meta.get("blocked") or meta.get("stub") or meta.get("contentQuality") == "thin"
        or meta.get("outcome") in ("blocked", "thin")
    ):
        raise WebToolError("page_service_unreadable")
    text = payload.get("markdown")
    title = payload.get("title") or url
    if not isinstance(text, str) or not text.strip() or not isinstance(title, str):
        raise WebToolError("page_service_invalid_response")
    try:
        return PageResult(
            url=payload.get("url", url), title=title[:MAX_TITLE_CHARS], text=text[:MAX_PAGE_CHARS],
            truncated=payload.get("truncated") is True or len(text) > MAX_PAGE_CHARS, retrieved_via="srezai",
        )
    except ValidationError:
        raise WebToolError("page_service_invalid_response") from None


def _read_page_direct(request: PageRequest) -> PageResult:
    url = str(request.url)
    for _ in range(MAX_REDIRECTS + 1):
        url = _public_page_url(url)
        body, headers = _download(Request(url, headers={
            "Accept": "text/html, application/xhtml+xml, text/plain",
            "User-Agent": "llm-analytics-subagents/1.0",
        }), "page")
        if body is not None:
            break
        try:
            url = urljoin(url, headers["Location"])
        except ValueError:
            raise WebToolError("page_invalid_url") from None
    else:
        raise WebToolError("page_redirect_limit")

    content_type, encoding = headers.get_content_type(), headers.get_content_charset()
    published_on = None
    title = url
    if content_type in {"text/html", "application/xhtml+xml"}:
        soup = BeautifulSoup(body, "html.parser", from_encoding=encoding)
        published_on = _published_on(soup)
        for tag in soup.select("script, style, noscript, template, nav, footer, [hidden]"):
            tag.decompose()
        heading = soup.title or soup.find("h1")
        if heading:
            title = heading.get_text(" ", strip=True)[:MAX_TITLE_CHARS] or title
        if soup.head:
            soup.head.decompose()
        content = soup.find(["main", "article"]) or soup.find(attrs={"role": "main"}) or soup.body or soup
        text = content.get_text(" ", strip=True)
    elif content_type == "text/plain":
        try:
            text = body.decode(encoding or "utf-8-sig", errors="replace")
        except LookupError:
            raise WebToolError("page_unknown_encoding") from None
    else:
        raise WebToolError("page_unsupported_type")

    text = " ".join(text.split())
    if not text:
        raise WebToolError("page_empty_text")
    return PageResult(
        url=url, title=title, text=text[:MAX_PAGE_CHARS],
        published_on=published_on, truncated=len(text) > MAX_PAGE_CHARS,
    )
