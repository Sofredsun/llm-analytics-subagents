import json
import socket
from email.message import Message
from io import BytesIO
from urllib.error import HTTPError, URLError

import pytest

from src import config, web
from src.schema import PageRequest


class Response(BytesIO):
    def __init__(self, body, content_type="application/json"):
        super().__init__(body)
        self.headers = Message()
        self.headers["Content-Type"] = content_type


@pytest.fixture(autouse=True)
def mocked_environment(monkeypatch):
    monkeypatch.setenv("SREZAI_API_KEY", "controlled-key")
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
    ])


def test_search_parses_hits_and_sends_token_in_header(monkeypatch):
    query = "Германия ВИЭ 2020"
    url = "https://example.org/energy?country=DEU&year=2020"

    def respond(request, *, timeout):
        assert request.full_url == "https://srezai.ru/api/v1/search"
        assert request.get_method() == "POST"
        assert request.get_header("Authorization") == "Bearer controlled-key"
        assert request.get_header("Content-type") == "application/json"
        assert json.loads(request.data) == {"query": query, "num": 5}
        assert timeout == web.HTTP_TIMEOUT
        return Response(json.dumps({"results": [
            {"title": "Energy", "url": url, "content": "Published <b>figures</b>", "engine": "test-engine"},
            {"title": "Invalid URL", "url": "/local"},
        ]}).encode())

    monkeypatch.setattr(web, "_open", respond)
    result = web.search("srezai", query)
    assert result.query == query
    assert [hit.model_dump(mode="json") for hit in result.hits] == [
        {"title": "Energy", "url": url, "snippet": "Published figures"},
    ]


def test_empty_search_is_a_successful_observation(monkeypatch):
    monkeypatch.setattr(web, "_open", lambda *args, **kwargs: Response(b'{"results":[]}'))
    assert web.search("srezai", "no results").hits == []


@pytest.mark.parametrize("body", [b"<html>Service error</html>", b'{"detail":"missing results"}'])
def test_search_rejects_malformed_response(monkeypatch, body):
    monkeypatch.setattr(web, "_open", lambda *args, **kwargs: Response(body))
    with pytest.raises(web.WebToolError, match="^search_invalid_response$"):
        web.search("srezai", "DEU")


def test_missing_token_and_disabled_search_skip_transport(monkeypatch):
    monkeypatch.delenv("SREZAI_API_KEY")
    monkeypatch.setattr(web, "_open", lambda *args, **kwargs: pytest.fail("Unexpected network request"))
    with pytest.raises(web.WebToolError, match="^search_missing_token$"):
        web.search("srezai", "DEU")
    with pytest.raises(web.WebToolError, match="^search_disabled$"):
        web.search("disabled", "DEU")


def test_read_page_extracts_text_metadata_and_final_url(monkeypatch):
    html = """<html><head><title>Энергетический обзор</title>
    <meta property="article:published_time" content="2020-03-02T12:00:00+01:00"></head>
    <body><nav>Меню</nav><main><h1>Германия</h1><p>Показатели за 2020 год.</p>
    <script>internalAction()</script><footer>Подвал</footer></main></body></html>"""

    def respond(request, *, timeout):
        assert request.get_header("Authorization") is None
        assert timeout == web.HTTP_TIMEOUT
        if request.full_url.endswith("/old"):
            headers = Message()
            headers["Location"] = "/report?year=2020"
            raise HTTPError(request.full_url, 308, "Redirect", headers, BytesIO())
        assert request.full_url == "https://example.org/report?year=2020"
        return Response(html.encode(), "text/html; charset=utf-8")

    monkeypatch.setattr(web, "_open", respond)
    result = web.read_page(PageRequest(url="https://example.org/old#section"))
    assert result.model_dump(mode="json") == {
        "url": "https://example.org/report?year=2020", "title": "Энергетический обзор",
        "text": "Германия Показатели за 2020 год.", "published_on": "2020-03-02", "truncated": False,
        "retrieved_via": "direct",
    }


@pytest.mark.parametrize(("direct_failure", "blocked"), [
    ("timeout", False), ("dns", False), ("large", False), ("timeout", True),
])
def test_read_page_uses_srezai_after_direct_failure(monkeypatch, direct_failure, blocked):
    source = "https://example.org/report"
    if direct_failure == "dns":
        def unavailable_dns(host, *args, **kwargs):
            assert host == "example.org"
            raise socket.gaierror("DNS unavailable")

        monkeypatch.setattr(socket, "getaddrinfo", unavailable_dns)
    monkeypatch.setattr(web, "MAX_RESPONSE_BYTES", 512)

    def respond(request, *, timeout):
        if request.full_url == source:
            assert request.get_header("Authorization") is None
            if direct_failure == "large":
                return Response(b"x" * 513, "text/html")
            raise TimeoutError
        assert request.full_url == "https://srezai.ru/api/v1/read"
        assert request.get_header("Authorization") == "Bearer controlled-key"
        assert json.loads(request.data) == {"url": source, "maxChars": web.MAX_PAGE_CHARS, "engine": "fast"}
        return Response(json.dumps({
            "url": "https://example.org/published",
            "title": "Energy report",
            "markdown": "# Energy report\nYearly generation figures.",
            "truncated": True,
            "meta": {"outcome": "blocked" if blocked else "ok"},
        }).encode())

    monkeypatch.setattr(web, "_open", respond)
    request = PageRequest(url=source + "#figures")
    if blocked:
        with pytest.raises(web.WebToolError, match="^page_service_unreadable$"):
            web.read_page(request, provider="srezai")
    else:
        page = web.read_page(request, provider="srezai")
        assert str(page.url) == "https://example.org/published"
        assert page.retrieved_via == "srezai"
        assert page.truncated and "Yearly generation figures." in page.text


def test_read_page_does_not_fall_back_after_access_refused(monkeypatch):
    source = "https://example.org/report"

    def respond(request, **kwargs):
        assert request.full_url == source
        raise HTTPError(source, 403, "Forbidden", Message(), BytesIO())

    monkeypatch.setattr(web, "_open", respond)
    with pytest.raises(web.WebToolError, match="^page_http_error$") as error:
        web.read_page(PageRequest(url=source), provider="srezai")
    assert error.value.http_status == 403


def test_read_plain_text_marks_truncation_and_has_no_publication_date(monkeypatch):
    monkeypatch.setattr(web, "MAX_PAGE_CHARS", 8)
    monkeypatch.setattr(web, "_open", lambda *args, **kwargs: Response(b"Energy\nreport", "text/plain"))
    page = web.read_page(PageRequest(url="https://example.org/report.txt"))
    assert page.text == "Energy r"
    assert page.truncated and page.published_on is None


def test_read_page_finds_publication_date_in_json_ld(monkeypatch):
    html = b'''<script type="application/ld+json">{"@graph": [
        {"@type": "WebSite", "datePublished": "2000-01-01"},
        {"@type": ["Article", "Report"], "datePublished": "2023-05-06", "dateModified": "2024-01-01"}
    ]}</script><article>Energy report</article>'''
    monkeypatch.setattr(web, "_open", lambda *args, **kwargs: Response(html, "text/html"))
    page = web.read_page(PageRequest(url="https://example.org/report"))
    assert page.published_on.isoformat() == "2023-05-06"
    assert page.text == "Energy report"


@pytest.mark.parametrize(("operation", "status"), [
    ("search", 401), ("search", 402), ("search", 403), ("search", 429), ("search", 503), ("page", 404),
])
def test_http_errors_are_reported_without_response_body(monkeypatch, operation, status):
    def respond(request, **kwargs):
        raise HTTPError(request.full_url, status, "Service response", Message(), BytesIO(b"response body"))

    monkeypatch.setattr(web, "_open", respond)
    with pytest.raises(web.WebToolError, match=f"^{operation}_http_error$") as error:
        invoke(operation)
    assert error.value.http_status == status


@pytest.mark.parametrize("operation", ["search", "page"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_timeout_is_reported_for_request_or_wrapped_network_error(monkeypatch, operation, wrapped):
    def timed_out(request, **kwargs):
        error = TimeoutError()
        raise URLError(error) if wrapped else error

    monkeypatch.setattr(web, "_open", timed_out)
    with pytest.raises(web.WebToolError, match=f"^{operation}_timeout$"):
        invoke(operation)


def invoke(operation):
    if operation == "search":
        return web.search("srezai", "DEU")
    return web.read_page(PageRequest(url="https://example.org/report"))


@pytest.mark.parametrize(("body", "content_type", "code"), [
    (b"%PDF", "application/pdf", "page_unsupported_type"),
    (b"<body><script>hidden()</script></body>", "text/html", "page_empty_text"),
])
def test_read_page_rejects_unreadable_content(monkeypatch, body, content_type, code):
    monkeypatch.setattr(web, "_open", lambda *args, **kwargs: Response(body, content_type))
    with pytest.raises(web.WebToolError, match=f"^{code}$"):
        invoke("page")


@pytest.mark.parametrize(("configured", "expected"), [(None, "srezai"), ("srezai", "srezai"), ("disabled", "disabled")])
def test_settings_select_search_provider(monkeypatch, configured, expected):
    monkeypatch.setattr(config, "load_dotenv", lambda _path: None)
    monkeypatch.setenv("LITELLM_BASE_URL", "https://example.org")
    monkeypatch.setenv("LITELLM_API_KEY", "test-model-key")
    monkeypatch.setenv("MODEL_NAME", "test-model")
    if configured is None:
        monkeypatch.delenv("WEB_SEARCH_PROVIDER", raising=False)
    else:
        monkeypatch.setenv("WEB_SEARCH_PROVIDER", configured)
    assert config.Settings.from_env().search_provider == expected
