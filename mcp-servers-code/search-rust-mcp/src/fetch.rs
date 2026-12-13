use std::{
    net::{IpAddr, SocketAddr},
    time::Duration,
};

use encoding_rs::{Encoding, UTF_8};
use reqwest::{
    Client, Response, StatusCode,
    header::{CONTENT_TYPE, HeaderMap, LOCATION, RETRY_AFTER, USER_AGENT},
    redirect::Policy,
};
use url::Url;

use crate::{
    cache::TtlCache,
    extract::{self, SUPPORTED_MODES},
    http::{BodyError, read_body_limited},
    limiter::RateLimiter,
    safety::{normalized_host, validate_and_resolve},
};

pub const MAX_REDIRECTS: usize = 5;
pub const MAX_BODY_BYTES: usize = 5 * 1024 * 1024;
const DEFAULT_BACKEND: &str = "httpx";
const USER_AGENT_VALUE: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_RETRY_AFTER: Duration = Duration::from_secs(30);
const DEFAULT_RETRY_AFTER: Duration = Duration::from_secs(2);
const REDIRECT_STATUSES: [u16; 5] = [301, 302, 303, 307, 308];

#[derive(Debug)]
pub enum FetchError {
    /// The guard rejected this exact URL (the hop that failed, not the origin).
    Blocked {
        url: String,
        reason: String,
    },
    InvalidUrl {
        url: String,
        reason: String,
    },
    Timeout,
    TooLarge,
    TooManyRedirects,
    Http(String),
    Processing(String),
}

impl std::fmt::Display for FetchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&error_text(self))
    }
}

impl std::error::Error for FetchError {}

pub struct Fetcher {
    default_mode: String,
    allow_private: bool,
    limiter: RateLimiter,
    cache: TtlCache,
    base_client: Client,
    call_timeout: Duration,
}

impl Fetcher {
    pub fn new(
        default_mode: &str,
        allow_private: bool,
        requests_per_minute: u32,
        cache_ttl: u64,
        cache_max_entries: usize,
    ) -> Result<Self, String> {
        let base_client = Self::build_client(None)
            .map_err(|error| format!("Could not create the fetch HTTP client: {error}"))?;
        Ok(Self {
            default_mode: default_mode.to_ascii_lowercase(),
            allow_private,
            limiter: RateLimiter::per_minute(requests_per_minute),
            cache: TtlCache::new(cache_ttl, cache_max_entries),
            base_client,
            call_timeout: REQUEST_TIMEOUT,
        })
    }

    /// Fetch a page within one deadline, including queueing and processing.
    pub async fn fetch_and_parse(
        &self,
        url: &str,
        start_index: i64,
        max_length: i64,
        backend: Option<&str>,
        parse_mode: Option<&str>,
    ) -> Result<String, FetchError> {
        let deadline = tokio::time::Instant::now() + self.call_timeout;
        let result = tokio::time::timeout_at(
            deadline,
            self.fetch_and_parse_inner(
                url,
                (start_index, max_length),
                backend,
                parse_mode,
                deadline,
            ),
        )
        .await
        .map_err(|_| FetchError::Timeout)?;
        if tokio::time::Instant::now() >= deadline {
            return Err(FetchError::Timeout);
        }
        result
    }

    async fn fetch_and_parse_inner(
        &self,
        url: &str,
        pagination: (i64, i64),
        backend: Option<&str>,
        parse_mode: Option<&str>,
        deadline: tokio::time::Instant,
    ) -> Result<String, FetchError> {
        let (start_index, max_length) = pagination;
        let effective_backend = backend.unwrap_or(DEFAULT_BACKEND);
        if effective_backend != DEFAULT_BACKEND {
            return Err(FetchError::Processing(format!(
                "Unknown fetch backend '{effective_backend}'. Supported: [\"{DEFAULT_BACKEND}\"]"
            )));
        }
        let effective_mode = parse_mode
            .unwrap_or(&self.default_mode)
            .to_ascii_lowercase();
        if !SUPPORTED_MODES.contains(&effective_mode.as_str()) {
            return Err(FetchError::Processing(format!(
                "Unknown parse_mode '{effective_mode}'. Supported: {SUPPORTED_MODES:?}"
            )));
        }
        let parsed = match Url::parse(url) {
            Ok(parsed) => parsed,
            Err(error) => {
                return Err(FetchError::InvalidUrl {
                    url: url.to_owned(),
                    reason: error.to_string(),
                });
            }
        };
        let cache_key = self
            .cache
            .enabled()
            .then(|| content_cache_key(&parsed, &effective_mode));
        let cached = cache_key.as_ref().and_then(|key| self.cache.get(key));
        let (text, cache_note) = match cached {
            Some(text) => {
                tracing::info!(
                    "Cache hit for {url} (backend={DEFAULT_BACKEND}, parse_mode={effective_mode}); skipping download"
                );
                (text, "hit")
            }
            None => {
                self.limiter.acquire().await;
                tracing::info!(
                    "Fetching content from: {url} (backend={DEFAULT_BACKEND}, parse_mode={effective_mode})"
                );
                let (body, content_type, final_url) = self.fetch_html(&parsed).await?;
                let mode = effective_mode.clone();
                let text = tokio::task::spawn_blocking(move || {
                    let html = decode_html(&body, content_type.as_deref());
                    extract::html_to_text(&html, &mode, Some(&final_url))
                })
                .await
                .map_err(|_| FetchError::Processing("Page processing failed.".to_owned()))?
                .map_err(FetchError::Processing)?;
                (text, "miss")
            }
        };
        let cache_note = self.cache.enabled().then_some(cache_note);
        let (page, text) = tokio::task::spawn_blocking(move || {
            let page = paginate(&text, start_index, max_length, cache_note, &effective_mode);
            (page, text)
        })
        .await
        .map_err(|_| FetchError::Processing("Page pagination failed.".to_owned()))?;
        if tokio::time::Instant::now() >= deadline {
            return Err(FetchError::Timeout);
        }
        if cache_note == Some("miss")
            && let Some(key) = cache_key
        {
            self.cache.insert(key, text);
        }
        Ok(page)
    }

    /// Download a page, following redirects manually so every hop is
    /// re-validated and pinned to the addresses that were just checked.
    async fn fetch_html(&self, start: &Url) -> Result<(Vec<u8>, Option<String>, Url), FetchError> {
        let mut current = start.clone();
        for _ in 0..=MAX_REDIRECTS {
            let addresses = validate_and_resolve(&current, self.allow_private)
                .await
                .map_err(|reason| FetchError::Blocked {
                    url: current.to_string(),
                    reason,
                })?;
            let client = self.client_for(&current, &addresses)?;
            let mut response = send(&client, &current).await?;
            if response.status() == StatusCode::TOO_MANY_REQUESTS {
                let wait = retry_after(response.headers());
                tracing::warn!("Rate limited (HTTP 429) by {current}; retrying once in {wait:?}");
                drop(response);
                tokio::time::sleep(wait).await;
                response = send(&client, &current).await?;
            }
            let status = response.status();
            if REDIRECT_STATUSES.contains(&status.as_u16()) {
                let location = response
                    .headers()
                    .get(LOCATION)
                    .map(|value| String::from_utf8_lossy(value.as_bytes()).into_owned());
                if let Some(location) = location {
                    let next = current
                        .join(&location)
                        .map_err(|error| FetchError::InvalidUrl {
                            url: current.to_string(),
                            reason: error.to_string(),
                        })?;
                    current = next;
                    continue;
                }
            }
            if !status.is_success() {
                return Err(FetchError::Http(format!(
                    "HTTP {status} for url '{current}'"
                )));
            }
            let content_type = response
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned);
            let body = read_body_limited(response, MAX_BODY_BYTES)
                .await
                .map_err(|error| match error {
                    BodyError::TooLarge => FetchError::TooLarge,
                    BodyError::Transport(error) => transport_error(error),
                })?;
            return Ok((body, content_type, current));
        }
        Err(FetchError::TooManyRedirects)
    }

    fn build_client(pinned: Option<(&str, &[SocketAddr])>) -> Result<Client, reqwest::Error> {
        let mut builder = Client::builder()
            // Redirects are followed by hand so each hop goes through the guard.
            .redirect(Policy::none())
            // Environment proxies would let the real destination differ from the
            // address we validated.
            .no_proxy()
            .timeout(REQUEST_TIMEOUT);
        if let Some((host, addresses)) = pinned {
            builder = builder.resolve_to_addrs(host, addresses);
        }
        builder.build()
    }

    /// A client that can only reach the validated addresses of this host, while
    /// still using the original hostname for SNI and the Host header.
    fn client_for(&self, url: &Url, addresses: &[SocketAddr]) -> Result<Client, FetchError> {
        let host = normalized_host(url).map_err(|reason| FetchError::Blocked {
            url: url.to_string(),
            reason,
        })?;
        if host.parse::<IpAddr>().is_ok() {
            return Ok(self.base_client.clone());
        }
        Self::build_client(Some((&host, addresses)))
            .map_err(|error| FetchError::Http(describe(&error)))
    }
}

async fn send(client: &Client, url: &Url) -> Result<Response, FetchError> {
    client
        .get(url.clone())
        .header(USER_AGENT, USER_AGENT_VALUE)
        .send()
        .await
        .map_err(transport_error)
}

fn transport_error(error: reqwest::Error) -> FetchError {
    if error.is_timeout() {
        FetchError::Timeout
    } else {
        FetchError::Http(describe(&error))
    }
}

/// Join an error with its source chain, which is where reqwest keeps the cause.
fn describe(error: &dyn std::error::Error) -> String {
    let mut message = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        let text = cause.to_string();
        if !message.contains(&text) {
            message.push_str(": ");
            message.push_str(&text);
        }
        source = cause.source();
    }
    message
}

fn retry_after(headers: &HeaderMap) -> Duration {
    let seconds = headers
        .get(RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<f64>().ok())
        .filter(|seconds| seconds.is_finite())
        .unwrap_or(DEFAULT_RETRY_AFTER.as_secs_f64());
    Duration::from_secs_f64(seconds.clamp(0.0, MAX_RETRY_AFTER.as_secs_f64()))
}

fn charset_from_content_type(content_type: &str) -> Option<String> {
    content_type.split(';').skip(1).find_map(|parameter| {
        let (name, value) = parameter.split_once('=')?;
        name.trim()
            .eq_ignore_ascii_case("charset")
            .then(|| value.trim().trim_matches('"').to_owned())
    })
}

fn decode_html(bytes: &[u8], content_type: Option<&str>) -> String {
    let encoding = content_type
        .and_then(charset_from_content_type)
        .and_then(|label| Encoding::for_label(label.as_bytes()))
        .unwrap_or(UTF_8);
    let (text, _, _) = encoding.decode(bytes);
    text.into_owned()
}

fn content_cache_key(url: &Url, mode: &str) -> String {
    let mut normalized = url.clone();
    normalized.set_fragment(None);
    format!("{normalized}|{mode}")
}

/// Slice by Unicode scalar values (not bytes) and append the pagination note.
fn paginate(
    text: &str,
    start_index: i64,
    max_length: i64,
    cache_note: Option<&str>,
    mode: &str,
) -> String {
    let total = text.chars().count();
    let start = (start_index.max(0) as usize).min(total);
    let end = start.saturating_add(max_length.max(0) as usize).min(total);
    let chunk: String = text.chars().skip(start).take(end - start).collect();
    let info = match cache_note {
        Some(cache_note) => {
            let mut info =
                format!("[Content info: Showing characters {start}-{end} of {total} total");
            if end < total {
                info.push_str(&format!(". Use start_index={end} to see more"));
            }
            info.push_str(&format!(" | cache={cache_note} | parse_mode={mode}]"));
            info
        }
        None => format!(
            "[Content truncated. Showing characters {start}-{end} of {total} total. Use start_index={end} to continue reading.]"
        ),
    };
    format!("{chunk}\n\n{info}")
}

fn error_text(error: &FetchError) -> String {
    match error {
        FetchError::Blocked { url, reason } if reason.starts_with("unsupported URL scheme") => {
            format!("Error: Refusing to fetch {url} ({reason}).")
        }
        FetchError::Blocked { url, reason } => format!(
            "Error: Refusing to fetch {url} ({reason}). This server blocks requests to private/internal addresses to prevent SSRF. For local testing, restart with DDG_ALLOW_PRIVATE_URLS=1."
        ),
        FetchError::InvalidUrl { url, reason } => {
            format!(
                "Error: Invalid URL '{url}' ({reason}). The URL must start with http:// or https://."
            )
        }
        FetchError::Timeout => "Error: The request timed out.".to_owned(),
        FetchError::TooLarge => format!(
            "Error: The response is larger than the {MAX_BODY_BYTES} byte limit. Try a different URL."
        ),
        FetchError::TooManyRedirects => format!("Error: Too many redirects (>{MAX_REDIRECTS})."),
        FetchError::Processing(reason) => format!("Error: {reason}"),
        FetchError::Http(reason) => format!("Error: Could not access the webpage ({reason})."),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::testutil::{self, response};

    const PAGE: &str = "<html>\n<head><title>Example</title></head>\n<body>\n<nav>Menu</nav>\n<main><p>Hello 🦀 world</p></main>\n</body>\n</html>";

    fn fetcher(allow_private: bool) -> Fetcher {
        Fetcher::new("text", allow_private, 1000, 300, 64).expect("client")
    }

    async fn serve_page(body: &'static str) -> SocketAddr {
        testutil::spawn(move |_| {
            response(
                "200 OK",
                &[("Content-Type", "text/html; charset=utf-8")],
                body.as_bytes(),
            )
        })
        .await
    }

    #[tokio::test]
    async fn extracts_clean_text_from_a_local_page() {
        let address = serve_page(PAGE).await;
        let text = fetcher(true)
            .fetch_and_parse(&format!("http://{address}/page"), 0, 8000, None, None)
            .await
            .expect("fetch");
        assert!(text.starts_with("Example Hello 🦀 world"), "{text}");
        assert!(!text.contains("Menu"));
        assert!(
            text.contains(
                "[Content info: Showing characters 0-21 of 21 total | cache=miss | parse_mode=text]"
            ),
            "{text}"
        );
    }

    #[tokio::test]
    async fn paginates_by_unicode_characters_and_reuses_the_cache() {
        let requests = Arc::new(Mutex::new(0usize));
        let counter = Arc::clone(&requests);
        let address = testutil::spawn(move |_| {
            *counter.lock().expect("lock") += 1;
            response("200 OK", &[("Content-Type", "text/html")], PAGE.as_bytes())
        })
        .await;
        let fetcher = fetcher(true);
        let url = format!("http://{address}/page#section");
        let first = fetcher
            .fetch_and_parse(&url, 0, 8, None, None)
            .await
            .expect("fetch");
        assert!(first.starts_with("Example "), "{first}");
        assert!(
            first.contains("[Content info: Showing characters 0-8 of 21 total. Use start_index=8 to see more | cache=miss | parse_mode=text]"),
            "{first}"
        );
        let second = fetcher
            .fetch_and_parse(&url, 8, 100, None, None)
            .await
            .expect("fetch");
        assert!(second.starts_with("Hello 🦀 world"), "{second}");
        assert!(
            second.contains(
                "[Content info: Showing characters 8-21 of 21 total | cache=hit | parse_mode=text]"
            ),
            "{second}"
        );
        assert_eq!(*requests.lock().expect("lock"), 1);
    }

    #[tokio::test]
    async fn honours_parse_mode_override() {
        let address = serve_page(PAGE).await;
        let text = fetcher(true)
            .fetch_and_parse(
                &format!("http://{address}/page"),
                0,
                8000,
                None,
                Some("markdown"),
            )
            .await
            .expect("fetch");
        assert!(text.starts_with("Hello 🦀 world"), "{text}");
        assert!(text.contains("| parse_mode=markdown]"), "{text}");
    }

    #[tokio::test]
    async fn rejects_unknown_backend_and_parse_mode() {
        let fetcher = fetcher(true);
        let url = "http://127.0.0.1:1/page";
        assert_eq!(
            fetcher
                .fetch_and_parse(url, 0, 10, Some("curl"), None)
                .await
                .expect_err("fetch error")
                .to_string(),
            "Error: Unknown fetch backend 'curl'. Supported: [\"httpx\"]"
        );
        assert_eq!(
            fetcher
                .fetch_and_parse(url, 0, 10, None, Some("XML"))
                .await
                .expect_err("fetch error")
                .to_string(),
            "Error: Unknown parse_mode 'xml'. Supported: [\"text\", \"main\", \"markdown\"]"
        );
    }

    #[tokio::test]
    async fn blocks_private_addresses_by_default() {
        let address = serve_page(PAGE).await;
        let text = fetcher(false)
            .fetch_and_parse(&format!("http://{address}/page"), 0, 8000, None, None)
            .await
            .expect_err("fetch error")
            .to_string();
        assert!(text.starts_with("Error: Refusing to fetch "), "{text}");
        assert!(text.contains("non-public address 127.0.0.1"), "{text}");
        assert!(text.contains("DDG_ALLOW_PRIVATE_URLS=1"), "{text}");
    }

    #[tokio::test]
    async fn rejects_invalid_and_unsupported_urls() {
        let fetcher = fetcher(true);
        let invalid = fetcher
            .fetch_and_parse("not-a-url", 0, 8000, None, None)
            .await
            .expect_err("fetch error")
            .to_string();
        assert!(
            invalid.starts_with("Error: Invalid URL 'not-a-url'"),
            "{invalid}"
        );
        assert!(invalid.contains("http:// or https://"), "{invalid}");
        let ftp = fetcher
            .fetch_and_parse("ftp://example.com/file", 0, 8000, None, None)
            .await
            .expect_err("fetch error")
            .to_string();
        assert_eq!(
            ftp,
            "Error: Refusing to fetch ftp://example.com/file (unsupported URL scheme 'ftp://' (only http and https are allowed))."
        );
        let credentials = fetcher
            .fetch_and_parse("http://user:secret@example.com/", 0, 8000, None, None)
            .await
            .expect_err("fetch error")
            .to_string();
        assert!(
            credentials.contains("credentials are not allowed"),
            "{credentials}"
        );
    }

    #[tokio::test]
    async fn follows_redirects_and_revalidates_each_hop() {
        let target = serve_page(PAGE).await;
        let location = format!("http://{target}/final");
        let origin = testutil::spawn(move |_| {
            response("302 Found", &[("Location", location.as_str())], b"")
        })
        .await;
        let text = fetcher(true)
            .fetch_and_parse(&format!("http://{origin}/start"), 0, 8000, None, None)
            .await
            .expect("fetch");
        assert!(text.starts_with("Example Hello"), "{text}");
    }

    #[tokio::test]
    async fn refuses_redirect_to_unsupported_scheme() {
        let origin =
            testutil::spawn(|_| response("302 Found", &[("Location", "file:///etc/passwd")], b""))
                .await;
        let text = fetcher(true)
            .fetch_and_parse(&format!("http://{origin}/start"), 0, 8000, None, None)
            .await
            .expect_err("fetch error")
            .to_string();
        assert!(
            text.starts_with(
                "Error: Refusing to fetch file:///etc/passwd (unsupported URL scheme 'file://'"
            ),
            "{text}"
        );
    }

    #[tokio::test]
    async fn stops_after_five_redirects() {
        let address =
            testutil::spawn(|_| response("302 Found", &[("Location", "/again")], b"")).await;
        let text = fetcher(true)
            .fetch_and_parse(&format!("http://{address}/start"), 0, 8000, None, None)
            .await
            .expect_err("fetch error")
            .to_string();
        assert_eq!(text, "Error: Too many redirects (>5).");
    }

    #[tokio::test]
    async fn retries_once_after_http_429() {
        let requests = Arc::new(Mutex::new(0usize));
        let counter = Arc::clone(&requests);
        let address = testutil::spawn(move |_| {
            let mut count = counter.lock().expect("lock");
            *count += 1;
            if *count == 1 {
                response(
                    "429 Too Many Requests",
                    &[("Retry-After", "0")],
                    b"slow down",
                )
            } else {
                response("200 OK", &[("Content-Type", "text/html")], PAGE.as_bytes())
            }
        })
        .await;
        let text = fetcher(true)
            .fetch_and_parse(&format!("http://{address}/page"), 0, 8000, None, None)
            .await
            .expect("fetch");
        assert!(text.starts_with("Example Hello"), "{text}");
        assert_eq!(*requests.lock().expect("lock"), 2);
    }

    #[tokio::test]
    async fn reports_http_errors() {
        let address = testutil::spawn(|_| {
            response("404 Not Found", &[("Content-Type", "text/html")], b"nope")
        })
        .await;
        let text = fetcher(true)
            .fetch_and_parse(&format!("http://{address}/missing"), 0, 8000, None, None)
            .await
            .expect_err("fetch error")
            .to_string();
        assert!(
            text.starts_with("Error: Could not access the webpage (HTTP 404 Not Found"),
            "{text}"
        );
    }

    #[tokio::test]
    async fn refuses_oversized_responses() {
        let address = testutil::spawn(|_| {
            response(
                "200 OK",
                &[("Content-Type", "text/html")],
                &vec![b'a'; MAX_BODY_BYTES + 1],
            )
        })
        .await;
        let text = fetcher(true)
            .fetch_and_parse(&format!("http://{address}/big"), 0, 8000, None, None)
            .await
            .expect_err("fetch error")
            .to_string();
        assert!(
            text.starts_with("Error: The response is larger than the 5242880 byte limit"),
            "{text}"
        );
    }

    #[tokio::test]
    async fn decodes_legacy_charsets() {
        let body = encoding_rs::WINDOWS_1251
            .encode("<p>Привет</p>")
            .0
            .into_owned();
        let address = testutil::spawn(move |_| {
            response(
                "200 OK",
                &[("Content-Type", "text/html; charset=windows-1251")],
                &body,
            )
        })
        .await;
        let text = fetcher(true)
            .fetch_and_parse(&format!("http://{address}/page"), 0, 8000, None, None)
            .await
            .expect("fetch");
        assert!(text.starts_with("Привет"), "{text}");
    }

    #[tokio::test]
    async fn markdown_links_use_the_final_redirect_url() {
        let target = serve_page("<h2><a href='next'>Next</a></h2>").await;
        let location = format!("http://{target}/docs/page");
        let origin =
            testutil::spawn(move |_| response("302 Found", &[("Location", &location)], b"")).await;
        let text = fetcher(true)
            .fetch_and_parse(
                &format!("http://{origin}/start"),
                0,
                8000,
                None,
                Some("markdown"),
            )
            .await
            .expect("fetch");
        assert!(
            text.starts_with(&format!("## [Next](http://{target}/docs/next)")),
            "{text}"
        );
    }

    #[tokio::test]
    async fn total_timeout_includes_limiter_wait() {
        let mut fetcher = Fetcher::new("text", true, 1, 300, 64).expect("client");
        fetcher.call_timeout = Duration::from_millis(80);
        fetcher.limiter.acquire().await;
        let result = tokio::time::timeout(
            Duration::from_secs(2),
            fetcher.fetch_and_parse("http://127.0.0.1:1/", 0, 8000, None, None),
        )
        .await
        .expect("total deadline");
        assert!(matches!(result, Err(FetchError::Timeout)));
    }

    #[tokio::test]
    async fn total_timeout_includes_retry_wait_and_does_not_cache_errors() {
        let requests = Arc::new(Mutex::new(0usize));
        let counter = Arc::clone(&requests);
        let address = testutil::spawn(move |_| {
            *counter.lock().expect("lock") += 1;
            response("429 Too Many Requests", &[("Retry-After", "30")], b"")
        })
        .await;
        let mut fetcher = fetcher(true);
        fetcher.call_timeout = Duration::from_millis(80);
        let url = format!("http://{address}/");
        let result = tokio::time::timeout(
            Duration::from_secs(2),
            fetcher.fetch_and_parse(&url, 0, 8000, None, None),
        )
        .await
        .expect("total deadline");
        assert!(matches!(result, Err(FetchError::Timeout)));
        assert_eq!(*requests.lock().expect("lock"), 1);
        assert!(
            fetcher
                .cache
                .get(&content_cache_key(&Url::parse(&url).unwrap(), "text"))
                .is_none()
        );
    }

    #[test]
    fn total_timeout_includes_processing_queue() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .expect("runtime");
        let (release, wait) = std::sync::mpsc::channel();
        let (started, ready) = std::sync::mpsc::channel();
        let blocker = runtime.spawn_blocking(move || {
            started.send(()).expect("started");
            wait.recv().expect("release");
        });
        ready
            .recv_timeout(Duration::from_secs(2))
            .expect("worker started");
        let result = runtime.block_on(async {
            let address = serve_page(PAGE).await;
            let mut fetcher = fetcher(true);
            fetcher.call_timeout = Duration::from_millis(80);
            let url = format!("http://{address}/");
            let result = fetcher.fetch_and_parse(&url, 0, 8000, None, None).await;
            let cached = fetcher
                .cache
                .get(&content_cache_key(&Url::parse(&url).unwrap(), "text"));
            (result, cached)
        });
        release.send(()).expect("release worker");
        runtime.block_on(blocker).expect("worker");
        assert!(matches!(result.0, Err(FetchError::Timeout)));
        assert!(result.1.is_none());
    }

    #[test]
    fn retry_after_uses_only_numeric_seconds() {
        let mut headers = HeaderMap::new();
        assert_eq!(retry_after(&headers), DEFAULT_RETRY_AFTER);
        headers.insert(RETRY_AFTER, "5".parse().expect("header"));
        assert_eq!(retry_after(&headers), Duration::from_secs(5));
        headers.insert(RETRY_AFTER, "120".parse().expect("header"));
        assert_eq!(retry_after(&headers), MAX_RETRY_AFTER);
        headers.insert(RETRY_AFTER, "-3".parse().expect("header"));
        assert_eq!(retry_after(&headers), Duration::ZERO);
        headers.insert(
            RETRY_AFTER,
            "Wed, 21 Oct 2015 07:28:00 GMT".parse().expect("header"),
        );
        assert_eq!(retry_after(&headers), DEFAULT_RETRY_AFTER);
    }

    #[test]
    fn reads_charset_from_content_type() {
        assert_eq!(
            charset_from_content_type("text/html; charset=UTF-8").as_deref(),
            Some("UTF-8")
        );
        assert_eq!(
            charset_from_content_type("text/html;Charset=\"koi8-r\"").as_deref(),
            Some("koi8-r")
        );
        assert_eq!(charset_from_content_type("text/html"), None);
    }

    #[test]
    fn pagination_note_without_cache() {
        let text = paginate("abcdef", 2, 2, None, "text");
        assert_eq!(
            text,
            "cd\n\n[Content truncated. Showing characters 2-4 of 6 total. Use start_index=4 to continue reading.]"
        );
        let beyond = paginate("abc", 99, 2, Some("hit"), "text");
        assert!(beyond.starts_with(
            "\n\n[Content info: Showing characters 3-3 of 3 total | cache=hit | parse_mode=text]"
        ));
    }
}
