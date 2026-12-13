use std::{fmt, time::Duration};

use reqwest::Client;
use serde_json::{Map, Value};
use tokio::sync::Mutex;
use url::Url;

use crate::{
    http::{BodyError, read_body_limited},
    limiter::RateLimiter,
};

const DEFAULT_BASE_URL: &str = "https://google.serper.dev/search";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
static EMPTY: Vec<Value> = Vec::new();

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchResult {
    pub title: String,
    pub link: String,
    pub snippet: String,
}

/// Failures are phrased for the model. None of them can contain the API key or
/// the provider response body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SearchError {
    MissingApiKey,
    EmptyQuery,
    InvalidRegion,
    Rejected(u16),
    Quota(u16),
    Http(u16),
    InvalidJson,
    Timeout,
    Connection,
    UnexpectedResponse,
    UnrecognizedResponse,
    NoUsableResults,
}

impl fmt::Display for SearchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingApiKey => write!(
                f,
                "SERPER_API_KEY is not set. Add it to the server environment and restart the MCP server."
            ),
            Self::EmptyQuery => write!(f, "Search query must not be empty."),
            Self::InvalidRegion => write!(
                f,
                "Invalid search region. Use a country like 'ru', a region/language like 'ru-ru', or 'wt-wt'."
            ),
            Self::Rejected(status) => write!(
                f,
                "Serper rejected the API key or access (HTTP {status}). Check SERPER_API_KEY and your Serper account."
            ),
            Self::Quota(status) => write!(
                f,
                "Serper quota, credits, or rate limit reached (HTTP {status}). Check your Serper plan or try again later."
            ),
            Self::Http(status) => write!(
                f,
                "Serper returned an unexpected error (HTTP {status}). Try again later."
            ),
            Self::InvalidJson => write!(
                f,
                "Serper returned an invalid JSON response. Try again later."
            ),
            Self::Timeout => write!(f, "Serper search request timed out. Try again later."),
            Self::Connection => write!(
                f,
                "Could not reach Serper. Check network connectivity and try again."
            ),
            Self::UnexpectedResponse => write!(
                f,
                "Serper returned an unexpected error response. Check SERPER_API_KEY and your Serper account."
            ),
            Self::UnrecognizedResponse => {
                write!(f, "Serper returned an unrecognized response format.")
            }
            Self::NoUsableResults => write!(
                f,
                "Serper returned no usable organic results. Try a different query."
            ),
        }
    }
}

impl std::error::Error for SearchError {}

/// Translate a region string into Serper `gl`/`hl` parameters.
pub fn region_parameters(region: &str) -> Result<Map<String, Value>, SearchError> {
    let region = region.trim().to_ascii_lowercase();
    let mut parameters = Map::new();
    if region.is_empty() || region == "wt-wt" {
        return Ok(parameters);
    }
    let (country, language) = match region.split_once('-') {
        Some((country, language)) => (country, Some(language)),
        None => (region.as_str(), None),
    };
    let valid = country.len() == 2
        && language.is_none_or(|language| language.len() == 2)
        && region
            .chars()
            .all(|ch| ch.is_ascii_lowercase() || ch == '-');
    if !valid {
        return Err(SearchError::InvalidRegion);
    }
    let country = if country == "uk" { "gb" } else { country };
    parameters.insert("gl".to_owned(), Value::String(country.to_owned()));
    if let Some(language) = language {
        parameters.insert("hl".to_owned(), Value::String(language.to_owned()));
    }
    Ok(parameters)
}

fn is_http_url(link: &str) -> bool {
    Url::parse(link)
        .is_ok_and(|url| matches!(url.scheme(), "http" | "https") && url.host().is_some())
}

fn parse_results(data: &Value, limit: usize) -> Result<Vec<SearchResult>, SearchError> {
    let Some(object) = data.as_object() else {
        return Err(SearchError::UnexpectedResponse);
    };
    if object.contains_key("error") || object.contains_key("message") {
        return Err(SearchError::UnexpectedResponse);
    }
    let organic = match object.get("organic") {
        Some(value) => value.as_array().ok_or(SearchError::UnrecognizedResponse)?,
        None if object.get("searchParameters").is_some_and(Value::is_object) => &EMPTY,
        None => return Err(SearchError::UnrecognizedResponse),
    };
    let mut results = Vec::new();
    for item in organic {
        let Some(item) = item.as_object() else {
            continue;
        };
        let title = item
            .get("title")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|title| !title.is_empty());
        let link = item
            .get("link")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|link| !link.is_empty());
        let (Some(title), Some(link)) = (title, link) else {
            continue;
        };
        if !is_http_url(link) {
            continue;
        }
        results.push(SearchResult {
            title: title.to_owned(),
            link: link.to_owned(),
            snippet: item
                .get("snippet")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
        });
        if results.len() >= limit {
            break;
        }
    }
    if !organic.is_empty() && results.is_empty() {
        return Err(SearchError::NoUsableResults);
    }
    Ok(results)
}

pub fn format_results(results: &[SearchResult]) -> String {
    if results.is_empty() {
        return "No results were found for your search query. Try a more specific or rephrased query."
            .to_owned();
    }
    let mut output = Vec::with_capacity(results.len() * 4 + 1);
    output.push(format!("Found {} search results:\n", results.len()));
    for (index, result) in results.iter().enumerate() {
        output.push(format!("{}. {}", index + 1, result.title));
        output.push(format!("   URL: {}", result.link));
        output.push(format!("   Summary: {}", result.snippet));
        output.push(String::new());
    }
    output.join("\n")
}

/// Serper.dev client. One in-flight request at a time, rate limited, no retries
/// on the paid endpoint and no alternative provider.
pub struct SerperSearcher {
    api_key: String,
    default_region: String,
    base_url: String,
    client: Client,
    limiter: RateLimiter,
    request_lock: Mutex<()>,
    call_timeout: Duration,
}

impl SerperSearcher {
    pub fn new(
        api_key: String,
        default_region: String,
        requests_per_minute: u32,
    ) -> Result<Self, String> {
        Ok(Self::with_client(
            api_key,
            default_region,
            requests_per_minute,
            DEFAULT_BASE_URL.to_owned(),
            Self::build_client()?,
        ))
    }

    #[cfg(test)]
    pub fn with_base_url(
        api_key: &str,
        default_region: &str,
        requests_per_minute: u32,
        base_url: impl Into<String>,
    ) -> Self {
        Self::with_client(
            api_key.to_owned(),
            default_region.to_owned(),
            requests_per_minute,
            base_url.into(),
            Self::build_client().expect("HTTP client"),
        )
    }

    fn build_client() -> Result<Client, String> {
        Client::builder()
            .timeout(REQUEST_TIMEOUT)
            .build()
            .map_err(|error| format!("Could not create the Serper HTTP client: {error}"))
    }

    fn with_client(
        api_key: String,
        default_region: String,
        requests_per_minute: u32,
        base_url: String,
        client: Client,
    ) -> Self {
        Self {
            api_key,
            default_region,
            base_url,
            client,
            limiter: RateLimiter::per_minute(requests_per_minute),
            request_lock: Mutex::new(()),
            call_timeout: REQUEST_TIMEOUT,
        }
    }

    pub fn has_api_key(&self) -> bool {
        !self.api_key.is_empty()
    }

    pub async fn search(
        &self,
        query: &str,
        max_results: i64,
        region: &str,
    ) -> Result<Vec<SearchResult>, SearchError> {
        let deadline = tokio::time::Instant::now() + self.call_timeout;
        let result =
            tokio::time::timeout_at(deadline, self.search_inner(query, max_results, region))
                .await
                .map_err(|_| SearchError::Timeout)?;
        if tokio::time::Instant::now() >= deadline {
            return Err(SearchError::Timeout);
        }
        result
    }

    async fn search_inner(
        &self,
        query: &str,
        max_results: i64,
        region: &str,
    ) -> Result<Vec<SearchResult>, SearchError> {
        if self.api_key.is_empty() {
            return Err(SearchError::MissingApiKey);
        }
        let query = query.trim();
        if query.is_empty() {
            return Err(SearchError::EmptyQuery);
        }
        let limit = max_results.clamp(1, 20) as usize;
        let effective_region = if region.is_empty() {
            self.default_region.as_str()
        } else {
            region
        };
        let mut payload = Map::new();
        payload.insert("q".to_owned(), Value::String(query.to_owned()));
        payload.insert("num".to_owned(), Value::from(limit));
        payload.extend(region_parameters(effective_region)?);
        tracing::info!(
            "Searching Serper for: {query} (Region: {}, Max results: {limit})",
            effective_region.trim()
        );
        let body = {
            let _guard = self.request_lock.lock().await;
            self.limiter.acquire().await;
            self.request(&payload).await?
        };
        tokio::task::spawn_blocking(move || {
            let data = serde_json::from_slice(&body).map_err(|_| SearchError::InvalidJson)?;
            parse_results(&data, limit)
        })
        .await
        .map_err(|_| SearchError::UnexpectedResponse)?
    }

    async fn request(&self, payload: &Map<String, Value>) -> Result<Vec<u8>, SearchError> {
        let response = self
            .client
            .post(&self.base_url)
            .header("X-API-KEY", &self.api_key)
            .json(payload)
            .send()
            .await
            .map_err(transport_error)?;
        let status = response.status();
        match status.as_u16() {
            200 => {}
            401 | 403 => return Err(SearchError::Rejected(status.as_u16())),
            402 | 429 => return Err(SearchError::Quota(status.as_u16())),
            other => return Err(SearchError::Http(other)),
        }
        let body = read_body_limited(response, MAX_RESPONSE_BYTES)
            .await
            .map_err(|error| match error {
                BodyError::TooLarge => SearchError::UnexpectedResponse,
                BodyError::Transport(error) => transport_error(error),
            })?;
        Ok(body)
    }
}

fn transport_error(error: reqwest::Error) -> SearchError {
    if error.is_timeout() {
        SearchError::Timeout
    } else {
        SearchError::Connection
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::testutil::{self, response};

    fn searcher(base_url: String) -> SerperSearcher {
        SerperSearcher::with_base_url("test-key", "", 30, base_url)
    }

    async fn search_with_response(
        status: &str,
        body: &str,
    ) -> Result<Vec<SearchResult>, SearchError> {
        let status = status.to_owned();
        let body = body.to_owned();
        let address = testutil::spawn(move |_| {
            response(
                &status,
                &[("Content-Type", "application/json")],
                body.as_bytes(),
            )
        })
        .await;
        searcher(format!("http://{address}/search"))
            .search("rust", 10, "")
            .await
    }

    #[tokio::test]
    async fn total_timeout_includes_request_queue_and_recovers() {
        let address = testutil::spawn(|_| {
            response(
                "200 OK",
                &[("Content-Type", "application/json")],
                br#"{"organic":[]}"#,
            )
        })
        .await;
        let mut searcher = searcher(format!("http://{address}/search"));
        searcher.call_timeout = Duration::from_millis(80);
        let guard = searcher.request_lock.lock().await;
        let result = tokio::time::timeout(Duration::from_secs(2), searcher.search("rust", 10, ""))
            .await
            .expect("total deadline");
        assert_eq!(result, Err(SearchError::Timeout));
        drop(guard);
        searcher.call_timeout = Duration::from_secs(2);
        assert_eq!(searcher.search("rust", 10, "").await, Ok(vec![]));
    }

    #[tokio::test]
    async fn total_timeout_includes_limiter_and_releases_request_lock() {
        let mut searcher =
            SerperSearcher::with_base_url("test-key", "", 1, "http://127.0.0.1:1/search");
        searcher.call_timeout = Duration::from_millis(80);
        searcher.limiter.acquire().await;
        let result = tokio::time::timeout(Duration::from_secs(2), searcher.search("rust", 10, ""))
            .await
            .expect("total deadline");
        assert_eq!(result, Err(SearchError::Timeout));
        assert!(searcher.request_lock.try_lock().is_ok());
    }

    #[test]
    fn region_parameters_follow_the_python_mapping() {
        let parameters = |region: &str| region_parameters(region).expect("valid region");
        assert!(parameters("").is_empty());
        assert!(parameters("wt-wt").is_empty());
        assert_eq!(parameters("ru")["gl"], "ru");
        assert_eq!(parameters("uk-en")["gl"], "gb");
        assert_eq!(parameters("uk-en")["hl"], "en");
        assert_eq!(parameters(" RU-Ru ")["gl"], "ru");
        assert_eq!(parameters(" RU-Ru ")["hl"], "ru");
        for region in ["russia", "r", "ru-rus", "ru_ru", "ru-", "-ru", "ru-ru-"] {
            assert_eq!(
                region_parameters(region),
                Err(SearchError::InvalidRegion),
                "{region}"
            );
        }
    }

    #[tokio::test]
    async fn validates_input_before_any_request() {
        let no_key = SerperSearcher::with_base_url("", "", 30, "http://127.0.0.1:1/search");
        assert_eq!(
            no_key.search("rust", 10, "").await,
            Err(SearchError::MissingApiKey)
        );
        let searcher = searcher("http://127.0.0.1:1/search".to_owned());
        assert_eq!(
            searcher.search("   ", 10, "").await,
            Err(SearchError::EmptyQuery)
        );
        assert_eq!(
            searcher.search("rust", 10, "russia").await,
            Err(SearchError::InvalidRegion)
        );
    }

    #[tokio::test]
    async fn sends_credentials_and_payload_and_parses_results() {
        let requests = Arc::new(Mutex::new(Vec::<String>::new()));
        let captured = Arc::clone(&requests);
        let address = testutil::spawn(move |request| {
            captured.lock().expect("lock").push(request.to_owned());
            response(
                "200 OK",
                &[("Content-Type", "application/json")],
                br#"{"organic":[{"title":" First ","link":"https://example.com/1","snippet":"One"},{"title":"Second","link":"http://example.com/2"},{"title":"Bad","link":"javascript:alert(1)"},{"title":"Third","link":"https://example.com/3"}]}"#,
            )
        })
        .await;
        let results = searcher(format!("http://{address}/search"))
            .search("  rust  ", 50, "uk-en")
            .await
            .expect("search");
        assert_eq!(
            results,
            vec![
                SearchResult {
                    title: "First".to_owned(),
                    link: "https://example.com/1".to_owned(),
                    snippet: "One".to_owned(),
                },
                SearchResult {
                    title: "Second".to_owned(),
                    link: "http://example.com/2".to_owned(),
                    snippet: String::new(),
                },
                SearchResult {
                    title: "Third".to_owned(),
                    link: "https://example.com/3".to_owned(),
                    snippet: String::new(),
                },
            ]
        );
        let request = requests.lock().expect("lock")[0].clone();
        assert!(request.starts_with("POST /search HTTP/1.1"), "{request}");
        assert!(
            request
                .to_ascii_lowercase()
                .contains("\r\nx-api-key: test-key\r\n"),
            "{request}"
        );
        let (_, body) = request.split_once("\r\n\r\n").expect("request body");
        let body: Value = serde_json::from_str(body).expect("JSON body");
        assert_eq!(body["q"], "rust");
        assert_eq!(body["num"], 20);
        assert_eq!(body["gl"], "gb");
        assert_eq!(body["hl"], "en");
    }

    #[tokio::test]
    async fn honors_the_result_limit_and_server_default_region() {
        let requests = Arc::new(Mutex::new(Vec::<String>::new()));
        let captured = Arc::clone(&requests);
        let address = testutil::spawn(move |request| {
            captured.lock().expect("lock").push(request.to_owned());
            response(
                "200 OK",
                &[("Content-Type", "application/json")],
                br#"{"organic":[{"title":"1","link":"https://e/1"},{"title":"2","link":"https://e/2"},{"title":"3","link":"https://e/3"}]}"#,
            )
        })
        .await;
        let searcher = SerperSearcher::with_base_url(
            "test-key",
            "de-de",
            30,
            format!("http://{address}/search"),
        );
        let results = searcher.search("rust", 0, "").await.expect("search");
        assert_eq!(results.len(), 1);
        let request = requests.lock().expect("lock")[0].clone();
        let (_, body) = request.split_once("\r\n\r\n").expect("request body");
        let body: Value = serde_json::from_str(body).expect("JSON body");
        assert_eq!(body["num"], 1);
        assert_eq!(body["gl"], "de");
        assert_eq!(body["hl"], "de");
    }

    #[tokio::test]
    async fn maps_provider_failures_to_sanitized_errors() {
        assert_eq!(
            search_with_response("401 Unauthorized", r#"{"message":"bad key"}"#).await,
            Err(SearchError::Rejected(401))
        );
        assert_eq!(
            search_with_response("403 Forbidden", "{}").await,
            Err(SearchError::Rejected(403))
        );
        assert_eq!(
            search_with_response("429 Too Many Requests", "{}").await,
            Err(SearchError::Quota(429))
        );
        assert_eq!(
            search_with_response("500 Internal Server Error", "boom").await,
            Err(SearchError::Http(500))
        );
        assert_eq!(
            search_with_response("200 OK", "not json").await,
            Err(SearchError::InvalidJson)
        );
        assert_eq!(
            search_with_response("200 OK", r#"{"message":"nope"}"#).await,
            Err(SearchError::UnexpectedResponse)
        );
        assert_eq!(
            search_with_response("200 OK", r#"{"organic":"x"}"#).await,
            Err(SearchError::UnrecognizedResponse)
        );
        assert_eq!(
            search_with_response("200 OK", r#"{"organic":[{"title":"t","link":"ftp://x/"}]}"#)
                .await,
            Err(SearchError::NoUsableResults)
        );
        assert_eq!(
            search_with_response("200 OK", r#"{"searchParameters":{"q":"rust"}}"#).await,
            Ok(Vec::new())
        );
    }

    #[test]
    fn error_messages_never_mention_the_key() {
        let errors = [
            SearchError::MissingApiKey,
            SearchError::EmptyQuery,
            SearchError::InvalidRegion,
            SearchError::Rejected(401),
            SearchError::Quota(429),
            SearchError::Http(503),
            SearchError::InvalidJson,
            SearchError::Timeout,
            SearchError::Connection,
            SearchError::UnexpectedResponse,
            SearchError::UnrecognizedResponse,
            SearchError::NoUsableResults,
        ];
        for error in errors {
            let message = error.to_string();
            assert!(!message.is_empty());
            assert!(!message.contains("test-key"), "{message}");
        }
    }

    #[test]
    fn formats_results_like_the_python_tool() {
        assert_eq!(
            format_results(&[]),
            "No results were found for your search query. Try a more specific or rephrased query."
        );
        let results = vec![
            SearchResult {
                title: "A".to_owned(),
                link: "https://a".to_owned(),
                snippet: "sa".to_owned(),
            },
            SearchResult {
                title: "B".to_owned(),
                link: "https://b".to_owned(),
                snippet: "sb".to_owned(),
            },
        ];
        assert_eq!(
            format_results(&results),
            "Found 2 search results:\n\n1. A\n   URL: https://a\n   Summary: sa\n\n2. B\n   URL: https://b\n   Summary: sb\n"
        );
    }
}
