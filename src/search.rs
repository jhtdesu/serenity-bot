use std::fmt;
use std::time::Duration;

use serde::{Deserialize, Serialize};

fn default_max_results() -> usize {
    5
}

#[derive(Debug, Clone, Deserialize)]
pub struct SearchConfig {
    pub api_key: String,
    pub base_url: Option<String>,
    #[serde(default = "default_max_results")]
    pub max_results: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

#[derive(Debug)]
pub enum SearchError {
    Http(reqwest::Error),
    Api { status: u16, body: String },
}

impl fmt::Display for SearchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Http(err) => write!(f, "HTTP request error: {err}"),
            Self::Api { status, body } => write!(f, "Search API returned status {status}: {body}"),
        }
    }
}

impl std::error::Error for SearchError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Http(err) => Some(err),
            Self::Api { .. } => None,
        }
    }
}

impl From<reqwest::Error> for SearchError {
    fn from(err: reqwest::Error) -> Self {
        Self::Http(err)
    }
}

#[derive(Serialize)]
struct TavilyRequest<'a> {
    api_key: &'a str,
    query: &'a str,
    max_results: usize,
    search_depth: &'static str,
}

#[derive(Deserialize)]
struct SearchApiResponse {
    #[serde(default)]
    results: Vec<RawSearchResult>,
}

#[derive(Deserialize)]
struct RawSearchResult {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    content: Option<String>,
}

pub struct SearchClient {
    client: reqwest::Client,
    endpoint: String,
    api_key: String,
    max_results: usize,
}

impl SearchClient {
    pub fn new(config: &SearchConfig, client: reqwest::Client) -> Self {
        let base = config
            .base_url
            .as_deref()
            .unwrap_or("https://api.tavily.com")
            .trim_end_matches('/');

        Self {
            client,
            endpoint: format!("{base}/search"),
            api_key: config.api_key.trim().to_string(),
            max_results: config.max_results,
        }
    }

    pub async fn search(&self, query: &str) -> Result<Vec<SearchResult>, SearchError> {
        let payload = TavilyRequest {
            api_key: &self.api_key,
            query,
            max_results: self.max_results,
            search_depth: "basic",
        };
        let response = self
            .client
            .post(&self.endpoint)
            .timeout(Duration::from_secs(15))
            .json(&payload)
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(SearchError::Api {
                status: status.as_u16(),
                body,
            });
        }

        let parsed: SearchApiResponse = response.json().await?;
        let results = parsed
            .results
            .into_iter()
            .filter_map(|item| {
                let title = item.title?.trim().to_string();
                let url = item.url?.trim().to_string();
                if title.is_empty() || url.is_empty() {
                    return None;
                }
                let snippet = item.content.unwrap_or_default().trim().to_string();
                Some(SearchResult {
                    title,
                    url,
                    snippet,
                })
            })
            .take(self.max_results)
            .collect();

        Ok(results)
    }
}

pub fn format_search_context(query: &str, results: &[SearchResult]) -> String {
    if results.is_empty() {
        return format!(
            "Web search query: {query}\n\nNo web results found.\n\nAnswer the user's query based on the lack of live web results, and be clear that no results were returned."
        );
    }

    let mut out = format!("Web search query: {query}\n\nLive web results:\n");
    for (idx, result) in results.iter().enumerate() {
        let num = idx + 1;
        out.push_str(&format!("\n{num}. {}\nURL: {}\n", result.title, result.url));
        if !result.snippet.is_empty() {
            out.push_str(&format!("{}\n", result.snippet));
        }
    }
    out.push_str("\nAnswer the user's query using these live web results and cite URLs when helpful. Never use 【...†...】 citation markers.");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn search_config_deserializes_with_default_and_explicit_max_results() {
        let default_cfg: SearchConfig =
            toml::from_str(r#"api_key = "tvly-default""#).expect("valid default config");
        assert_eq!(default_cfg.api_key, "tvly-default");
        assert_eq!(default_cfg.base_url, None);
        assert_eq!(default_cfg.max_results, 5);

        let explicit_cfg: SearchConfig = toml::from_str(
            r#"
            api_key = "tvly-test"
            base_url = "https://custom.tavily.example"
            max_results = 3
            "#,
        )
        .expect("valid explicit config");
        assert_eq!(explicit_cfg.api_key, "tvly-test");
        assert_eq!(
            explicit_cfg.base_url.as_deref(),
            Some("https://custom.tavily.example")
        );
        assert_eq!(explicit_cfg.max_results, 3);
    }

    #[test]
    fn format_search_context_formats_results_and_empty_state() {
        let empty = format_search_context("rust async", &[]);
        assert!(empty.contains("Web search query: rust async"));
        assert!(empty.contains("No web results found."));

        let results = vec![
            SearchResult {
                title: "Rust Lang".to_string(),
                url: "https://www.rust-lang.org".to_string(),
                snippet: "A language empowering everyone.".to_string(),
            },
            SearchResult {
                title: "Tokio".to_string(),
                url: "https://tokio.rs".to_string(),
                snippet: String::new(),
            },
        ];
        let formatted = format_search_context("rust async", &results);
        assert!(formatted.contains("1. Rust Lang\nURL: https://www.rust-lang.org\nA language empowering everyone."));
        assert!(formatted.contains("2. Tokio\nURL: https://tokio.rs\n"));
        assert!(formatted.contains("cite URLs when helpful"));
    }

    async fn spawn_mock_search_server(
        status_line: &str,
        response_body: &str,
    ) -> (String, tokio::task::JoinHandle<(String, String)>) {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral port");
        let addr = listener.local_addr().expect("local addr");
        let url = format!("http://{addr}/");
        let status_line = status_line.to_string();
        let response_body = response_body.to_string();

        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept connection");
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];

            let header_end = loop {
                let n = socket.read(&mut tmp).await.expect("read request");
                assert!(n > 0, "unexpected EOF before headers");
                buf.extend_from_slice(&tmp[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos + 4;
                }
            };

            let headers = String::from_utf8_lossy(&buf[..header_end]).to_string();
            let content_length = headers
                .lines()
                .find_map(|line| {
                    let (name, val) = line.split_once(':')?;
                    if name.eq_ignore_ascii_case("content-length") {
                        val.trim().parse::<usize>().ok()
                    } else {
                        None
                    }
                })
                .unwrap_or(0);

            while buf.len() < header_end + content_length {
                let n = socket.read(&mut tmp).await.expect("read body");
                assert!(n > 0, "unexpected EOF in body");
                buf.extend_from_slice(&tmp[..n]);
            }

            let body =
                String::from_utf8_lossy(&buf[header_end..header_end + content_length]).to_string();

            let http_response = format!(
                "{status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response_body}",
                response_body.len()
            );
            socket
                .write_all(http_response.as_bytes())
                .await
                .expect("write response");

            (headers, body)
        });

        (url, handle)
    }

    #[tokio::test]
    async fn tavily_search_posts_json_parses_and_caps_results() {
        let body = r#"{
            "results": [
                {"title": "", "url": "https://skip-empty-title.example", "content": "ignored"},
                {"title": "No URL", "url": "", "content": "ignored"},
                {"title": "First", "url": "https://one.example", "content": "Snippet one"},
                {"title": "Second", "url": "https://two.example", "content": "Snippet two"},
                {"title": "Third", "url": "https://three.example", "content": "Snippet three"}
            ]
        }"#;
        let (base_url, server) = spawn_mock_search_server("HTTP/1.1 200 OK", body).await;

        let client = SearchClient::new(
            &SearchConfig {
                api_key: "tvly-test-key".to_string(),
                base_url: Some(base_url),
                max_results: 2,
            },
            reqwest::Client::new(),
        );
        let results = client.search("current us president").await.expect("tavily succeeds");
        assert_eq!(
            results,
            vec![
                SearchResult {
                    title: "First".to_string(),
                    url: "https://one.example".to_string(),
                    snippet: "Snippet one".to_string(),
                },
                SearchResult {
                    title: "Second".to_string(),
                    url: "https://two.example".to_string(),
                    snippet: "Snippet two".to_string(),
                },
            ]
        );

        let (headers, req_body) = server.await.expect("server task");
        let first_line = headers.lines().next().unwrap_or("");
        assert!(first_line.starts_with("POST /search "), "unexpected line: {first_line}");
        let parsed: serde_json::Value = serde_json::from_str(&req_body).expect("valid JSON");
        assert_eq!(parsed["api_key"], "tvly-test-key");
        assert_eq!(parsed["query"], "current us president");
        assert_eq!(parsed["max_results"], 2);
        assert_eq!(parsed["search_depth"], "basic");
    }

    #[tokio::test]
    async fn search_returns_api_error_on_non_2xx_status() {
        let (base_url, server) =
            spawn_mock_search_server("HTTP/1.1 502 Bad Gateway", r#"{"error":"upstream down"}"#)
                .await;

        let client = SearchClient::new(
            &SearchConfig {
                api_key: "tvly-test-key".to_string(),
                base_url: Some(base_url),
                max_results: 5,
            },
            reqwest::Client::new(),
        );
        let err = client
            .search("rust")
            .await
            .expect_err("expected error on 502");

        match err {
            SearchError::Api { status, body } => {
                assert_eq!(status, 502);
                assert!(body.contains("upstream down"));
            }
            other => panic!("expected SearchError::Api, got {other:?}"),
        }

        let _ = server.await;
    }
}
