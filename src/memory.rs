use std::fmt;
use std::time::Duration;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ai::{ChatMessage, Role};

pub const DEFAULT_RETENTION_DAYS: u32 = 7;

fn default_retention_days() -> u32 {
    DEFAULT_RETENTION_DAYS
}

#[derive(Debug, Clone, Deserialize)]
pub struct MemoryConfig {
    pub database_url: String,
    #[serde(default = "default_retention_days")]
    pub retention_days: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ChatLogEntry {
    pub username: String,
    pub role: String,
    pub content: String,
    pub day: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ScopeMemory {
    pub scope_id: String,
    pub persistent_prompt: String,
    pub updated_day: String,
}

#[derive(Debug)]
pub enum MemoryError {
    InvalidConfig(String),
    Http(reqwest::Error),
    Api { status: u16, body: String },
}

impl fmt::Display for MemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "Invalid database configuration: {msg}"),
            Self::Http(err) => write!(f, "HTTP request error: {err}"),
            Self::Api { status, body } => {
                write!(f, "Neon SQL API returned status {status}: {body}")
            }
        }
    }
}

impl std::error::Error for MemoryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Http(err) => Some(err),
            Self::InvalidConfig(_) | Self::Api { .. } => None,
        }
    }
}

impl From<reqwest::Error> for MemoryError {
    fn from(err: reqwest::Error) -> Self {
        Self::Http(err)
    }
}

#[derive(Serialize)]
struct NeonQueryRequest<'a> {
    query: &'a str,
    params: &'a [Value],
}

#[derive(Deserialize)]
struct NeonQueryResponse<T> {
    #[serde(default = "Vec::new", bound(deserialize = "T: Deserialize<'de>"))]
    rows: Vec<T>,
    #[serde(default, rename = "rowCount")]
    row_count: Option<u64>,
}

#[derive(Deserialize)]
struct UserPromptRow {
    prompt: String,
}

pub fn derive_neon_http_endpoint(database_url: &str) -> Result<String, MemoryError> {
    let trimmed = database_url.trim();
    let after_scheme = trimmed
        .strip_prefix("postgres://")
        .or_else(|| trimmed.strip_prefix("postgresql://"))
        .ok_or_else(|| {
            MemoryError::InvalidConfig(
                "DATABASE_URL must start with postgres:// or postgresql://".to_string(),
            )
        })?;

    let authority_and_rest = after_scheme
        .split_once('@')
        .map(|(_, rest)| rest)
        .ok_or_else(|| {
            MemoryError::InvalidConfig("DATABASE_URL is missing host credentials separator '@'".to_string())
        })?;

    let host_port = authority_and_rest
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("");
    let host = host_port.split(':').next().unwrap_or("");
    let Some((_, domain_rest)) = host.split_once('.') else {
        return Err(MemoryError::InvalidConfig(format!(
            "DATABASE_URL host '{host}' must include a domain"
        )));
    };
    if domain_rest.is_empty() {
        return Err(MemoryError::InvalidConfig(format!(
            "DATABASE_URL host '{host}' is incomplete"
        )));
    }

    Ok(format!("https://api.{domain_rest}/sql"))
}

pub struct MemoryStore {
    client: reqwest::Client,
    endpoint: String,
    connection_string: String,
    retention_days: u32,
}

impl MemoryStore {
    pub async fn open(
        config: &MemoryConfig,
        client: reqwest::Client,
    ) -> Result<Self, MemoryError> {
        let connection_string = config.database_url.trim().to_string();
        let endpoint = derive_neon_http_endpoint(&connection_string)?;
        let store = Self::from_endpoint(endpoint, connection_string, config.retention_days, client);
        store.init_schema().await?;
        Ok(store)
    }

    fn from_endpoint(
        endpoint: String,
        connection_string: String,
        retention_days: u32,
        client: reqwest::Client,
    ) -> Self {
        Self {
            client,
            endpoint,
            connection_string,
            retention_days,
        }
    }

    async fn execute_query<T: DeserializeOwned>(
        &self,
        query: &str,
        params: &[Value],
    ) -> Result<NeonQueryResponse<T>, MemoryError> {
        let payload = NeonQueryRequest { query, params };
        let response = self
            .client
            .post(&self.endpoint)
            .timeout(Duration::from_secs(15))
            .header("Neon-Connection-String", &self.connection_string)
            .json(&payload)
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(MemoryError::Api {
                status: status.as_u16(),
                body,
            });
        }

        let parsed: NeonQueryResponse<T> = response.json().await?;
        Ok(parsed)
    }

    async fn init_schema(&self) -> Result<(), MemoryError> {
        let statements = [
            "CREATE TABLE IF NOT EXISTS chat_logs (
                id BIGSERIAL PRIMARY KEY,
                scope_id TEXT NOT NULL,
                channel_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                username TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                day TEXT NOT NULL,
                created_at BIGINT NOT NULL
            )",
            "CREATE INDEX IF NOT EXISTS idx_chat_logs_scope_day
             ON chat_logs (scope_id, day, id)",
            "CREATE TABLE IF NOT EXISTS scope_prompts (
                scope_id TEXT PRIMARY KEY,
                persistent_prompt TEXT NOT NULL,
                updated_day TEXT NOT NULL
            )",
            "CREATE TABLE IF NOT EXISTS user_prompts (
                user_id TEXT PRIMARY KEY,
                prompt TEXT NOT NULL,
                updated_at BIGINT NOT NULL
            )",
        ];

        for stmt in statements {
            self.execute_query::<Value>(stmt, &[]).await?;
        }
        Ok(())
    }

    pub fn retention_days(&self) -> u32 {
        self.retention_days
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn log_message(
        &self,
        scope_id: &str,
        channel_id: &str,
        user_id: &str,
        username: &str,
        role: &str,
        content: &str,
        day: &str,
        created_at: i64,
    ) -> Result<(), MemoryError> {
        let params = [
            Value::from(scope_id),
            Value::from(channel_id),
            Value::from(user_id),
            Value::from(username),
            Value::from(role),
            Value::from(content),
            Value::from(day),
            Value::from(created_at),
        ];
        self.execute_query::<Value>(
            "INSERT INTO chat_logs (scope_id, channel_id, user_id, username, role, content, day, created_at) \
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
            &params,
        )
        .await?;
        Ok(())
    }

    pub async fn get_recent_logs(
        &self,
        scope_id: &str,
        before_day: Option<&str>,
        limit: i64,
    ) -> Result<Vec<ChatLogEntry>, MemoryError> {
        let limit = limit.max(0);
        let mut resp = match before_day {
            Some(day) => {
                let params = [Value::from(scope_id), Value::from(day), Value::from(limit)];
                self.execute_query::<ChatLogEntry>(
                    "SELECT username, role, content, day \
                     FROM chat_logs \
                     WHERE scope_id = $1 AND day < $2 \
                     ORDER BY id DESC LIMIT $3",
                    &params,
                )
                .await?
            }
            None => {
                let params = [Value::from(scope_id), Value::from(limit)];
                self.execute_query::<ChatLogEntry>(
                    "SELECT username, role, content, day \
                     FROM chat_logs \
                     WHERE scope_id = $1 \
                     ORDER BY id DESC LIMIT $2",
                    &params,
                )
                .await?
            }
        };
        resp.rows.reverse();
        Ok(resp.rows)
    }

    pub async fn get_scope_prompt(&self, scope_id: &str) -> Result<Option<ScopeMemory>, MemoryError> {
        let params = [Value::from(scope_id)];
        let resp = self
            .execute_query::<ScopeMemory>(
                "SELECT scope_id, persistent_prompt, updated_day \
                 FROM scope_prompts WHERE scope_id = $1",
                &params,
            )
            .await?;
        Ok(resp.rows.into_iter().next())
    }

    pub async fn set_scope_prompt(
        &self,
        scope_id: &str,
        prompt: &str,
        updated_day: &str,
    ) -> Result<(), MemoryError> {
        let params = [
            Value::from(scope_id),
            Value::from(prompt),
            Value::from(updated_day),
        ];
        self.execute_query::<Value>(
            "INSERT INTO scope_prompts (scope_id, persistent_prompt, updated_day) \
             VALUES ($1, $2, $3) \
             ON CONFLICT(scope_id) DO UPDATE SET \
             persistent_prompt = excluded.persistent_prompt, \
             updated_day = excluded.updated_day",
            &params,
        )
        .await?;
        Ok(())
    }

    pub async fn get_user_prompt(&self, user_id: &str) -> Result<Option<String>, MemoryError> {
        let params = [Value::from(user_id)];
        let resp = self
            .execute_query::<UserPromptRow>(
                "SELECT prompt FROM user_prompts WHERE user_id = $1",
                &params,
            )
            .await?;
        Ok(resp.rows.into_iter().next().map(|r| r.prompt))
    }

    pub async fn set_user_prompt(
        &self,
        user_id: &str,
        prompt: &str,
        updated_at: i64,
    ) -> Result<(), MemoryError> {
        let params = [
            Value::from(user_id),
            Value::from(prompt),
            Value::from(updated_at),
        ];
        self.execute_query::<Value>(
            "INSERT INTO user_prompts (user_id, prompt, updated_at) \
             VALUES ($1, $2, $3) \
             ON CONFLICT(user_id) DO UPDATE SET \
             prompt = excluded.prompt, \
             updated_at = excluded.updated_at",
            &params,
        )
        .await?;
        Ok(())
    }

    pub async fn clear_user_prompt(&self, user_id: &str) -> Result<(), MemoryError> {
        let params = [Value::from(user_id)];
        self.execute_query::<Value>("DELETE FROM user_prompts WHERE user_id = $1", &params)
            .await?;
        Ok(())
    }

    pub async fn prune_old_logs(&self, cutoff_day: &str) -> Result<u64, MemoryError> {
        let params = [Value::from(cutoff_day)];
        let resp = self
            .execute_query::<Value>("DELETE FROM chat_logs WHERE day < $1", &params)
            .await?;
        Ok(resp.row_count.unwrap_or(0))
    }
}

/// Converts a Unix timestamp (seconds since 1970-01-01T00:00:00Z) to `YYYY-MM-DD` in UTC
/// using Howard Hinnant's `civil_from_days` algorithm.
pub fn utc_day(unix_secs: i64) -> String {
    let z = unix_secs.div_euclid(86_400) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}")
}

pub fn scope_id(guild_id: Option<u64>, channel_id: u64) -> String {
    match guild_id {
        Some(id) => format!("guild:{id}"),
        None => format!("dm:{channel_id}"),
    }
}

pub fn compose_system_prompt(
    base: Option<&str>,
    daily_prompt: Option<&str>,
    user_label: Option<&str>,
    user_prompt: Option<&str>,
) -> Option<String> {
    let mut sections = Vec::new();

    if let Some(b) = base.map(str::trim).filter(|s| !s.is_empty()) {
        sections.push(b.to_string());
    }

    if let Some(d) = daily_prompt.map(str::trim).filter(|s| !s.is_empty()) {
        sections.push(format!("Persistent conversation memory:\n{d}"));
    }

    if let Some(u) = user_prompt.map(str::trim).filter(|s| !s.is_empty()) {
        let label = user_label.map(str::trim).filter(|s| !s.is_empty());
        match label {
            Some(name) => sections.push(format!("User profile ({name}):\n{u}")),
            None => sections.push(format!("User profile:\n{u}")),
        }
    }

    if sections.is_empty() {
        None
    } else {
        Some(sections.join("\n\n"))
    }
}

pub fn format_transcript_for_summary(logs: &[ChatLogEntry], max_chars: usize) -> String {
    if max_chars == 0 || logs.is_empty() {
        return String::new();
    }

    let mut kept = Vec::new();
    let mut used_chars = 0usize;

    for entry in logs.iter().rev() {
        let line = format!("[{}] {}: {}", entry.day, entry.username, entry.content.trim());
        let line_len = line.chars().count();
        let separator = usize::from(!kept.is_empty());
        let needed = line_len + separator;

        if used_chars + needed > max_chars {
            if kept.is_empty() {
                kept.push(clamp_prompt(&line, max_chars));
            }
            break;
        }

        used_chars += needed;
        kept.push(line);
    }

    kept.reverse();
    kept.join("\n")
}

pub fn build_summary_messages(previous_prompt: Option<&str>, transcript: &str) -> Vec<ChatMessage> {
    let system = "You maintain a concise persistent memory prompt for a Discord bot. \
Summarize the key ongoing context, tone, recurring topics, inside jokes, and member preferences \
in 150 words or fewer. Return only the updated summary text with no citation markers or preamble.";

    let mut user_content = String::new();
    if let Some(prev) = previous_prompt.map(str::trim).filter(|s| !s.is_empty()) {
        user_content.push_str("Previous persistent memory:\n");
        user_content.push_str(prev);
        user_content.push_str("\n\n");
    }
    user_content.push_str("Recent chat transcript:\n");
    user_content.push_str(transcript.trim());

    vec![
        ChatMessage::text(Role::System, system),
        ChatMessage::text(Role::User, user_content),
    ]
}

pub fn clamp_prompt(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    if max_chars == 0 || trimmed.is_empty() {
        return String::new();
    }
    match trimmed.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => trimmed[..byte_idx].trim_end().to_string(),
        None => trimmed.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn derive_neon_http_endpoint_parses_standard_and_pooled_urls() {
        assert_eq!(
            derive_neon_http_endpoint(
                "postgres://alice:secret@ep-cool-123.us-east-2.aws.neon.tech/neondb?sslmode=require"
            )
            .expect("valid postgres url"),
            "https://api.us-east-2.aws.neon.tech/sql"
        );
        assert_eq!(
            derive_neon_http_endpoint(
                "postgresql://alice:secret@ep-cool-123-pooler.c-2.us-west-2.aws.neon.tech:5432/neondb"
            )
            .expect("valid pooled url"),
            "https://api.c-2.us-west-2.aws.neon.tech/sql"
        );
        assert!(derive_neon_http_endpoint("sqlite::memory:").is_err());
        assert!(derive_neon_http_endpoint("postgres://localhost/db").is_err());
    }

    async fn spawn_mock_neon_server(
        status_line: &'static str,
        response_body: &'static str,
    ) -> (String, tokio::task::JoinHandle<(String, String)>) {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind localhost");
        let addr = listener.local_addr().expect("local addr");
        let url = format!("http://{addr}/sql");

        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept");
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];

            let header_end = loop {
                let n = socket.read(&mut tmp).await.expect("read");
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
    async fn neon_http_get_recent_logs_sends_header_and_reverses_rows() {
        let conn = "postgres://alice:pw@ep-test.us-east-2.aws.neon.tech/neondb";
        let (endpoint, server) = spawn_mock_neon_server(
            "HTTP/1.1 200 OK",
            r#"{"rows":[
                {"username":"bob","role":"user","content":"newer","day":"2026-12-23"},
                {"username":"alice","role":"user","content":"older","day":"2026-12-22"}
            ],"rowCount":2}"#,
        )
        .await;

        let store =
            MemoryStore::from_endpoint(endpoint, conn.to_string(), 7, reqwest::Client::new());
        let logs = store
            .get_recent_logs("guild:1", Some("2026-12-24"), 20)
            .await
            .expect("logs succeed");

        assert_eq!(logs.len(), 2);
        assert_eq!(logs[0].content, "older");
        assert_eq!(logs[1].content, "newer");

        let (headers, body) = server.await.expect("server task");
        let lower_headers = headers.to_ascii_lowercase();
        assert!(lower_headers.starts_with("post /sql "));
        assert!(lower_headers.contains(&format!("neon-connection-string: {conn}")));

        let req_json: Value = serde_json::from_str(&body).expect("valid JSON body");
        assert!(
            req_json["query"]
                .as_str()
                .unwrap_or("")
                .contains("WHERE scope_id = $1 AND day < $2")
        );
        assert_eq!(
            req_json["params"],
            serde_json::json!(["guild:1", "2026-12-24", 20])
        );
    }

    #[tokio::test]
    async fn neon_http_prune_and_error_handling() {
        let (endpoint, server) =
            spawn_mock_neon_server("HTTP/1.1 200 OK", r#"{"rows":[],"rowCount":3}"#).await;
        let store = MemoryStore::from_endpoint(
            endpoint,
            "postgres://u:p@ep-test.us-east-2.aws.neon.tech/db".to_string(),
            7,
            reqwest::Client::new(),
        );
        let deleted = store
            .prune_old_logs("2026-12-16")
            .await
            .expect("prune succeeds");
        assert_eq!(deleted, 3);
        let _ = server.await;

        let (err_endpoint, err_server) =
            spawn_mock_neon_server("HTTP/1.1 400 Bad Request", r#"{"message":"syntax error"}"#)
                .await;
        let err_store = MemoryStore::from_endpoint(
            err_endpoint,
            "postgres://u:p@ep-test.us-east-2.aws.neon.tech/db".to_string(),
            7,
            reqwest::Client::new(),
        );
        let err = err_store
            .get_user_prompt("u1")
            .await
            .expect_err("expected API error");
        match err {
            MemoryError::Api { status, body } => {
                assert_eq!(status, 400);
                assert!(body.contains("syntax error"));
            }
            other => panic!("expected MemoryError::Api, got {other:?}"),
        }
        let _ = err_server.await;
    }

    #[test]
    fn utc_day_formats_epoch_leap_day_and_future_date() {
        assert_eq!(utc_day(0), "1970-01-01");
        assert_eq!(utc_day(1_709_164_800), "2024-02-29");
        assert_eq!(utc_day(1_709_251_199), "2024-02-29");
        assert_eq!(utc_day(1_797_984_000), "2026-12-23");
    }

    #[test]
    fn scope_id_distinguishes_guild_and_dm() {
        assert_eq!(scope_id(Some(42), 99), "guild:42");
        assert_eq!(scope_id(None, 99), "dm:99");
    }

    #[test]
    fn compose_system_prompt_handles_all_partial_and_empty() {
        assert_eq!(compose_system_prompt(None, None, None, None), None);
        assert_eq!(
            compose_system_prompt(Some("  "), Some(""), Some("alice"), Some("   ")),
            None
        );

        let partial = compose_system_prompt(
            Some("Be helpful."),
            None,
            Some("alice"),
            Some("Prefers Rust."),
        )
        .expect("partial prompt");
        assert!(partial.contains("Be helpful."));
        assert!(partial.contains("User profile (alice):\nPrefers Rust."));
        assert!(!partial.contains("Persistent conversation memory:"));

        let full = compose_system_prompt(
            Some("Base."),
            Some("Casual server."),
            Some("bob"),
            Some("Speaks Vietnamese."),
        )
        .expect("full prompt");
        assert_eq!(
            full,
            "Base.\n\nPersistent conversation memory:\nCasual server.\n\nUser profile (bob):\nSpeaks Vietnamese."
        );
    }

    #[test]
    fn format_transcript_keeps_most_recent_lines_within_max_chars() {
        let logs = vec![
            ChatLogEntry {
                username: "alice".to_string(),
                role: "user".to_string(),
                content: "oldest message here".to_string(),
                day: "2026-12-20".to_string(),
            },
            ChatLogEntry {
                username: "bob".to_string(),
                role: "user".to_string(),
                content: "xin chào".to_string(),
                day: "2026-12-21".to_string(),
            },
            ChatLogEntry {
                username: "carol".to_string(),
                role: "user".to_string(),
                content: "hi 🦀".to_string(),
                day: "2026-12-22".to_string(),
            },
        ];

        let line2 = "[2026-12-21] bob: xin chào";
        let line3 = "[2026-12-22] carol: hi 🦀";
        let budget = line2.chars().count() + 1 + line3.chars().count();
        let formatted = format_transcript_for_summary(&logs, budget);
        assert_eq!(formatted, format!("{line2}\n{line3}"));

        let tiny = format_transcript_for_summary(&logs, 18);
        assert_eq!(tiny.chars().count(), 18);
        assert!(tiny.starts_with("[2026-12-22] carol"));
    }

    #[test]
    fn clamp_prompt_respects_utf8_boundaries() {
        assert_eq!(clamp_prompt("  hello  ", 10), "hello");
        assert_eq!(clamp_prompt("🦀🔥✨🎉", 2), "🦀🔥");
        assert_eq!(clamp_prompt("xin chào", 5), "xin c");
        assert_eq!(clamp_prompt("anything", 0), "");
    }
}
