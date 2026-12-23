use std::fmt;
use std::path::Path;

use serde::Deserialize;
use sqlx::postgres::PgPoolOptions;
use sqlx::sqlite::{SqliteConnectOptions, SqlitePoolOptions};
use sqlx::{PgPool, Row, SqlitePool};

use crate::ai::{ChatMessage, Role};

pub const DEFAULT_SQLITE_PATH: &str = "data/bong.db";
pub const DEFAULT_RETENTION_DAYS: u32 = 7;

fn default_retention_days() -> u32 {
    DEFAULT_RETENTION_DAYS
}

#[derive(Debug, Clone, Deserialize)]
pub struct MemoryConfig {
    pub sqlite_path: Option<String>,
    pub database_url: Option<String>,
    #[serde(default = "default_retention_days")]
    pub retention_days: u32,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            sqlite_path: Some(DEFAULT_SQLITE_PATH.to_string()),
            database_url: None,
            retention_days: DEFAULT_RETENTION_DAYS,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatLogEntry {
    pub username: String,
    pub role: String,
    pub content: String,
    pub day: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopeMemory {
    pub scope_id: String,
    pub persistent_prompt: String,
    pub updated_day: String,
}

#[derive(Debug)]
pub enum MemoryError {
    Db(sqlx::Error),
    Io(std::io::Error),
}

impl fmt::Display for MemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Db(err) => write!(f, "Database error: {err}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
        }
    }
}

impl std::error::Error for MemoryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Db(err) => Some(err),
            Self::Io(err) => Some(err),
        }
    }
}

impl From<sqlx::Error> for MemoryError {
    fn from(err: sqlx::Error) -> Self {
        Self::Db(err)
    }
}

impl From<std::io::Error> for MemoryError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

enum StoreBackend {
    Sqlite(SqlitePool),
    Postgres(PgPool),
}

pub struct MemoryStore {
    backend: StoreBackend,
    retention_days: u32,
}

impl MemoryStore {
    pub async fn open(config: &MemoryConfig) -> Result<Self, MemoryError> {
        let database_url = config
            .database_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let backend = if let Some(url) = database_url
            && (url.starts_with("postgres://") || url.starts_with("postgresql://"))
        {
            let pool = PgPoolOptions::new().max_connections(2).connect(url).await?;
            init_postgres_schema(&pool).await?;
            StoreBackend::Postgres(pool)
        } else {
            let path_str = config
                .sqlite_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(DEFAULT_SQLITE_PATH);
            let path = Path::new(path_str);
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let opts = SqliteConnectOptions::new()
                .filename(path)
                .create_if_missing(true)
                .pragma("cache_size", "-1000")
                .pragma("mmap_size", "0");
            let pool = SqlitePoolOptions::new()
                .max_connections(1)
                .connect_with(opts)
                .await?;
            init_sqlite_schema(&pool).await?;
            StoreBackend::Sqlite(pool)
        };

        Ok(Self {
            backend,
            retention_days: config.retention_days,
        })
    }

    #[cfg(test)]
    pub async fn open_in_memory() -> Result<Self, MemoryError> {
        use std::str::FromStr;
        let opts = SqliteConnectOptions::from_str("sqlite::memory:")?;
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect_with(opts)
            .await?;
        init_sqlite_schema(&pool).await?;
        Ok(Self {
            backend: StoreBackend::Sqlite(pool),
            retention_days: DEFAULT_RETENTION_DAYS,
        })
    }

    pub fn backend_name(&self) -> &'static str {
        match self.backend {
            StoreBackend::Sqlite(_) => "SQLite",
            StoreBackend::Postgres(_) => "Postgres",
        }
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
        match &self.backend {
            StoreBackend::Sqlite(pool) => {
                sqlx::query(
                    "INSERT INTO chat_logs (scope_id, channel_id, user_id, username, role, content, day, created_at) \
                     VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                )
                .bind(scope_id)
                .bind(channel_id)
                .bind(user_id)
                .bind(username)
                .bind(role)
                .bind(content)
                .bind(day)
                .bind(created_at)
                .execute(pool)
                .await?;
            }
            StoreBackend::Postgres(pool) => {
                sqlx::query(
                    "INSERT INTO chat_logs (scope_id, channel_id, user_id, username, role, content, day, created_at) \
                     VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
                )
                .bind(scope_id)
                .bind(channel_id)
                .bind(user_id)
                .bind(username)
                .bind(role)
                .bind(content)
                .bind(day)
                .bind(created_at)
                .execute(pool)
                .await?;
            }
        }
        Ok(())
    }

    pub async fn get_recent_logs(
        &self,
        scope_id: &str,
        before_day: Option<&str>,
        limit: i64,
    ) -> Result<Vec<ChatLogEntry>, MemoryError> {
        let limit = limit.max(0);
        let mut entries = match &self.backend {
            StoreBackend::Sqlite(pool) => {
                let rows = match before_day {
                    Some(day) => {
                        sqlx::query(
                            "SELECT username, role, content, day \
                             FROM chat_logs \
                             WHERE scope_id = ? AND day < ? \
                             ORDER BY id DESC LIMIT ?",
                        )
                        .bind(scope_id)
                        .bind(day)
                        .bind(limit)
                        .fetch_all(pool)
                        .await?
                    }
                    None => {
                        sqlx::query(
                            "SELECT username, role, content, day \
                             FROM chat_logs \
                             WHERE scope_id = ? \
                             ORDER BY id DESC LIMIT ?",
                        )
                        .bind(scope_id)
                        .bind(limit)
                        .fetch_all(pool)
                        .await?
                    }
                };
                rows.into_iter()
                    .map(|row| {
                        Ok(ChatLogEntry {
                            username: row.try_get("username")?,
                            role: row.try_get("role")?,
                            content: row.try_get("content")?,
                            day: row.try_get("day")?,
                        })
                    })
                    .collect::<Result<Vec<_>, sqlx::Error>>()?
            }
            StoreBackend::Postgres(pool) => {
                let rows = match before_day {
                    Some(day) => {
                        sqlx::query(
                            "SELECT username, role, content, day \
                             FROM chat_logs \
                             WHERE scope_id = $1 AND day < $2 \
                             ORDER BY id DESC LIMIT $3",
                        )
                        .bind(scope_id)
                        .bind(day)
                        .bind(limit)
                        .fetch_all(pool)
                        .await?
                    }
                    None => {
                        sqlx::query(
                            "SELECT username, role, content, day \
                             FROM chat_logs \
                             WHERE scope_id = $1 \
                             ORDER BY id DESC LIMIT $2",
                        )
                        .bind(scope_id)
                        .bind(limit)
                        .fetch_all(pool)
                        .await?
                    }
                };
                rows.into_iter()
                    .map(|row| {
                        Ok(ChatLogEntry {
                            username: row.try_get("username")?,
                            role: row.try_get("role")?,
                            content: row.try_get("content")?,
                            day: row.try_get("day")?,
                        })
                    })
                    .collect::<Result<Vec<_>, sqlx::Error>>()?
            }
        };
        entries.reverse();
        Ok(entries)
    }

    pub async fn get_scope_prompt(&self, scope_id: &str) -> Result<Option<ScopeMemory>, MemoryError> {
        match &self.backend {
            StoreBackend::Sqlite(pool) => {
                let row = sqlx::query(
                    "SELECT scope_id, persistent_prompt, updated_day \
                     FROM scope_prompts WHERE scope_id = ?",
                )
                .bind(scope_id)
                .fetch_optional(pool)
                .await?;
                match row {
                    Some(r) => Ok(Some(ScopeMemory {
                        scope_id: r.try_get("scope_id")?,
                        persistent_prompt: r.try_get("persistent_prompt")?,
                        updated_day: r.try_get("updated_day")?,
                    })),
                    None => Ok(None),
                }
            }
            StoreBackend::Postgres(pool) => {
                let row = sqlx::query(
                    "SELECT scope_id, persistent_prompt, updated_day \
                     FROM scope_prompts WHERE scope_id = $1",
                )
                .bind(scope_id)
                .fetch_optional(pool)
                .await?;
                match row {
                    Some(r) => Ok(Some(ScopeMemory {
                        scope_id: r.try_get("scope_id")?,
                        persistent_prompt: r.try_get("persistent_prompt")?,
                        updated_day: r.try_get("updated_day")?,
                    })),
                    None => Ok(None),
                }
            }
        }
    }

    pub async fn set_scope_prompt(
        &self,
        scope_id: &str,
        prompt: &str,
        updated_day: &str,
    ) -> Result<(), MemoryError> {
        match &self.backend {
            StoreBackend::Sqlite(pool) => {
                sqlx::query(
                    "INSERT INTO scope_prompts (scope_id, persistent_prompt, updated_day) \
                     VALUES (?, ?, ?) \
                     ON CONFLICT(scope_id) DO UPDATE SET \
                     persistent_prompt = excluded.persistent_prompt, \
                     updated_day = excluded.updated_day",
                )
                .bind(scope_id)
                .bind(prompt)
                .bind(updated_day)
                .execute(pool)
                .await?;
            }
            StoreBackend::Postgres(pool) => {
                sqlx::query(
                    "INSERT INTO scope_prompts (scope_id, persistent_prompt, updated_day) \
                     VALUES ($1, $2, $3) \
                     ON CONFLICT(scope_id) DO UPDATE SET \
                     persistent_prompt = excluded.persistent_prompt, \
                     updated_day = excluded.updated_day",
                )
                .bind(scope_id)
                .bind(prompt)
                .bind(updated_day)
                .execute(pool)
                .await?;
            }
        }
        Ok(())
    }

    pub async fn get_user_prompt(&self, user_id: &str) -> Result<Option<String>, MemoryError> {
        match &self.backend {
            StoreBackend::Sqlite(pool) => {
                let row = sqlx::query("SELECT prompt FROM user_prompts WHERE user_id = ?")
                    .bind(user_id)
                    .fetch_optional(pool)
                    .await?;
                match row {
                    Some(r) => Ok(Some(r.try_get("prompt")?)),
                    None => Ok(None),
                }
            }
            StoreBackend::Postgres(pool) => {
                let row = sqlx::query("SELECT prompt FROM user_prompts WHERE user_id = $1")
                    .bind(user_id)
                    .fetch_optional(pool)
                    .await?;
                match row {
                    Some(r) => Ok(Some(r.try_get("prompt")?)),
                    None => Ok(None),
                }
            }
        }
    }

    pub async fn set_user_prompt(
        &self,
        user_id: &str,
        prompt: &str,
        updated_at: i64,
    ) -> Result<(), MemoryError> {
        match &self.backend {
            StoreBackend::Sqlite(pool) => {
                sqlx::query(
                    "INSERT INTO user_prompts (user_id, prompt, updated_at) \
                     VALUES (?, ?, ?) \
                     ON CONFLICT(user_id) DO UPDATE SET \
                     prompt = excluded.prompt, \
                     updated_at = excluded.updated_at",
                )
                .bind(user_id)
                .bind(prompt)
                .bind(updated_at)
                .execute(pool)
                .await?;
            }
            StoreBackend::Postgres(pool) => {
                sqlx::query(
                    "INSERT INTO user_prompts (user_id, prompt, updated_at) \
                     VALUES ($1, $2, $3) \
                     ON CONFLICT(user_id) DO UPDATE SET \
                     prompt = excluded.prompt, \
                     updated_at = excluded.updated_at",
                )
                .bind(user_id)
                .bind(prompt)
                .bind(updated_at)
                .execute(pool)
                .await?;
            }
        }
        Ok(())
    }

    pub async fn clear_user_prompt(&self, user_id: &str) -> Result<(), MemoryError> {
        match &self.backend {
            StoreBackend::Sqlite(pool) => {
                sqlx::query("DELETE FROM user_prompts WHERE user_id = ?")
                    .bind(user_id)
                    .execute(pool)
                    .await?;
            }
            StoreBackend::Postgres(pool) => {
                sqlx::query("DELETE FROM user_prompts WHERE user_id = $1")
                    .bind(user_id)
                    .execute(pool)
                    .await?;
            }
        }
        Ok(())
    }

    pub async fn prune_old_logs(&self, cutoff_day: &str) -> Result<u64, MemoryError> {
        let deleted = match &self.backend {
            StoreBackend::Sqlite(pool) => {
                sqlx::query("DELETE FROM chat_logs WHERE day < ?")
                    .bind(cutoff_day)
                    .execute(pool)
                    .await?
                    .rows_affected()
            }
            StoreBackend::Postgres(pool) => {
                sqlx::query("DELETE FROM chat_logs WHERE day < $1")
                    .bind(cutoff_day)
                    .execute(pool)
                    .await?
                    .rows_affected()
            }
        };
        Ok(deleted)
    }
}

async fn init_sqlite_schema(pool: &SqlitePool) -> Result<(), sqlx::Error> {
    sqlx::query(
        "CREATE TABLE IF NOT EXISTS chat_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scope_id TEXT NOT NULL,
            channel_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            username TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            day TEXT NOT NULL,
            created_at BIGINT NOT NULL
        )",
    )
    .execute(pool)
    .await?;

    sqlx::query(
        "CREATE INDEX IF NOT EXISTS idx_chat_logs_scope_day
         ON chat_logs (scope_id, day, id)",
    )
    .execute(pool)
    .await?;

    sqlx::query(
        "CREATE TABLE IF NOT EXISTS scope_prompts (
            scope_id TEXT PRIMARY KEY,
            persistent_prompt TEXT NOT NULL,
            updated_day TEXT NOT NULL
        )",
    )
    .execute(pool)
    .await?;

    sqlx::query(
        "CREATE TABLE IF NOT EXISTS user_prompts (
            user_id TEXT PRIMARY KEY,
            prompt TEXT NOT NULL,
            updated_at BIGINT NOT NULL
        )",
    )
    .execute(pool)
    .await?;

    Ok(())
}

async fn init_postgres_schema(pool: &PgPool) -> Result<(), sqlx::Error> {
    sqlx::query(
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
    )
    .execute(pool)
    .await?;

    sqlx::query(
        "CREATE INDEX IF NOT EXISTS idx_chat_logs_scope_day
         ON chat_logs (scope_id, day, id)",
    )
    .execute(pool)
    .await?;

    sqlx::query(
        "CREATE TABLE IF NOT EXISTS scope_prompts (
            scope_id TEXT PRIMARY KEY,
            persistent_prompt TEXT NOT NULL,
            updated_day TEXT NOT NULL
        )",
    )
    .execute(pool)
    .await?;

    sqlx::query(
        "CREATE TABLE IF NOT EXISTS user_prompts (
            user_id TEXT PRIMARY KEY,
            prompt TEXT NOT NULL,
            updated_at BIGINT NOT NULL
        )",
    )
    .execute(pool)
    .await?;

    Ok(())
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

    #[tokio::test]
    async fn sqlite_in_memory_roundtrip() {
        let store = MemoryStore::open_in_memory().await.expect("open in memory");
        assert_eq!(store.backend_name(), "SQLite");

        store
            .log_message("guild:1", "ch:1", "u1", "alice", "user", "day1", "2026-12-20", 100)
            .await
            .expect("log 1");
        store
            .log_message("guild:1", "ch:1", "u2", "bob", "user", "day2", "2026-12-22", 200)
            .await
            .expect("log 2");
        store
            .log_message("guild:1", "ch:1", "bot", "assistant", "assistant", "today", "2026-12-23", 300)
            .await
            .expect("log 3");
        store
            .log_message("guild:2", "ch:2", "u3", "eve", "user", "other", "2026-12-22", 250)
            .await
            .expect("log other scope");

        let before_today = store
            .get_recent_logs("guild:1", Some("2026-12-23"), 10)
            .await
            .expect("logs before today");
        assert_eq!(before_today.len(), 2);
        assert_eq!(before_today[0].content, "day1");
        assert_eq!(before_today[1].content, "day2");

        let all_recent = store
            .get_recent_logs("guild:1", None, 2)
            .await
            .expect("recent 2");
        assert_eq!(all_recent.len(), 2);
        assert_eq!(all_recent[0].content, "day2");
        assert_eq!(all_recent[1].content, "today");

        let pruned = store
            .prune_old_logs("2026-12-22")
            .await
            .expect("prune old logs");
        assert_eq!(pruned, 1);
        let remaining = store
            .get_recent_logs("guild:1", None, 10)
            .await
            .expect("remaining logs");
        assert_eq!(remaining.len(), 2);
        assert_eq!(remaining[0].content, "day2");

        assert_eq!(store.get_scope_prompt("guild:1").await.expect("none"), None);
        store
            .set_scope_prompt("guild:1", "First summary", "2026-12-22")
            .await
            .expect("insert scope prompt");
        let mem = store
            .get_scope_prompt("guild:1")
            .await
            .expect("get scope prompt")
            .expect("exists");
        assert_eq!(mem.persistent_prompt, "First summary");
        assert_eq!(mem.updated_day, "2026-12-22");

        store
            .set_scope_prompt("guild:1", "Updated summary", "2026-12-23")
            .await
            .expect("upsert scope prompt");
        let mem2 = store
            .get_scope_prompt("guild:1")
            .await
            .expect("get updated")
            .expect("exists");
        assert_eq!(mem2.persistent_prompt, "Updated summary");
        assert_eq!(mem2.updated_day, "2026-12-23");

        assert_eq!(store.get_user_prompt("u1").await.expect("none"), None);
        store
            .set_user_prompt("u1", "Short answers", 100)
            .await
            .expect("insert user prompt");
        assert_eq!(
            store.get_user_prompt("u1").await.expect("get"),
            Some("Short answers".to_string())
        );
        store
            .set_user_prompt("u1", "Detailed Rust answers", 200)
            .await
            .expect("upsert user prompt");
        assert_eq!(
            store.get_user_prompt("u1").await.expect("get updated"),
            Some("Detailed Rust answers".to_string())
        );
        store
            .clear_user_prompt("u1")
            .await
            .expect("clear user prompt");
        assert_eq!(store.get_user_prompt("u1").await.expect("cleared"), None);
    }
}
