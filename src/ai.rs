use std::fmt;
use std::time::Duration;

use serde::{Deserialize, Serialize};

fn default_max_history() -> usize {
    20
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageUrl {
    pub url: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrl },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    pub content: MessageContent,
}

impl ChatMessage {
    pub fn text(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: MessageContent::Text(content.into()),
        }
    }

    pub fn user_with_images(text: &str, image_urls: &[String]) -> Self {
        if image_urls.is_empty() {
            return Self::text(Role::User, text);
        }

        let prompt_text = if text.trim().is_empty() {
            "What is in this image?"
        } else {
            text
        };

        let mut parts = Vec::with_capacity(1 + image_urls.len());
        parts.push(ContentPart::Text {
            text: prompt_text.to_string(),
        });
        for url in image_urls {
            parts.push(ContentPart::ImageUrl {
                image_url: ImageUrl { url: url.clone() },
            });
        }

        Self {
            role: Role::User,
            content: MessageContent::Parts(parts),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct AiConfig {
    pub base_url: String,
    pub api_key: Option<String>,
    pub model: String,
    pub vision_model: Option<String>,
    pub system_prompt: Option<String>,
    #[serde(default = "default_max_history")]
    pub max_history: usize,
    pub reasoning_effort: Option<String>,
    pub max_tokens: Option<u32>,
}

#[derive(Debug)]
pub enum AiError {
    Http(reqwest::Error),
    Api { status: u16, body: String },
    EmptyResponse,
}

impl fmt::Display for AiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Http(err) => write!(f, "HTTP request error: {err}"),
            Self::Api { status, body } => write!(f, "API returned status {status}: {body}"),
            Self::EmptyResponse => write!(f, "API returned no assistant message content"),
        }
    }
}

impl std::error::Error for AiError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Http(err) => Some(err),
            Self::Api { .. } | Self::EmptyResponse => None,
        }
    }
}

impl From<reqwest::Error> for AiError {
    fn from(err: reqwest::Error) -> Self {
        Self::Http(err)
    }
}

#[derive(Serialize)]
struct ChatCompletionRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
}

#[derive(Deserialize)]
struct ChatCompletionResponse {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: ChoiceMessage,
}

#[derive(Deserialize)]
struct ChoiceMessage {
    content: Option<String>,
}

pub struct AiClient {
    client: reqwest::Client,
    endpoint: String,
    api_key: Option<String>,
    model: String,
    vision_model: Option<String>,
    reasoning_effort: Option<String>,
    max_tokens: Option<u32>,
}

impl AiClient {
    pub fn new(config: &AiConfig, client: reqwest::Client) -> Self {
        let base = config.base_url.trim_end_matches('/');
        let endpoint = format!("{base}/chat/completions");
        let api_key = config
            .api_key
            .as_deref()
            .map(str::trim)
            .filter(|key| !key.is_empty())
            .map(ToOwned::to_owned);
        let vision_model = config
            .vision_model
            .as_deref()
            .map(str::trim)
            .filter(|model| !model.is_empty())
            .map(ToOwned::to_owned);
        let reasoning_effort = config
            .reasoning_effort
            .as_deref()
            .map(str::trim)
            .filter(|effort| !effort.is_empty())
            .map(ToOwned::to_owned);

        Self {
            client,
            endpoint,
            api_key,
            model: config.model.clone(),
            vision_model,
            reasoning_effort,
            max_tokens: config.max_tokens,
        }
    }

    fn select_model(&self, messages: &[ChatMessage]) -> &str {
        let has_multimodal = messages
            .iter()
            .any(|msg| matches!(msg.content, MessageContent::Parts(_)));
        if has_multimodal && let Some(vision_model) = &self.vision_model {
            return vision_model;
        }
        &self.model
    }

    pub async fn chat(&self, messages: &[ChatMessage]) -> Result<String, AiError> {
        let payload = ChatCompletionRequest {
            model: self.select_model(messages),
            messages,
            reasoning_effort: self.reasoning_effort.as_deref(),
            max_tokens: self.max_tokens,
        };

        let mut request = self
            .client
            .post(&self.endpoint)
            .timeout(Duration::from_secs(120))
            .json(&payload);
        if let Some(key) = &self.api_key {
            request = request.bearer_auth(key);
        }

        let response = request.send().await?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(AiError::Api {
                status: status.as_u16(),
                body,
            });
        }

        let parsed: ChatCompletionResponse = response.json().await?;
        let content = parsed
            .choices
            .into_iter()
            .next()
            .and_then(|choice| choice.message.content)
            .map(|text| strip_citation_stamps(&text))
            .filter(|text| !text.trim().is_empty())
            .ok_or(AiError::EmptyResponse)?;

        Ok(content)
    }
}

pub fn build_prompt_messages(
    system_prompt: Option<&str>,
    history: &[ChatMessage],
    user_message: ChatMessage,
) -> Vec<ChatMessage> {
    let mut messages = Vec::with_capacity(history.len() + 2);
    if let Some(prompt) = system_prompt.map(str::trim).filter(|s| !s.is_empty()) {
        messages.push(ChatMessage::text(Role::System, prompt));
    }
    messages.extend(history.iter().cloned());
    messages.push(user_message);
    messages
}

pub fn strip_bot_mention(content: &str, bot_id: u64) -> String {
    let direct = format!("<@{bot_id}>");
    let nickname = format!("<@!{bot_id}>");
    content
        .replace(&direct, "")
        .replace(&nickname, "")
        .trim()
        .to_string()
}

pub fn strip_citation_stamps(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;

    while let Some(start) = rest.find('【') {
        let after_open = &rest[start + '【'.len_utf8()..];
        let Some(end) = after_open.find('】') else {
            out.push_str(rest);
            return out;
        };
        let inner = &after_open[..end];
        if inner.contains('†') {
            out.push_str(&rest[..start]);
            rest = &after_open[end + '】'.len_utf8()..];

            if out.ends_with(' ')
                && rest.chars().next().is_none_or(|c| {
                    matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | ' ' | '\n' | '\r')
                })
            {
                out.pop();
            }
        } else {
            let keep_end = start + '【'.len_utf8() + end + '】'.len_utf8();
            out.push_str(&rest[..keep_end]);
            rest = &rest[keep_end..];
        }
    }

    out.push_str(rest);
    out.trim_end().to_string()
}

pub fn split_discord_message(text: &str, max_len: usize) -> Vec<String> {
    if text.is_empty() || max_len == 0 {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    let mut remaining = text;

    while !remaining.is_empty() {
        let Some((limit_byte, _)) = remaining.char_indices().nth(max_len) else {
            chunks.push(remaining.to_string());
            break;
        };

        let window = &remaining[..limit_byte];
        if let Some(pos) = window
            .rfind('\n')
            .filter(|&i| i > 0)
            .or_else(|| window.rfind(' ').filter(|&i| i > 0))
        {
            chunks.push(remaining[..pos].to_string());
            remaining = &remaining[pos + 1..];
        } else {
            chunks.push(remaining[..limit_byte].to_string());
            remaining = &remaining[limit_byte..];
        }
    }

    chunks
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn ai_config_toml_deserializes_with_defaults() {
        let raw = r#"
            base_url = "http://localhost:11434/v1"
            model = "llama3.2"
        "#;
        let cfg: AiConfig = toml::from_str(raw).expect("valid config");
        assert_eq!(cfg.base_url, "http://localhost:11434/v1");
        assert_eq!(cfg.model, "llama3.2");
        assert_eq!(cfg.vision_model, None);
        assert_eq!(cfg.api_key, None);
        assert_eq!(cfg.system_prompt, None);
        assert_eq!(cfg.max_history, 20);
        assert_eq!(cfg.reasoning_effort, None);
        assert_eq!(cfg.max_tokens, None);
    }

    #[test]
    fn ai_config_toml_deserializes_with_all_fields() {
        let raw = r#"
            base_url = "https://api.openai.com/v1/"
            api_key = "sk-test"
            model = "gpt-4o-mini"
            vision_model = "gpt-4o"
            system_prompt = "Be concise."
            max_history = 12
            reasoning_effort = "none"
            max_tokens = 256
        "#;
        let cfg: AiConfig = toml::from_str(raw).expect("valid config");
        assert_eq!(cfg.base_url, "https://api.openai.com/v1/");
        assert_eq!(cfg.api_key.as_deref(), Some("sk-test"));
        assert_eq!(cfg.model, "gpt-4o-mini");
        assert_eq!(cfg.vision_model.as_deref(), Some("gpt-4o"));
        assert_eq!(cfg.system_prompt.as_deref(), Some("Be concise."));
        assert_eq!(cfg.max_history, 12);
        assert_eq!(cfg.reasoning_effort.as_deref(), Some("none"));
        assert_eq!(cfg.max_tokens, Some(256));
    }

    #[test]
    fn strip_bot_mention_removes_both_mention_formats() {
        assert_eq!(strip_bot_mention("<@12345> hello", 12345), "hello");
        assert_eq!(strip_bot_mention("  <@!12345>  hi there  ", 12345), "hi there");
        assert_eq!(strip_bot_mention("<@12345>", 12345), "");
    }

    #[test]
    fn strip_citation_stamps_removes_only_dagger_markers() {
        assert_eq!(
            strip_citation_stamps("Donald Trump【1†L1-L4】."),
            "Donald Trump."
        );
        assert_eq!(
            strip_citation_stamps("Donald Trump 【3†URL】."),
            "Donald Trump."
        );
        assert_eq!(
            strip_citation_stamps("foo 【1†L1-L4】 bar"),
            "foo bar"
        );
        assert_eq!(
            strip_citation_stamps("One 【1†L1-L2】 【2†L3-L4】.\nTwo 【3†URL】\nThree"),
            "One.\nTwo\nThree"
        );
        assert_eq!(
            strip_citation_stamps("Keep 【notes】 here."),
            "Keep 【notes】 here."
        );
        assert_eq!(
            strip_citation_stamps("Unclosed 【1†L1"),
            "Unclosed 【1†L1"
        );
    }

    #[test]
    fn build_prompt_messages_orders_system_history_and_user() {
        let history = vec![
            ChatMessage::text(Role::User, "prev q"),
            ChatMessage::text(Role::Assistant, "prev a"),
        ];

        let with_sys = build_prompt_messages(
            Some("You are helpful."),
            &history,
            ChatMessage::text(Role::User, "next q"),
        );
        assert_eq!(with_sys.len(), 4);
        assert_eq!(with_sys[0].role, Role::System);
        assert_eq!(
            with_sys[0].content,
            MessageContent::Text("You are helpful.".to_string())
        );
        assert_eq!(
            with_sys[1].content,
            MessageContent::Text("prev q".to_string())
        );
        assert_eq!(
            with_sys[2].content,
            MessageContent::Text("prev a".to_string())
        );
        assert_eq!(with_sys[3].role, Role::User);
        assert_eq!(
            with_sys[3].content,
            MessageContent::Text("next q".to_string())
        );

        let without_sys = build_prompt_messages(
            None,
            &history,
            ChatMessage::text(Role::User, "next q"),
        );
        assert_eq!(without_sys.len(), 3);
        assert_eq!(without_sys[0].role, Role::User);
    }

    #[test]
    fn user_with_images_serializes_text_and_multimodal_json() {
        let text_only = ChatMessage::user_with_images("just text", &[]);
        assert_eq!(
            serde_json::to_value(&text_only).expect("serialize text_only"),
            serde_json::json!({
                "role": "user",
                "content": "just text",
            })
        );

        let with_images = ChatMessage::user_with_images(
            "What is this?",
            &[
                "https://cdn.example.com/a.png".to_string(),
                "https://cdn.example.com/b.jpg".to_string(),
            ],
        );
        assert_eq!(
            serde_json::to_value(&with_images).expect("serialize with_images"),
            serde_json::json!({
                "role": "user",
                "content": [
                    { "type": "text", "text": "What is this?" },
                    { "type": "image_url", "image_url": { "url": "https://cdn.example.com/a.png" } },
                    { "type": "image_url", "image_url": { "url": "https://cdn.example.com/b.jpg" } },
                ]
            })
        );

        let image_only =
            ChatMessage::user_with_images("   ", &["https://cdn.example.com/c.webp".to_string()]);
        assert_eq!(
            serde_json::to_value(&image_only).expect("serialize image_only"),
            serde_json::json!({
                "role": "user",
                "content": [
                    { "type": "text", "text": "What is in this image?" },
                    { "type": "image_url", "image_url": { "url": "https://cdn.example.com/c.webp" } },
                ]
            })
        );
    }

    #[test]
    fn split_discord_message_handles_long_and_multibyte_text() {
        let long_text = format!("{} {}", "a".repeat(1500), "b".repeat(1000));
        let chunks = split_discord_message(&long_text, 2000);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0], "a".repeat(1500));
        assert_eq!(chunks[1], "b".repeat(1000));

        let emoji_text = "🦀".repeat(2500);
        let emoji_chunks = split_discord_message(&emoji_text, 2000);
        assert_eq!(emoji_chunks.len(), 2);
        assert_eq!(emoji_chunks[0].chars().count(), 2000);
        assert_eq!(emoji_chunks[1].chars().count(), 500);
    }

    #[derive(Deserialize)]
    struct CapturedRequest {
        model: String,
        messages: Vec<ChatMessage>,
        reasoning_effort: Option<String>,
        max_tokens: Option<u32>,
    }

    async fn spawn_mock_server(
        status_line: &'static str,
        response_body: &'static str,
    ) -> (
        String,
        tokio::task::JoinHandle<(String, String)>,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind localhost");
        let addr = listener.local_addr().expect("local addr");
        let url = format!("http://{addr}/v1/");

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
    async fn chat_sends_valid_json_and_omits_auth_when_no_api_key() {
        let (base_url, server) = spawn_mock_server(
            "HTTP/1.1 200 OK",
            r#"{"choices":[{"message":{"content":"Hello from local!【1†L1-L4】"}}]}"#,
        )
        .await;

        let client = AiClient::new(
            &AiConfig {
                base_url,
                api_key: None,
                model: "llama3.2".to_string(),
                vision_model: Some("vision-llama".to_string()),
                system_prompt: None,
                max_history: 20,
                reasoning_effort: None,
                max_tokens: None,
            },
            reqwest::Client::new(),
        );

        let messages = vec![ChatMessage::text(Role::User, "Hi")];
        let reply = client.chat(&messages).await.expect("chat succeeds");
        assert_eq!(reply, "Hello from local!");

        let (headers, body) = server.await.expect("server task");
        let headers_lower = headers.to_ascii_lowercase();
        assert!(headers_lower.starts_with("post /v1/chat/completions "));
        assert!(!headers_lower.contains("authorization:"));
        assert!(!body.contains("reasoning_effort"));
        assert!(!body.contains("max_tokens"));

        let captured: CapturedRequest = serde_json::from_str(&body).expect("valid JSON body");
        assert_eq!(captured.model, "llama3.2");
        assert_eq!(captured.messages, messages);
        assert_eq!(captured.reasoning_effort, None);
        assert_eq!(captured.max_tokens, None);
    }

    #[tokio::test]
    async fn chat_switches_to_vision_model_when_images_present() {
        let (base_url, server) = spawn_mock_server(
            "HTTP/1.1 200 OK",
            r#"{"choices":[{"message":{"content":"I see a cat."}}]}"#,
        )
        .await;

        let client = AiClient::new(
            &AiConfig {
                base_url,
                api_key: Some("secret-key".to_string()),
                model: "openai/gpt-oss-120b".to_string(),
                vision_model: Some("qwen/qwen3.8-27b".to_string()),
                system_prompt: None,
                max_history: 20,
                reasoning_effort: Some("low".to_string()),
                max_tokens: Some(1024),
            },
            reqwest::Client::new(),
        );

        let messages = vec![ChatMessage::user_with_images(
            "Describe this",
            &["https://cdn.example.com/cat.png".to_string()],
        )];
        let reply = client.chat(&messages).await.expect("chat succeeds");
        assert_eq!(reply, "I see a cat.");

        let (_, body) = server.await.expect("server task");
        let captured: CapturedRequest = serde_json::from_str(&body).expect("valid JSON body");
        assert_eq!(captured.model, "qwen/qwen3.8-27b");
    }

    #[tokio::test]
    async fn chat_includes_bearer_auth_when_api_key_present() {
        let (base_url, server) = spawn_mock_server(
            "HTTP/1.1 200 OK",
            r#"{"choices":[{"message":{"content":"Hello from provider!"}}]}"#,
        )
        .await;

        let client = AiClient::new(
            &AiConfig {
                base_url,
                api_key: Some("secret-key".to_string()),
                model: "gpt-4o-mini".to_string(),
                vision_model: None,
                system_prompt: None,
                max_history: 20,
                reasoning_effort: Some("none".to_string()),
                max_tokens: Some(256),
            },
            reqwest::Client::new(),
        );

        let messages = vec![ChatMessage::text(Role::User, "Hi")];
        let reply = client.chat(&messages).await.expect("chat succeeds");
        assert_eq!(reply, "Hello from provider!");

        let (headers, body) = server.await.expect("server task");
        let has_auth = headers
            .lines()
            .any(|line| line.eq_ignore_ascii_case("authorization: bearer secret-key"));
        assert!(has_auth, "expected Authorization: Bearer secret-key in {headers}");

        let captured: CapturedRequest = serde_json::from_str(&body).expect("valid JSON body");
        assert_eq!(captured.reasoning_effort.as_deref(), Some("none"));
        assert_eq!(captured.max_tokens, Some(256));
    }

    #[tokio::test]
    async fn chat_returns_error_on_non_2xx_status() {
        let (base_url, server) =
            spawn_mock_server("HTTP/1.1 401 Unauthorized", r#"{"error":"bad key"}"#).await;

        let client = AiClient::new(
            &AiConfig {
                base_url,
                api_key: Some("wrong".to_string()),
                model: "gpt-4o-mini".to_string(),
                vision_model: None,
                system_prompt: None,
                max_history: 20,
                reasoning_effort: None,
                max_tokens: None,
            },
            reqwest::Client::new(),
        );

        let err = client
            .chat(&[ChatMessage::text(Role::User, "Hi")])
            .await
            .expect_err("expected error on 401");

        match err {
            AiError::Api { status, body } => {
                assert_eq!(status, 401);
                assert!(body.contains("bad key"));
            }
            other => panic!("expected AiError::Api, got {other:?}"),
        }

        let _ = server.await;
    }
}
