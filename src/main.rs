mod ai;
mod cli;
mod memory;
mod search;
mod welcome;

use std::collections::{HashMap, HashSet, VecDeque};
use std::env;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

use serde::Deserialize;
use serenity::all::{ChannelId, GatewayIntents, Message, Ready, UserId};
use serenity::async_trait;
use serenity::prelude::*;
use tokio::sync::Mutex;

use ai::{
    AiClient, AiConfig, ChatMessage, Role, build_prompt_messages, split_discord_message,
    strip_bot_mention,
};
use memory::{DEFAULT_RETENTION_DAYS, MemoryConfig, MemoryStore};
use search::{SearchClient, SearchConfig, format_search_context};

#[derive(Deserialize)]
struct Secrets {
    discord_token: String,
    welcome_channel_id: Option<String>,
    ai: AiConfig,
    search: Option<SearchConfig>,
    memory: Option<MemoryConfig>,
}

fn non_empty_env<F>(get: &F, key: &str) -> Option<String>
where
    F: Fn(&str) -> Option<String>,
{
    get(key).map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

fn required_env<F>(get: &F, key: &str) -> Result<String, String>
where
    F: Fn(&str) -> Option<String>,
{
    non_empty_env(get, key).ok_or_else(|| format!("Missing required environment variable {key}"))
}

impl Secrets {
    fn from_env_lookup<F>(get: F) -> Result<Self, String>
    where
        F: Fn(&str) -> Option<String>,
    {
        let discord_token = required_env(&get, "DISCORD_TOKEN")?;
        let base_url = required_env(&get, "AI_BASE_URL")?;
        let model = required_env(&get, "AI_MODEL")?;

        let max_history = match non_empty_env(&get, "AI_MAX_HISTORY") {
            Some(raw) => raw
                .parse::<usize>()
                .map_err(|e| format!("Invalid AI_MAX_HISTORY '{raw}': {e}"))?,
            None => 20,
        };
        let max_tokens = match non_empty_env(&get, "AI_MAX_TOKENS") {
            Some(raw) => Some(
                raw.parse::<u32>()
                    .map_err(|e| format!("Invalid AI_MAX_TOKENS '{raw}': {e}"))?,
            ),
            None => None,
        };

        let search = match non_empty_env(&get, "SEARCH_API_KEY") {
            Some(api_key) => {
                let max_results = match non_empty_env(&get, "SEARCH_MAX_RESULTS") {
                    Some(raw) => raw
                        .parse::<usize>()
                        .map_err(|e| format!("Invalid SEARCH_MAX_RESULTS '{raw}': {e}"))?,
                    None => 5,
                };
                Some(SearchConfig {
                    api_key,
                    base_url: non_empty_env(&get, "SEARCH_BASE_URL"),
                    max_results,
                })
            }
            None => None,
        };

        let memory = match non_empty_env(&get, "DATABASE_URL") {
            Some(database_url) => {
                let retention_days = match non_empty_env(&get, "MEMORY_RETENTION_DAYS") {
                    Some(raw) => raw
                        .parse::<u32>()
                        .map_err(|e| format!("Invalid MEMORY_RETENTION_DAYS '{raw}': {e}"))?,
                    None => DEFAULT_RETENTION_DAYS,
                };
                Some(MemoryConfig {
                    database_url,
                    retention_days,
                })
            }
            None => None,
        };

        Ok(Self {
            discord_token,
            welcome_channel_id: non_empty_env(&get, "WELCOME_CHANNEL_ID"),
            ai: AiConfig {
                base_url,
                api_key: non_empty_env(&get, "AI_API_KEY"),
                model,
                vision_model: non_empty_env(&get, "AI_VISION_MODEL"),
                system_prompt: non_empty_env(&get, "AI_SYSTEM_PROMPT"),
                max_history,
                reasoning_effort: non_empty_env(&get, "AI_REASONING_EFFORT"),
                max_tokens,
            },
            search,
            memory,
        })
    }
}

fn load_secrets() -> Result<Secrets, String> {
    if Path::new("secrets.toml").exists() {
        let raw = fs::read_to_string("secrets.toml")
            .map_err(|e| format!("Failed to read secrets.toml: {e}"))?;
        return toml::from_str(&raw).map_err(|e| format!("Failed to parse secrets.toml: {e}"));
    }
    Secrets::from_env_lookup(|key| env::var(key).ok())
}

fn load_discord_token() -> Result<String, String> {
    if Path::new("secrets.toml").exists() {
        #[derive(Deserialize)]
        struct TokenOnly {
            discord_token: String,
        }
        let raw = fs::read_to_string("secrets.toml")
            .map_err(|e| format!("Failed to read secrets.toml: {e}"))?;
        let parsed: TokenOnly =
            toml::from_str(&raw).map_err(|e| format!("Failed to parse secrets.toml: {e}"))?;
        return Ok(parsed.discord_token);
    }
    required_env(&|key| env::var(key).ok(), "DISCORD_TOKEN")
}

fn parse_welcome_channel_id(raw: Option<&str>) -> Option<ChannelId> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() {
        return None;
    }
    let id: u64 = trimmed
        .parse()
        .unwrap_or_else(|err| panic!("Invalid welcome_channel_id '{trimmed}': {err}"));
    Some(ChannelId::new(id))
}

fn extract_image_urls(attachments: &[serenity::all::Attachment]) -> Vec<String> {
    const IMAGE_EXTENSIONS: [&str; 5] = [".png", ".jpg", ".jpeg", ".webp", ".gif"];

    attachments
        .iter()
        .filter(|attachment| {
            let is_image_mime = attachment
                .content_type
                .as_deref()
                .is_some_and(|ct| ct.to_ascii_lowercase().starts_with("image/"));
            let has_image_ext = {
                let lower = attachment.filename.to_ascii_lowercase();
                IMAGE_EXTENSIONS.iter().any(|ext| lower.ends_with(ext))
            };
            is_image_mime || has_image_ext
        })
        .map(|attachment| attachment.url.clone())
        .collect()
}

fn now_unix_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn strip_command<'a>(content: &'a str, cmd: &str) -> Option<&'a str> {
    let rest = content.strip_prefix(cmd)?;
    if rest.is_empty() || rest.starts_with(char::is_whitespace) {
        Some(rest.trim())
    } else {
        None
    }
}

struct ScopeUpdateGuard<'a> {
    set: &'a std::sync::Mutex<HashSet<String>>,
    scope_id: String,
}

impl Drop for ScopeUpdateGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.set.lock() {
            guard.remove(&self.scope_id);
        }
    }
}

struct Handler {
    ai: AiClient,
    search: Option<SearchClient>,
    memory: Option<MemoryStore>,
    welcome_channel_id: Option<ChannelId>,
    system_prompt: Option<String>,
    max_history: usize,
    bot_id: OnceLock<UserId>,
    conversations: Mutex<HashMap<ChannelId, VecDeque<ChatMessage>>>,
    updating_scopes: std::sync::Mutex<HashSet<String>>,
}

impl Handler {
    fn new(
        config: AiConfig,
        search_config: Option<SearchConfig>,
        memory: Option<MemoryStore>,
        welcome_channel_id: Option<ChannelId>,
        http: reqwest::Client,
    ) -> Self {
        let ai = AiClient::new(&config, http.clone());
        let search = search_config.as_ref().map(|cfg| SearchClient::new(cfg, http));
        Self {
            ai,
            search,
            memory,
            welcome_channel_id,
            system_prompt: config.system_prompt,
            max_history: config.max_history,
            bot_id: OnceLock::new(),
            conversations: Mutex::new(HashMap::new()),
            updating_scopes: std::sync::Mutex::new(HashSet::new()),
        }
    }

    fn try_acquire_scope_update(&self, scope_id: &str) -> Option<ScopeUpdateGuard<'_>> {
        let mut guard = self.updating_scopes.lock().ok()?;
        if guard.insert(scope_id.to_string()) {
            Some(ScopeUpdateGuard {
                set: &self.updating_scopes,
                scope_id: scope_id.to_string(),
            })
        } else {
            None
        }
    }

    async fn maybe_refresh_daily_prompt(
        &self,
        memory: &MemoryStore,
        scope_id: &str,
        force_today: bool,
    ) -> Result<Option<String>, String> {
        let now = now_unix_secs();
        let today = memory::utc_day(now);
        let existing = memory
            .get_scope_prompt(scope_id)
            .await
            .map_err(|e| e.to_string())?;

        if !force_today
            && let Some(ref mem) = existing
            && mem.updated_day == today
        {
            return Ok(Some(mem.persistent_prompt.clone()));
        }

        let Some(_guard) = self.try_acquire_scope_update(scope_id) else {
            return Ok(existing.map(|m| m.persistent_prompt));
        };

        let before_day = if force_today {
            None
        } else {
            Some(today.as_str())
        };
        let logs = memory
            .get_recent_logs(scope_id, before_day, 200)
            .await
            .map_err(|e| e.to_string())?;

        if logs.is_empty() {
            return Ok(if force_today {
                None
            } else {
                existing.map(|m| m.persistent_prompt)
            });
        }

        let transcript = memory::format_transcript_for_summary(&logs, 6000);
        let prev_prompt = existing.as_ref().map(|m| m.persistent_prompt.as_str());
        let summary_messages = memory::build_summary_messages(prev_prompt, &transcript);
        let raw_summary = self
            .ai
            .chat(&summary_messages)
            .await
            .map_err(|e| e.to_string())?;
        let updated = memory::clamp_prompt(&raw_summary, 800);
        if updated.is_empty() {
            return Ok(existing.map(|m| m.persistent_prompt));
        }

        memory
            .set_scope_prompt(scope_id, &updated, &today)
            .await
            .map_err(|e| e.to_string())?;

        let retention_secs = i64::from(memory.retention_days()).saturating_mul(86_400);
        let cutoff_day = memory::utc_day(now.saturating_sub(retention_secs));
        if let Err(err) = memory.prune_old_logs(&cutoff_day).await {
            eprintln!("Memory prune error: {err}");
        }

        Ok(Some(updated))
    }

    async fn build_effective_system_prompt(
        &self,
        scope_id: &str,
        msg: &Message,
    ) -> Option<String> {
        let Some(memory) = &self.memory else {
            return self.system_prompt.clone();
        };

        let daily_prompt = match self.maybe_refresh_daily_prompt(memory, scope_id, false).await {
            Ok(prompt) => prompt,
            Err(err) => {
                eprintln!("Daily memory refresh error ({scope_id}): {err}");
                memory
                    .get_scope_prompt(scope_id)
                    .await
                    .ok()
                    .flatten()
                    .map(|m| m.persistent_prompt)
            }
        };

        let user_id = msg.author.id.get().to_string();
        let user_prompt = match memory.get_user_prompt(&user_id).await {
            Ok(prompt) => prompt,
            Err(err) => {
                eprintln!("User prompt load error ({user_id}): {err}");
                None
            }
        };

        memory::compose_system_prompt(
            self.system_prompt.as_deref(),
            daily_prompt.as_deref(),
            Some(&msg.author.name),
            user_prompt.as_deref(),
        )
    }

    fn should_respond(&self, msg: &Message) -> bool {
        if msg.guild_id.is_none() {
            return true;
        }
        let Some(&bot_id) = self.bot_id.get() else {
            return false;
        };
        let mentioned = msg.mentions.iter().any(|user| user.id == bot_id);
        let replied_to_bot = msg
            .referenced_message
            .as_ref()
            .is_some_and(|referenced| referenced.author.id == bot_id);

        mentioned || replied_to_bot
    }

    async fn call_ai_and_reply(
        &self,
        ctx: &Context,
        channel_id: ChannelId,
        messages: &[ChatMessage],
    ) -> Option<String> {
        match self.ai.chat(messages).await {
            Ok(reply) => {
                send_reply(ctx, channel_id, &reply).await;
                Some(reply)
            }
            Err(err) => {
                eprintln!("AI error: {err}");
                send_reply(ctx, channel_id, "Sorry, I couldn't reach the AI backend.").await;
                None
            }
        }
    }
}

async fn send_reply(ctx: &Context, channel_id: ChannelId, text: &str) {
    for chunk in split_discord_message(text, 2000) {
        if let Err(why) = channel_id.say(&ctx.http, chunk).await {
            eprintln!("Error sending message: {why:?}");
            break;
        }
    }
}

#[async_trait]
impl EventHandler for Handler {
    async fn message(&self, ctx: Context, msg: Message) {
        if msg.author.bot {
            return;
        }

        let scope = memory::scope_id(msg.guild_id.map(|g| g.get()), msg.channel_id.get());

        if msg.content == "!ping" {
            send_reply(&ctx, msg.channel_id, "Oi").await;
            return;
        }

        if msg.content == "!clear" {
            self.conversations.lock().await.remove(&msg.channel_id);
            send_reply(&ctx, msg.channel_id, "Conversation history cleared.").await;
            return;
        }

        if let Some(arg) = strip_command(&msg.content, "!profile")
            .or_else(|| strip_command(&msg.content, "!setuser"))
        {
            let Some(memory) = &self.memory else {
                send_reply(
                    &ctx,
                    msg.channel_id,
                    "Persistent memory is not configured. Set DATABASE_URL to enable it.",
                )
                .await;
                return;
            };
            let user_id = msg.author.id.get().to_string();
            if arg.is_empty() {
                match memory.get_user_prompt(&user_id).await {
                    Ok(Some(prompt)) => {
                        send_reply(
                            &ctx,
                            msg.channel_id,
                            &format!("Your saved profile prompt:\n{prompt}"),
                        )
                        .await;
                    }
                    Ok(None) => {
                        send_reply(
                            &ctx,
                            msg.channel_id,
                            "No profile prompt saved yet. Use `!profile <text>` to set one.",
                        )
                        .await;
                    }
                    Err(err) => {
                        eprintln!("User prompt read error ({user_id}): {err}");
                        send_reply(&ctx, msg.channel_id, "Failed to read your profile prompt.")
                            .await;
                    }
                }
                return;
            }

            if arg == "clear" {
                match memory.clear_user_prompt(&user_id).await {
                    Ok(()) => {
                        send_reply(&ctx, msg.channel_id, "Profile prompt cleared.").await;
                    }
                    Err(err) => {
                        eprintln!("User prompt clear error ({user_id}): {err}");
                        send_reply(&ctx, msg.channel_id, "Failed to clear your profile prompt.")
                            .await;
                    }
                }
                return;
            }

            let clamped = memory::clamp_prompt(arg, 500);
            match memory
                .set_user_prompt(&user_id, &clamped, now_unix_secs())
                .await
            {
                Ok(()) => {
                    send_reply(
                        &ctx,
                        msg.channel_id,
                        &format!("Profile prompt saved:\n{clamped}"),
                    )
                    .await;
                }
                Err(err) => {
                    eprintln!("User prompt save error ({user_id}): {err}");
                    send_reply(&ctx, msg.channel_id, "Failed to save your profile prompt.").await;
                }
            }
            return;
        }

        if msg.content == "!memory" {
            let Some(memory) = &self.memory else {
                send_reply(
                    &ctx,
                    msg.channel_id,
                    "Persistent memory is not configured. Set DATABASE_URL to enable it.",
                )
                .await;
                return;
            };
            match memory.get_scope_prompt(&scope).await {
                Ok(Some(mem)) => {
                    send_reply(
                        &ctx,
                        msg.channel_id,
                        &format!(
                            "Persistent memory (updated {}):\n{}",
                            mem.updated_day, mem.persistent_prompt
                        ),
                    )
                    .await;
                }
                Ok(None) => {
                    send_reply(
                        &ctx,
                        msg.channel_id,
                        "No persistent memory saved for this scope yet.",
                    )
                    .await;
                }
                Err(err) => {
                    eprintln!("Scope memory read error ({scope}): {err}");
                    send_reply(&ctx, msg.channel_id, "Failed to read persistent memory.").await;
                }
            }
            return;
        }

        if msg.content == "!refreshmemory" {
            let Some(memory) = &self.memory else {
                send_reply(
                    &ctx,
                    msg.channel_id,
                    "Persistent memory is not configured. Set DATABASE_URL to enable it.",
                )
                .await;
                return;
            };
            let _typing = msg.channel_id.start_typing(&ctx.http);
            match self.maybe_refresh_daily_prompt(memory, &scope, true).await {
                Ok(Some(prompt)) => {
                    send_reply(
                        &ctx,
                        msg.channel_id,
                        &format!("Persistent memory updated:\n{prompt}"),
                    )
                    .await;
                }
                Ok(None) => {
                    send_reply(
                        &ctx,
                        msg.channel_id,
                        "No chat logs available to summarize yet.",
                    )
                    .await;
                }
                Err(err) => {
                    eprintln!("Memory refresh error ({scope}): {err}");
                    send_reply(
                        &ctx,
                        msg.channel_id,
                        &format!("Failed to refresh memory: {err}"),
                    )
                    .await;
                }
            }
            return;
        }

        if let Some(query) = strip_command(&msg.content, "!search") {
            if query.is_empty() {
                send_reply(&ctx, msg.channel_id, "Usage: !search <query>").await;
                return;
            }

            let Some(search_client) = &self.search else {
                send_reply(
                    &ctx,
                    msg.channel_id,
                    "Web search is not configured. Set SEARCH_API_KEY (or add [search] to secrets.toml).",
                )
                .await;
                return;
            };

            let _typing = msg.channel_id.start_typing(&ctx.http);

            let results = match search_client.search(query).await {
                Ok(results) => results,
                Err(err) => {
                    eprintln!("Search error: {err}");
                    send_reply(
                        &ctx,
                        msg.channel_id,
                        "Sorry, I couldn't reach the web search service.",
                    )
                    .await;
                    return;
                }
            };

            let effective_system = self.build_effective_system_prompt(&scope, &msg).await;
            let search_prompt = format_search_context(query, &results);
            let request_messages = build_prompt_messages(
                effective_system.as_deref(),
                &[],
                ChatMessage::text(Role::User, search_prompt),
            );
            self.call_ai_and_reply(&ctx, msg.channel_id, &request_messages)
                .await;
            return;
        }

        let trimmed_content = msg.content.trim();
        if let Some(memory) = &self.memory
            && !trimmed_content.is_empty()
        {
            let now = now_unix_secs();
            let day = memory::utc_day(now);
            let channel_id = msg.channel_id.get().to_string();
            let user_id = msg.author.id.get().to_string();
            if let Err(err) = memory
                .log_message(
                    &scope,
                    &channel_id,
                    &user_id,
                    &msg.author.name,
                    "user",
                    trimmed_content,
                    &day,
                    now,
                )
                .await
            {
                eprintln!("Memory log error (user): {err}");
            }
        }

        if !self.should_respond(&msg) {
            return;
        }

        let prompt = match self.bot_id.get() {
            Some(bot_id) => strip_bot_mention(&msg.content, bot_id.get()),
            None => msg.content.trim().to_string(),
        };
        let image_urls = extract_image_urls(&msg.attachments);
        if prompt.is_empty() && image_urls.is_empty() {
            return;
        }

        let _typing = msg.channel_id.start_typing(&ctx.http);

        let history: Vec<ChatMessage> = {
            let guard = self.conversations.lock().await;
            guard
                .get(&msg.channel_id)
                .map(|deque| deque.iter().cloned().collect())
                .unwrap_or_default()
        };

        let effective_system = self.build_effective_system_prompt(&scope, &msg).await;
        let user_message = ChatMessage::user_with_images(&prompt, &image_urls);
        let request_messages = build_prompt_messages(
            effective_system.as_deref(),
            &history,
            user_message.clone(),
        );

        if let Some(reply) = self
            .call_ai_and_reply(&ctx, msg.channel_id, &request_messages)
            .await
        {
            if let Some(memory) = &self.memory {
                let now = now_unix_secs();
                let day = memory::utc_day(now);
                let channel_id = msg.channel_id.get().to_string();
                let bot_user_id = self
                    .bot_id
                    .get()
                    .map(|id| id.get().to_string())
                    .unwrap_or_else(|| "bot".to_string());
                if let Err(err) = memory
                    .log_message(
                        &scope,
                        &channel_id,
                        &bot_user_id,
                        "assistant",
                        "assistant",
                        &reply,
                        &day,
                        now,
                    )
                    .await
                {
                    eprintln!("Memory log error (assistant): {err}");
                }
            }

            if self.max_history > 0 {
                let mut guard = self.conversations.lock().await;
                let channel_history = guard.entry(msg.channel_id).or_default();
                channel_history.push_back(user_message);
                channel_history.push_back(ChatMessage::text(Role::Assistant, reply));
                while channel_history.len() > self.max_history {
                    channel_history.pop_front();
                }
            }
        }
    }

    async fn guild_member_addition(&self, ctx: Context, new_member: serenity::all::Member) {
        let Some(channel_id) = self.welcome_channel_id else {
            return;
        };

        let (guild_name, guild_icon_url) = match ctx.http.get_guild(new_member.guild_id).await {
            Ok(guild) => {
                let icon_url = guild.icon_url();
                (guild.name, icon_url)
            }
            Err(_) => ("máy chủ".to_string(), None),
        };

        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos() as usize)
            .unwrap_or(0)
            ^ (new_member.user.id.get() as usize);

        let embed = welcome::build_welcome_embed(
            &new_member.mention().to_string(),
            &new_member.user.tag(),
            &new_member.user.face(),
            &guild_name,
            guild_icon_url.as_deref(),
            seed,
        );

        if let Err(why) = channel_id
            .send_message(
                &ctx.http,
                serenity::builder::CreateMessage::new().embed(embed),
            )
            .await
        {
            eprintln!("Error sending welcome message: {why:?}");
        }
    }

    async fn ready(&self, _: Context, ready: Ready) {
        let _ = self.bot_id.set(ready.user.id);
        println!("{} is connected!", ready.user.name);
    }
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cli_command = match cli::parse_cli_args(&args) {
        Ok(cmd) => cmd,
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(1);
        }
    };

    if matches!(cli_command, Some(cli::CliCommand::Help)) {
        cli::print_help();
        return;
    }

    if let Some(cmd) = cli_command {
        let discord_token = load_discord_token().unwrap_or_else(|err| {
            eprintln!("{err}");
            std::process::exit(1);
        });
        if let Err(err) = cli::run_cli(cmd, &discord_token).await {
            eprintln!("CLI error: {err}");
            std::process::exit(1);
        }
        return;
    }

    let secrets = load_secrets().unwrap_or_else(|err| {
        eprintln!("{err}");
        std::process::exit(1);
    });

    let http = reqwest::Client::builder()
        .pool_idle_timeout(std::time::Duration::from_secs(15))
        .pool_max_idle_per_host(1)
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());

    let memory_store = match &secrets.memory {
        Some(cfg) => {
            let store = MemoryStore::open(cfg, http.clone())
                .await
                .unwrap_or_else(|err| {
                    eprintln!("Failed to initialize Postgres memory store: {err}");
                    std::process::exit(1);
                });
            println!("Memory store initialized (Neon HTTP).");
            Some(store)
        }
        None => None,
    };

    let welcome_channel_id = parse_welcome_channel_id(secrets.welcome_channel_id.as_deref());

    let mut intents = GatewayIntents::GUILDS
        | GatewayIntents::GUILD_MESSAGES
        | GatewayIntents::DIRECT_MESSAGES
        | GatewayIntents::MESSAGE_CONTENT;
    if welcome_channel_id.is_some() {
        intents |= GatewayIntents::GUILD_MEMBERS;
    }
    let mut client = Client::builder(&secrets.discord_token, intents)
        .event_handler(Handler::new(
            secrets.ai,
            secrets.search,
            memory_store,
            welcome_channel_id,
            http,
        ))
        .await
        .expect("Error creating Discord client");

    if let Err(why) = client.start().await {
        eprintln!("Client error: {why:?}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secrets_from_env_parses_required_and_optional_fields() {
        let env_map: HashMap<&str, &str> = HashMap::from([
            ("DISCORD_TOKEN", "bot-token"),
            ("AI_BASE_URL", "https://api.groq.com/openai/v1"),
            ("AI_API_KEY", "gsk-key"),
            ("AI_MODEL", "openai/gpt-oss-120b"),
            ("AI_VISION_MODEL", "qwen/qwen3.8-27b"),
            ("AI_SYSTEM_PROMPT", "Be concise."),
            ("AI_MAX_HISTORY", "12"),
            ("AI_REASONING_EFFORT", "low"),
            ("AI_MAX_TOKENS", "1024"),
            ("SEARCH_API_KEY", "tvly-key"),
            ("SEARCH_MAX_RESULTS", "3"),
            ("WELCOME_CHANNEL_ID", "123456789"),
            ("DATABASE_URL", "postgres://user:pass@host/db"),
            ("MEMORY_RETENTION_DAYS", "14"),
        ]);

        let secrets = Secrets::from_env_lookup(|k| env_map.get(k).map(|v| (*v).to_string()))
            .expect("valid env config");
        assert_eq!(secrets.discord_token, "bot-token");
        assert_eq!(secrets.welcome_channel_id.as_deref(), Some("123456789"));
        assert_eq!(secrets.ai.base_url, "https://api.groq.com/openai/v1");
        assert_eq!(secrets.ai.api_key.as_deref(), Some("gsk-key"));
        assert_eq!(secrets.ai.model, "openai/gpt-oss-120b");
        assert_eq!(secrets.ai.vision_model.as_deref(), Some("qwen/qwen3.8-27b"));
        assert_eq!(secrets.ai.system_prompt.as_deref(), Some("Be concise."));
        assert_eq!(secrets.ai.max_history, 12);
        assert_eq!(secrets.ai.reasoning_effort.as_deref(), Some("low"));
        assert_eq!(secrets.ai.max_tokens, Some(1024));
        let search = secrets.search.expect("search configured");
        assert_eq!(search.api_key, "tvly-key");
        assert_eq!(search.max_results, 3);
        let mem = secrets.memory.expect("memory configured");
        assert_eq!(mem.database_url, "postgres://user:pass@host/db");
        assert_eq!(mem.retention_days, 14);
    }

    #[test]
    fn secrets_from_env_defaults_and_rejects_missing_required() {
        let minimal: HashMap<&str, &str> = HashMap::from([
            ("DISCORD_TOKEN", "bot-token"),
            ("AI_BASE_URL", "http://127.0.0.1:11434/v1"),
            ("AI_MODEL", "llama3.2"),
        ]);
        let secrets = Secrets::from_env_lookup(|k| minimal.get(k).map(|v| (*v).to_string()))
            .expect("minimal env config");
        assert_eq!(secrets.ai.max_history, 20);
        assert_eq!(secrets.ai.max_tokens, None);
        assert!(secrets.search.is_none());
        assert!(secrets.memory.is_none());

        let missing: HashMap<&str, &str> = HashMap::from([("DISCORD_TOKEN", "bot-token")]);
        let err = Secrets::from_env_lookup(|k| missing.get(k).map(|v| (*v).to_string()))
            .err()
            .expect("missing AI_BASE_URL should fail");
        assert!(err.contains("AI_BASE_URL"));
    }
}
