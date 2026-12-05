mod ai;
mod cli;
mod search;
mod welcome;

use std::collections::{HashMap, VecDeque};
use std::fs;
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
use search::{SearchClient, SearchConfig, format_search_context};

#[derive(Deserialize)]
struct Secrets {
    discord_token: String,
    welcome_channel_id: Option<String>,
    ai: AiConfig,
    search: Option<SearchConfig>,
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

struct Handler {
    ai: AiClient,
    search: Option<SearchClient>,
    welcome_channel_id: Option<ChannelId>,
    system_prompt: Option<String>,
    max_history: usize,
    bot_id: OnceLock<UserId>,
    conversations: Mutex<HashMap<ChannelId, VecDeque<ChatMessage>>>,
}

impl Handler {
    fn new(
        config: AiConfig,
        search_config: Option<SearchConfig>,
        welcome_channel_id: Option<ChannelId>,
    ) -> Self {
        let ai = AiClient::new(&config);
        let search = search_config.as_ref().map(SearchClient::new);
        Self {
            ai,
            search,
            welcome_channel_id,
            system_prompt: config.system_prompt,
            max_history: config.max_history,
            bot_id: OnceLock::new(),
            conversations: Mutex::new(HashMap::new()),
        }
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

        if msg.content == "!ping" {
            send_reply(&ctx, msg.channel_id, "Oi").await;
            return;
        }

        if msg.content == "!clear" {
            self.conversations.lock().await.remove(&msg.channel_id);
            send_reply(&ctx, msg.channel_id, "Conversation history cleared.").await;
            return;
        }

        if let Some(rest) = msg.content.strip_prefix("!search")
            && (rest.is_empty() || rest.starts_with(char::is_whitespace))
        {
            let query = rest.trim();
            if query.is_empty() {
                send_reply(&ctx, msg.channel_id, "Usage: !search <query>").await;
                return;
            }

            let Some(search_client) = &self.search else {
                send_reply(
                    &ctx,
                    msg.channel_id,
                    "Web search is not configured. Add a [search] section to secrets.toml.",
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

            let search_prompt = format_search_context(query, &results);
            let request_messages = build_prompt_messages(
                self.system_prompt.as_deref(),
                &[],
                ChatMessage::text(Role::User, search_prompt),
            );
            self.call_ai_and_reply(&ctx, msg.channel_id, &request_messages)
                .await;
            return;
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

        let user_message = ChatMessage::user_with_images(&prompt, &image_urls);
        let request_messages =
            build_prompt_messages(self.system_prompt.as_deref(), &history, user_message.clone());

        if let Some(reply) = self
            .call_ai_and_reply(&ctx, msg.channel_id, &request_messages)
            .await
            && self.max_history > 0
        {
            let mut guard = self.conversations.lock().await;
            let channel_history = guard.entry(msg.channel_id).or_default();
            channel_history.push_back(user_message);
            channel_history.push_back(ChatMessage::text(Role::Assistant, reply));
            while channel_history.len() > self.max_history {
                channel_history.pop_front();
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

    let secrets_raw = fs::read_to_string("secrets.toml").expect("Failed to read secrets.toml");
    let secrets: Secrets = toml::from_str(&secrets_raw).expect("Failed to parse secrets.toml");

    if let Some(cmd) = cli_command {
        if let Err(err) = cli::run_cli(cmd, &secrets.discord_token).await {
            eprintln!("CLI error: {err}");
            std::process::exit(1);
        }
        return;
    }

    let welcome_channel_id = parse_welcome_channel_id(secrets.welcome_channel_id.as_deref());

    let mut intents = GatewayIntents::GUILDS
        | GatewayIntents::GUILD_MESSAGES
        | GatewayIntents::DIRECT_MESSAGES
        | GatewayIntents::MESSAGE_CONTENT;
    if welcome_channel_id.is_some() {
        intents |= GatewayIntents::GUILD_MEMBERS;
    }
    let mut client = Client::builder(&secrets.discord_token, intents)
        .event_handler(Handler::new(secrets.ai, secrets.search, welcome_channel_id))
        .await
        .expect("Error creating Discord client");

    if let Err(why) = client.start().await {
        eprintln!("Client error: {why:?}");
    }
}
