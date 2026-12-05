use std::io::BufRead;
use std::sync::OnceLock;

use serenity::all::{ChannelId, GatewayIntents, GuildId, Message, Ready, UserId};
use serenity::async_trait;
use serenity::http::Http;
use serenity::prelude::*;
use tokio::sync::mpsc;

#[derive(Debug, PartialEq, Eq)]
pub enum CliCommand {
    Help,
    Channels { guild_id: Option<u64> },
    Read { channel_id: u64, limit: u8 },
    Send { channel_id: u64, message: String },
    Chat { channel_id: u64 },
}

pub fn parse_cli_args(args: &[String]) -> Result<Option<CliCommand>, String> {
    let Some(cmd) = args.first() else {
        return Ok(None);
    };

    match cmd.as_str() {
        "help" | "--help" | "-h" => Ok(Some(CliCommand::Help)),
        "channels" | "list" => {
            let guild_id = match args[1..].iter().find(|arg| !arg.starts_with('-')) {
                Some(raw) => {
                    let id = raw
                        .parse::<u64>()
                        .map_err(|e| format!("Invalid guild ID '{raw}': {e}"))?;
                    Some(id)
                }
                None => None,
            };
            Ok(Some(CliCommand::Channels { guild_id }))
        }
        "read" | "messages" => {
            let raw_channel = args
                .get(1)
                .ok_or_else(|| "Missing channel ID. Usage: read <channel_id> [limit]".to_string())?;
            let channel_id = raw_channel
                .parse::<u64>()
                .map_err(|e| format!("Invalid channel ID '{raw_channel}': {e}"))?;
            let limit = match args.get(2) {
                Some(raw_limit) => raw_limit
                    .parse::<u8>()
                    .map_err(|e| format!("Invalid limit '{raw_limit}': {e}"))?
                    .clamp(1, 100),
                None => 20,
            };
            Ok(Some(CliCommand::Read { channel_id, limit }))
        }
        "send" => parse_send_args(&args[1..]),
        "chat" => {
            let raw_channel = args
                .get(1)
                .ok_or_else(|| "Missing channel ID. Usage: chat <channel_id>".to_string())?;
            let channel_id = raw_channel
                .parse::<u64>()
                .map_err(|e| format!("Invalid channel ID '{raw_channel}': {e}"))?;
            Ok(Some(CliCommand::Chat { channel_id }))
        }
        other => Err(format!(
            "Unknown command '{other}'. Run with --help for usage."
        )),
    }
}

fn parse_send_args(args: &[String]) -> Result<Option<CliCommand>, String> {
    let mut channel_id: Option<u64> = None;
    let mut message_parts: Vec<String> = Vec::new();
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "-c" | "--channel" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "Missing value for -c/--channel".to_string())?;
                let id = val
                    .parse::<u64>()
                    .map_err(|e| format!("Invalid channel ID '{val}': {e}"))?;
                channel_id = Some(id);
            }
            "-m" | "--message" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "Missing value for -m/--message".to_string())?;
                message_parts.push(val.clone());
            }
            arg if channel_id.is_none() && !arg.starts_with('-') => {
                let id = arg
                    .parse::<u64>()
                    .map_err(|e| format!("Invalid channel ID '{arg}': {e}"))?;
                channel_id = Some(id);
            }
            arg => {
                message_parts.push(arg.to_string());
            }
        }
        i += 1;
    }

    let channel_id = channel_id.ok_or_else(|| {
        "Missing channel ID. Usage: send <channel_id> <message...> or send -c <channel_id> -m <message>".to_string()
    })?;
    let message = message_parts.join(" ");
    if message.trim().is_empty() {
        return Err(
            "Missing message. Usage: send <channel_id> <message...> or send -c <channel_id> -m <message>"
                .to_string(),
        );
    }

    Ok(Some(CliCommand::Send {
        channel_id,
        message,
    }))
}

pub fn print_help() {
    println!(
        "\
bong - AI Discord bot & terminal CLI

USAGE:
    bong                              Start the AI Discord bot
    bong help | --help | -h           Show this help message
    bong channels [guild_id]          List guilds and their channels
    bong read <channel_id> [limit]    Read recent messages (limit: 1..=100, default: 20)
    bong send <channel_id> <msg...>   Send a message to a channel
    bong send -c <id> -m <message>    Send a message using flags
    bong chat <channel_id>            Interactive terminal chat in a channel (/exit or /quit to leave)"
    );
}

pub async fn run_cli(
    command: CliCommand,
    discord_token: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    match command {
        CliCommand::Help => {
            print_help();
            Ok(())
        }
        CliCommand::Channels { guild_id } => run_channels(discord_token, guild_id).await,
        CliCommand::Read { channel_id, limit } => run_read(discord_token, channel_id, limit).await,
        CliCommand::Send {
            channel_id,
            message,
        } => run_send(discord_token, channel_id, &message).await,
        CliCommand::Chat { channel_id } => run_chat(discord_token, channel_id).await,
    }
}

async fn run_channels(
    discord_token: &str,
    guild_id: Option<u64>,
) -> Result<(), Box<dyn std::error::Error>> {
    let http = Http::new(discord_token);

    let guilds: Vec<(GuildId, String)> = match guild_id {
        Some(id) => {
            let guild = http.get_guild(GuildId::new(id)).await?;
            vec![(guild.id, guild.name)]
        }
        None => http
            .get_guilds(None, None)
            .await?
            .into_iter()
            .map(|g| (g.id, g.name))
            .collect(),
    };

    for (gid, name) in guilds {
        println!("{name} ({gid})");
        let channels = http.get_channels(gid).await?;
        for ch in channels {
            println!("  #{} ({})", ch.name, ch.id);
        }
    }

    Ok(())
}

async fn run_read(
    discord_token: &str,
    channel_id: u64,
    limit: u8,
) -> Result<(), Box<dyn std::error::Error>> {
    let http = Http::new(discord_token);
    let mut messages = http
        .get_messages(ChannelId::new(channel_id), None, Some(limit))
        .await?;
    messages.reverse();

    for msg in messages {
        println!("[{}] {}: {}", msg.timestamp, msg.author.name, msg.content);
    }

    Ok(())
}

async fn run_send(
    discord_token: &str,
    channel_id: u64,
    message: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let http = Http::new(discord_token);
    let sent = ChannelId::new(channel_id).say(&http, message).await?;
    println!("Sent message {} to channel {}", sent.id, channel_id);
    Ok(())
}

struct ChatHandler {
    target_channel: ChannelId,
    bot_id: OnceLock<UserId>,
}

#[async_trait]
impl EventHandler for ChatHandler {
    async fn message(&self, _ctx: Context, msg: Message) {
        if msg.channel_id != self.target_channel {
            return;
        }
        if self.bot_id.get().is_some_and(|&id| msg.author.id == id) {
            return;
        }
        println!("[{}] {}: {}", msg.timestamp, msg.author.name, msg.content);
    }

    async fn ready(&self, _ctx: Context, ready: Ready) {
        let _ = self.bot_id.set(ready.user.id);
        println!(
            "Connected as {} (channel {}). Type /exit or /quit to leave.",
            ready.user.name, self.target_channel
        );
    }
}

async fn run_chat(discord_token: &str, channel_id: u64) -> Result<(), Box<dyn std::error::Error>> {
    let target_channel = ChannelId::new(channel_id);
    let intents = GatewayIntents::GUILD_MESSAGES
        | GatewayIntents::DIRECT_MESSAGES
        | GatewayIntents::MESSAGE_CONTENT;

    let mut client = Client::builder(discord_token, intents)
        .event_handler(ChatHandler {
            target_channel,
            bot_id: OnceLock::new(),
        })
        .await?;

    let http = client.http.clone();
    let shard_manager = client.shard_manager.clone();

    tokio::spawn(async move {
        if let Err(why) = client.start().await {
            eprintln!("Client error: {why:?}");
        }
    });

    let (tx, mut rx) = mpsc::unbounded_channel::<String>();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            match line {
                Ok(text) => {
                    if tx.send(text).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });

    while let Some(line) = rx.recv().await {
        let trimmed = line.trim();
        if trimmed == "/exit" || trimmed == "/quit" {
            break;
        }
        if trimmed.is_empty() {
            continue;
        }
        if let Err(why) = target_channel.say(&http, trimmed).await {
            eprintln!("Error sending message: {why:?}");
        }
    }

    shard_manager.shutdown_all().await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| (*x).to_string()).collect()
    }

    #[test]
    fn parse_empty_args_returns_none() {
        assert_eq!(parse_cli_args(&[]), Ok(None));
    }

    #[test]
    fn parse_help_variants() {
        assert_eq!(parse_cli_args(&s(&["help"])), Ok(Some(CliCommand::Help)));
        assert_eq!(parse_cli_args(&s(&["--help"])), Ok(Some(CliCommand::Help)));
        assert_eq!(parse_cli_args(&s(&["-h"])), Ok(Some(CliCommand::Help)));
    }

    #[test]
    fn parse_channels_all_and_specific_guild() {
        assert_eq!(
            parse_cli_args(&s(&["channels"])),
            Ok(Some(CliCommand::Channels { guild_id: None }))
        );
        assert_eq!(
            parse_cli_args(&s(&["list", "--all", "123456789"])),
            Ok(Some(CliCommand::Channels {
                guild_id: Some(123_456_789)
            }))
        );
        assert!(parse_cli_args(&s(&["channels", "not-a-number"])).is_err());
    }

    #[test]
    fn parse_read_default_and_explicit_limit_and_errors() {
        assert_eq!(
            parse_cli_args(&s(&["read", "42"])),
            Ok(Some(CliCommand::Read {
                channel_id: 42,
                limit: 20
            }))
        );
        assert_eq!(
            parse_cli_args(&s(&["messages", "42", "50"])),
            Ok(Some(CliCommand::Read {
                channel_id: 42,
                limit: 50
            }))
        );
        assert_eq!(
            parse_cli_args(&s(&["read", "42", "0"])),
            Ok(Some(CliCommand::Read {
                channel_id: 42,
                limit: 1
            }))
        );
        assert_eq!(
            parse_cli_args(&s(&["read", "42", "200"])),
            Ok(Some(CliCommand::Read {
                channel_id: 42,
                limit: 100
            }))
        );
        assert!(parse_cli_args(&s(&["read"])).is_err());
        assert!(parse_cli_args(&s(&["read", "abc"])).is_err());
    }

    #[test]
    fn parse_send_positional_and_flags_and_errors() {
        assert_eq!(
            parse_cli_args(&s(&["send", "999", "hello", "world"])),
            Ok(Some(CliCommand::Send {
                channel_id: 999,
                message: "hello world".to_string()
            }))
        );
        assert_eq!(
            parse_cli_args(&s(&["send", "-c", "999", "-m", "hi there"])),
            Ok(Some(CliCommand::Send {
                channel_id: 999,
                message: "hi there".to_string()
            }))
        );
        assert!(parse_cli_args(&s(&["send"])).is_err());
        assert!(parse_cli_args(&s(&["send", "999"])).is_err());
        assert!(parse_cli_args(&s(&["send", "-c", "999"])).is_err());
        assert!(parse_cli_args(&s(&["send", "-m", "hello"])).is_err());
    }

    #[test]
    fn parse_chat_valid_and_missing_id() {
        assert_eq!(
            parse_cli_args(&s(&["chat", "777"])),
            Ok(Some(CliCommand::Chat { channel_id: 777 }))
        );
        assert!(parse_cli_args(&s(&["chat"])).is_err());
        assert!(parse_cli_args(&s(&["chat", "bad"])).is_err());
    }

    #[test]
    fn parse_unknown_command_errors() {
        assert!(parse_cli_args(&s(&["bogus"])).is_err());
    }
}
