use serenity::builder::{CreateEmbed, CreateEmbedFooter};
use serenity::model::Timestamp;

pub const FUNNY_WELCOMES: &[&str] = &[
    "Thiên địa dị tượng! {member} vừa phá không mà đến bản môn. Chư vị đạo hữu mau ra nghênh tiếp! ⚔️",
    "Khởi bẩm chưởng môn! {member} đã vượt qua muôn trùng bí cảnh, chính thức gia nhập tông môn chúng ta. 🏔️",
    "Ầm! Một luồng linh khí vừa giáng thế. Hóa ra là {member} xuất quan nhập thế. ✨",
    "Đạo hữu {member} hữu lễ! Chúc ngươi sớm đột phá cảnh giới, đừng tẩu hỏa nhập ma vì meme trong tông môn. 😂",
    "Tin khẩn! {member} vừa bước chân vào giang hồ. Đề nghị các trưởng lão cất kỹ công pháp và linh thạch. 💎",
    "Trời cao rung chuyển, nhật nguyệt lu mờ! {member} đã xuất hiện, khí vận của tông môn tăng thêm ba phần. 🌌",
    "Bẩm báo! {member} vừa được Thiên Đạo lựa chọn gia nhập môn phái. Mong đạo tâm vững vàng trước cơn bão tag. 📜",
    "Một vị tân đệ tử mang tên {member} vừa nhập môn. Từ nay sống chết có nhau, raid boss có mặt đầy đủ nhé. 🐉",
    "Giang hồ dậy sóng! {member} vừa xuống núi. Các vị đồng môn nhớ chỉ điểm vài đường để khỏi lạc vào ma đạo. 😆",
    "Chúc mừng {member} đã phi thăng thành công tới máy chủ này. Xin nhận lấy bộ công pháp tối thượng: Đọc Nội Quy Chân Kinh. 📖",
];

pub const WELCOME_GIF_URL: &str = "https://media2.giphy.com/media/v1.Y2lkPTc5MGI3NjExOTBhYng4bmprMXdjODIxOThhYno4anN0ejJjaW5zdWk3bDJkeHN3bSZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9Zw/d1bGoqZ4leNa4eAzMk/giphy.gif";

pub fn format_welcome_text(member_mention: &str, seed: usize) -> String {
    let template = FUNNY_WELCOMES[seed % FUNNY_WELCOMES.len()];
    template.replace("{member}", member_mention)
}

pub fn build_welcome_embed(
    member_mention: &str,
    member_tag: &str,
    avatar_url: &str,
    guild_name: &str,
    guild_icon_url: Option<&str>,
    seed: usize,
) -> CreateEmbed {
    let mut footer = CreateEmbedFooter::new(format!("Chào mừng đến với {guild_name}!"));
    if let Some(icon_url) = guild_icon_url {
        footer = footer.icon_url(icon_url);
    }

    CreateEmbed::new()
        .color(0xF5276C)
        .title("🎉 Tân đệ tử xuất hiện! 🎉")
        .description(format_welcome_text(member_mention, seed))
        .thumbnail(avatar_url)
        .image(WELCOME_GIF_URL)
        .field("Danh tính", member_tag, true)
        .timestamp(Timestamp::now())
        .footer(footer)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn funny_welcomes_has_ten_templates_with_member_placeholder() {
        assert_eq!(FUNNY_WELCOMES.len(), 10);
        for template in FUNNY_WELCOMES {
            assert!(
                template.contains("{member}"),
                "template missing {{member}}: {template}"
            );
        }
    }

    #[test]
    fn format_welcome_text_replaces_member_for_all_indices() {
        for seed in 0..10 {
            let formatted = format_welcome_text("<@12345>", seed);
            assert!(formatted.contains("<@12345>"));
            assert!(!formatted.contains("{member}"));
        }
    }
}
