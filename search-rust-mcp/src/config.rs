use clap::Parser;

fn parse_flag(value: &str) -> Result<bool, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err("expected true/false or 1/0".to_owned()),
    }
}

#[derive(Clone, Debug, Parser)]
#[command(
    name = "search-rust",
    version,
    about = "Serper search and webpage extraction MCP server"
)]
pub struct Config {
    #[arg(long, env = "SERPER_API_KEY", default_value = "")]
    pub serper_api_key: String,

    #[arg(long, env = "DDG_REGION", default_value = "")]
    pub region: String,

    #[arg(
        long,
        env = "DDG_ALLOW_PRIVATE_URLS",
        default_value = "false",
        num_args = 0..=1,
        default_missing_value = "true",
        value_parser = parse_flag
    )]
    pub allow_private_urls: bool,

    #[arg(long, env = "DDG_SEARCH_RPM", default_value_t = 30)]
    pub search_rpm: u32,

    #[arg(long, env = "DDG_FETCH_RPM", default_value_t = 20)]
    pub fetch_rpm: u32,

    #[arg(long, env = "DDG_PARSE_MODE", default_value = "text")]
    pub parse_mode: String,

    #[arg(long, env = "DDG_CACHE_TTL", default_value_t = 300)]
    pub cache_ttl: u64,

    #[arg(long, env = "DDG_CACHE_MAX_ENTRIES", default_value_t = 64)]
    pub cache_max_entries: usize,
}
