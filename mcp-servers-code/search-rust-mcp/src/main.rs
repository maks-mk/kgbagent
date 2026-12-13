mod cache;
mod config;
mod extract;
mod fetch;
mod http;
mod limiter;
mod safety;
mod search;
mod server;
#[cfg(test)]
mod testutil;

use std::process::ExitCode;

use clap::Parser;
use rmcp::{ServiceExt, transport::stdio};
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> ExitCode {
    let config = config::Config::parse();
    init_logging();
    match run(config).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("search-rust: {error}");
            ExitCode::FAILURE
        }
    }
}

async fn run(config: config::Config) -> Result<(), String> {
    let server = server::SearchServer::new(config)?;
    let has_api_key = server.has_api_key();
    tracing::info!(
        serper_key = has_api_key,
        "search-rust MCP server starting on stdio (tools: search, fetch_content)"
    );
    // stdout carries the MCP protocol; all diagnostics go to stderr.
    let service = server
        .serve(stdio())
        .await
        .map_err(|error| error.to_string())?;
    service.waiting().await.map_err(|error| error.to_string())?;
    Ok(())
}

fn init_logging() {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .with_target(false)
        .init();
}
