use futures_util::StreamExt;
use reqwest::Response;

pub enum BodyError {
    TooLarge,
    Transport(reqwest::Error),
}

/// Read a response body, failing as soon as it grows past `limit` bytes.
pub async fn read_body_limited(response: Response, limit: usize) -> Result<Vec<u8>, BodyError> {
    let mut body = Vec::new();
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(BodyError::Transport)?;
        if body.len() + chunk.len() > limit {
            return Err(BodyError::TooLarge);
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}
