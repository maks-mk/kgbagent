use std::{collections::VecDeque, time::Duration};
use tokio::{sync::Mutex, time::Instant};

/// Sliding-window request limiter. Calls are timestamped only when admitted.
pub struct RateLimiter {
    capacity: usize,
    window: Duration,
    requests: Mutex<VecDeque<Instant>>,
}

impl RateLimiter {
    pub fn per_minute(requests_per_minute: u32) -> Self {
        Self {
            capacity: requests_per_minute.max(1) as usize,
            window: Duration::from_secs(60),
            requests: Mutex::new(VecDeque::new()),
        }
    }

    pub async fn acquire(&self) {
        loop {
            let wait = {
                let now = Instant::now();
                let mut requests = self.requests.lock().await;
                while requests
                    .front()
                    .is_some_and(|at| now.duration_since(*at) >= self.window)
                {
                    requests.pop_front();
                }
                if requests.len() < self.capacity {
                    requests.push_back(now);
                    return;
                }
                self.window
                    .saturating_sub(now.duration_since(*requests.front().expect("full queue")))
            };
            tokio::time::sleep(wait).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn admits_up_to_capacity_without_waiting() {
        let limiter = RateLimiter {
            capacity: 2,
            window: Duration::from_secs(60),
            requests: Mutex::new(VecDeque::new()),
        };
        limiter.acquire().await;
        limiter.acquire().await;
        assert_eq!(limiter.requests.lock().await.len(), 2);
    }
}
