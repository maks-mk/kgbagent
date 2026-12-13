use std::{
    collections::{BTreeMap, HashMap},
    sync::{Mutex, PoisonError},
    time::{Duration, Instant},
};

struct Entry {
    value: String,
    expires: Instant,
    tick: u64,
}

#[derive(Default)]
struct Inner {
    entries: HashMap<String, Entry>,
    order: BTreeMap<u64, String>,
    tick: u64,
}

/// In-memory cache with a time-to-live and least-recently-used eviction.
pub struct TtlCache {
    ttl: Duration,
    max_entries: usize,
    inner: Mutex<Inner>,
}

impl TtlCache {
    pub fn new(ttl_seconds: u64, max_entries: usize) -> Self {
        // Keep the deadline arithmetic far away from overflow on any platform.
        const MAX_TTL_SECONDS: u64 = 10 * 365 * 24 * 60 * 60;
        Self {
            ttl: Duration::from_secs(ttl_seconds.min(MAX_TTL_SECONDS)),
            max_entries,
            inner: Mutex::new(Inner::default()),
        }
    }

    pub fn enabled(&self) -> bool {
        !self.ttl.is_zero() && self.max_entries > 0
    }

    pub fn get(&self, key: &str) -> Option<String> {
        if !self.enabled() {
            return None;
        }
        let mut inner = self.lock();
        if inner
            .entries
            .get(key)
            .is_some_and(|entry| entry.expires <= Instant::now())
        {
            Self::remove(&mut inner, key);
            return None;
        }
        let tick = Self::bump(&mut inner);
        let entry = inner.entries.get_mut(key)?;
        let old_tick = entry.tick;
        entry.tick = tick;
        let value = entry.value.clone();
        // Move the key to the newest position so eviction picks the real LRU entry.
        inner.order.remove(&old_tick);
        inner.order.insert(tick, key.to_owned());
        Some(value)
    }

    pub fn insert(&self, key: String, value: String) {
        if !self.enabled() {
            return;
        }
        let mut inner = self.lock();
        if inner.entries.contains_key(&key) {
            Self::remove(&mut inner, &key);
        }
        while inner.entries.len() >= self.max_entries {
            let Some((_, oldest)) = inner.order.pop_first() else {
                break;
            };
            inner.entries.remove(&oldest);
        }
        let tick = Self::bump(&mut inner);
        inner.order.insert(tick, key.clone());
        inner.entries.insert(
            key,
            Entry {
                value,
                expires: Instant::now() + self.ttl,
                tick,
            },
        );
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn bump(inner: &mut Inner) -> u64 {
        inner.tick += 1;
        inner.tick
    }

    fn remove(inner: &mut Inner, key: &str) {
        if let Some(entry) = inner.entries.remove(key) {
            inner.order.remove(&entry.tick);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stores_and_returns_values() {
        let cache = TtlCache::new(300, 2);
        cache.insert("a".to_owned(), "one".to_owned());
        assert_eq!(cache.get("a").as_deref(), Some("one"));
        assert_eq!(cache.get("missing"), None);
    }

    #[test]
    fn evicts_the_least_recently_used_entry() {
        let cache = TtlCache::new(300, 2);
        cache.insert("a".to_owned(), "one".to_owned());
        cache.insert("b".to_owned(), "two".to_owned());
        assert_eq!(cache.get("a").as_deref(), Some("one"));
        cache.insert("c".to_owned(), "three".to_owned());
        assert_eq!(cache.get("b"), None);
        assert_eq!(cache.get("a").as_deref(), Some("one"));
        assert_eq!(cache.get("c").as_deref(), Some("three"));
    }

    #[test]
    fn disabled_cache_never_stores() {
        for cache in [TtlCache::new(0, 8), TtlCache::new(300, 0)] {
            assert!(!cache.enabled());
            cache.insert("a".to_owned(), "one".to_owned());
            assert_eq!(cache.get("a"), None);
        }
    }

    #[test]
    fn expired_entries_are_dropped() {
        let cache = TtlCache::new(300, 2);
        cache.insert("a".to_owned(), "one".to_owned());
        {
            let mut inner = cache.lock();
            inner.entries.get_mut("a").expect("entry").expires = Instant::now();
        }
        assert_eq!(cache.get("a"), None);
        assert!(cache.lock().entries.is_empty());
        assert!(cache.lock().order.is_empty());
    }
}
