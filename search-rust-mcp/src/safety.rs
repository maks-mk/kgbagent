use std::{
    net::{IpAddr, Ipv6Addr, SocketAddr},
    str::FromStr,
    sync::LazyLock,
};

use ipnet::{Ipv4Net, Ipv6Net};
use tokio::net::lookup_host;
use url::{Host, Url};

// Non-public IPv4 ranges: RFC 1918, loopback, link-local (including the
// 169.254.169.254 cloud metadata endpoint), CGNAT, IETF/benchmark/documentation
// ranges, multicast and reserved space.
const DENIED_V4_NETWORKS: &[&str] = &[
    "0.0.0.0/8",
    "10.0.0.0/8",
    "100.64.0.0/10",
    "127.0.0.0/8",
    "169.254.0.0/16",
    "172.16.0.0/12",
    "192.0.0.0/24",
    "192.0.2.0/24",
    "192.88.99.0/24",
    "192.168.0.0/16",
    "198.18.0.0/15",
    "198.51.100.0/24",
    "203.0.113.0/24",
    "224.0.0.0/4",
    "240.0.0.0/4",
];

// Special ranges inside the IPv6 global unicast block (2000::/3). Everything
// outside that block is rejected outright: loopback, unique local, link-local,
// multicast, IPv4-mapped/compatible and other reserved space.
const DENIED_V6_NETWORKS: &[&str] = &["2001::/23", "2001:db8::/32", "2002::/16"];

static DENIED_V4: LazyLock<Vec<Ipv4Net>> = LazyLock::new(|| parse_networks(DENIED_V4_NETWORKS));
static DENIED_V6: LazyLock<Vec<Ipv6Net>> = LazyLock::new(|| parse_networks(DENIED_V6_NETWORKS));

fn parse_networks<T: FromStr>(networks: &[&str]) -> Vec<T>
where
    T::Err: std::fmt::Debug,
{
    networks
        .iter()
        .map(|network| T::from_str(network).expect("valid hard-coded IP network"))
        .collect()
}

/// True only for globally routable addresses that are safe to fetch.
pub fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => {
            !ip.is_broadcast()
                && !ip.is_multicast()
                && !ip.is_unspecified()
                && !DENIED_V4.iter().any(|network| network.contains(&ip))
        }
        IpAddr::V6(ip) => {
            is_global_unicast(ip)
                && !ip.is_multicast()
                && !DENIED_V6.iter().any(|network| network.contains(&ip))
        }
    }
}

fn is_global_unicast(ip: Ipv6Addr) -> bool {
    ip.segments()[0] & 0xe000 == 0x2000
}

pub fn normalized_host(url: &Url) -> Result<String, String> {
    match url.host().ok_or_else(|| "URL has no host".to_owned())? {
        Host::Domain(host) => Ok(host.to_owned()),
        Host::Ipv4(host) => Ok(host.to_string()),
        Host::Ipv6(host) => Ok(host.to_string()),
    }
}

/// Validate a URL and resolve its host once. Rejects any DNS answer that is not
/// globally routable and returns the exact addresses that must be pinned in the
/// HTTP client for this hop, so the connection cannot land on another address.
pub async fn validate_and_resolve(
    url: &Url,
    allow_private: bool,
) -> Result<Vec<SocketAddr>, String> {
    let scheme = url.scheme();
    if scheme != "http" && scheme != "https" {
        return Err(format!(
            "unsupported URL scheme '{scheme}://' (only http and https are allowed)"
        ));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("URLs containing credentials are not allowed".to_owned());
    }
    let host = normalized_host(url)?;
    let lowered = host.trim_end_matches('.').to_ascii_lowercase();
    if !allow_private && (lowered == "localhost" || lowered.ends_with(".localhost")) {
        return Err(format!("refusing to fetch loopback host '{host}'"));
    }
    let port = url
        .port_or_known_default()
        .ok_or_else(|| "URL has an invalid or missing port".to_owned())?;
    let addresses: Vec<SocketAddr> = lookup_host((host.as_str(), port))
        .await
        .map_err(|_| format!("could not resolve host '{host}'"))?
        .collect();
    if addresses.is_empty() {
        return Err(format!("could not resolve host '{host}'"));
    }
    if !allow_private
        && let Some(address) = addresses
            .iter()
            .map(|addr| addr.ip())
            .find(|ip| !is_public_ip(*ip))
    {
        return Err(format!(
            "refusing to fetch '{host}' — it resolves to non-public address {address}"
        ));
    }
    Ok(addresses)
}

#[cfg(test)]
mod tests {
    use std::net::Ipv4Addr;

    use super::*;

    #[test]
    fn rejects_non_public_and_special_addresses() {
        for address in [
            "127.0.0.1",
            "10.2.3.4",
            "169.254.169.254",
            "192.0.2.1",
            "224.0.0.1",
            "255.255.255.255",
            "::1",
            "fc00::1",
            "fe80::1",
            "::ffff:127.0.0.1",
            "::127.0.0.1",
            "64:ff9b::7f00:1",
            "2001:db8::1",
            "2002::1",
            "ff02::1",
        ] {
            assert!(!is_public_ip(address.parse().unwrap()), "{address}");
        }
        for address in ["1.1.1.1", "8.8.8.8", "2606:4700:4700::1111"] {
            assert!(is_public_ip(address.parse().unwrap()), "{address}");
        }
    }

    #[tokio::test]
    async fn rejects_loopback_urls_by_default() {
        let url = Url::parse("http://127.0.0.1/").unwrap();
        assert!(validate_and_resolve(&url, false).await.is_err());
        let allowed = validate_and_resolve(&url, true).await.unwrap();
        assert!(
            allowed
                .iter()
                .any(|addr| addr.ip() == IpAddr::V4(Ipv4Addr::LOCALHOST))
        );
    }

    #[tokio::test]
    async fn rejects_unsupported_schemes_and_credentials() {
        let ftp = Url::parse("ftp://example.com/file").unwrap();
        let reason = validate_and_resolve(&ftp, true).await.unwrap_err();
        assert!(
            reason.starts_with("unsupported URL scheme 'ftp://'"),
            "{reason}"
        );
        let credentials = Url::parse("https://user:secret@example.com/").unwrap();
        let reason = validate_and_resolve(&credentials, true).await.unwrap_err();
        assert_eq!(reason, "URLs containing credentials are not allowed");
    }

    #[tokio::test]
    async fn rejects_loopback_names() {
        for url in ["http://localhost/", "http://app.localhost:8080/"] {
            let reason = validate_and_resolve(&Url::parse(url).unwrap(), false)
                .await
                .unwrap_err();
            assert!(
                reason.starts_with("refusing to fetch loopback host"),
                "{reason}"
            );
        }
    }
}
