use scraper::{ElementRef, Html, Selector, node::Node};
use url::Url;

pub const SUPPORTED_MODES: &[&str] = &["text", "main", "markdown"];

// `text` mode historically stripped only these; `main`/`markdown` also drop asides.
const TEXT_CHROME: &[&str] = &["script", "style", "nav", "header", "footer"];
const MAIN_CHROME: &[&str] = &[
    "script", "style", "nav", "header", "footer", "aside", "form", "noscript",
];

// Prefer these when parse_mode is "main" or "markdown". The first match with
// enough visible text wins; otherwise we fall back to <body>.
const MAIN_SELECTORS: &[&str] = &[
    "article",
    "main",
    "[role='main']",
    "#content",
    "#main",
    "#main-content",
    ".post-content",
    ".entry-content",
    ".article-body",
    ".article-content",
    ".post-body",
    ".markdown-body",
];
const MIN_MAIN_TEXT_CHARS: usize = 40;

/// Collapse every whitespace run to one space and trim the ends.
fn collapse_whitespace(input: &str) -> String {
    input.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Collapse whitespace runs to one space, keeping leading/trailing spaces.
fn squeeze_whitespace(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut in_space = false;
    for ch in input.chars() {
        if ch.is_whitespace() {
            if !in_space {
                output.push(' ');
                in_space = true;
            }
        } else {
            output.push(ch);
            in_space = false;
        }
    }
    output
}

fn is_chrome(name: &str, mode: &str) -> bool {
    let list = if mode == "text" {
        TEXT_CHROME
    } else {
        MAIN_CHROME
    };
    list.contains(&name)
}

/// Block-level tags whose contents must not be glued to neighbouring words when
/// the source HTML has no whitespace between the tags.
fn is_block(name: &str) -> bool {
    matches!(
        name,
        "address"
            | "article"
            | "aside"
            | "blockquote"
            | "br"
            | "dd"
            | "details"
            | "dialog"
            | "div"
            | "dl"
            | "dt"
            | "fieldset"
            | "figcaption"
            | "figure"
            | "footer"
            | "form"
            | "h1"
            | "h2"
            | "h3"
            | "h4"
            | "h5"
            | "h6"
            | "header"
            | "hgroup"
            | "hr"
            | "li"
            | "main"
            | "nav"
            | "ol"
            | "p"
            | "pre"
            | "section"
            | "summary"
            | "table"
            | "tbody"
            | "td"
            | "tfoot"
            | "th"
            | "thead"
            | "title"
            | "tr"
            | "ul"
    )
}

/// Raw text of an element with chrome subtrees skipped.
fn plain_text(element: ElementRef<'_>, mode: &str, output: &mut String) {
    for child in element.children() {
        match child.value() {
            Node::Text(text) => output.push_str(text),
            Node::Element(node) => {
                let name = node.name();
                if is_chrome(name, mode) {
                    continue;
                }
                let Some(child_element) = ElementRef::wrap(child) else {
                    continue;
                };
                if is_block(name) {
                    output.push(' ');
                }
                plain_text(child_element, mode, output);
                if is_block(name) {
                    output.push(' ');
                }
            }
            _ => {}
        }
    }
}

fn collect_visible_text<'a>(element: ElementRef<'a>, mode: &str, pieces: &mut Vec<&'a str>) {
    for child in element.children() {
        match child.value() {
            Node::Text(text) => {
                let text = text.trim();
                if !text.is_empty() {
                    pieces.push(text);
                }
            }
            Node::Element(node) => {
                if is_chrome(node.name(), mode) {
                    continue;
                }
                if let Some(child_element) = ElementRef::wrap(child) {
                    collect_visible_text(child_element, mode, pieces);
                }
            }
            _ => {}
        }
    }
}

/// Trimmed text nodes joined by single spaces.
fn visible_text(element: ElementRef<'_>, mode: &str) -> String {
    let mut pieces = Vec::new();
    collect_visible_text(element, mode, &mut pieces);
    pieces.join(" ")
}

fn choose_main(document: &Html) -> ElementRef<'_> {
    for selector_text in MAIN_SELECTORS {
        let Ok(selector) = Selector::parse(selector_text) else {
            continue;
        };
        if let Some(element) = document.select(&selector).next()
            && visible_text(element, "main").chars().count() >= MIN_MAIN_TEXT_CHARS
        {
            return element;
        }
    }
    document
        .select(&Selector::parse("body").expect("static selector"))
        .next()
        .unwrap_or_else(|| document.root_element())
}

/// Allow only http(s) targets with no markdown breakout characters.
fn safe_href(href: &str, base_url: Option<&Url>) -> Option<String> {
    let cleaned = href.trim();
    if cleaned.is_empty()
        || cleaned
            .chars()
            .any(|ch| ch.is_control() || ch.is_whitespace())
    {
        return None;
    }
    let url = match base_url {
        Some(base) => base.join(cleaned).ok()?,
        None => Url::parse(cleaned).ok()?,
    };
    if !matches!(url.scheme(), "http" | "https") || url.host().is_none() {
        return None;
    }
    Some(url.as_str().replace('(', "%28").replace(')', "%29"))
}

/// Render an element and its descendants as inline markdown.
fn inline_markdown(element: ElementRef<'_>, base_url: Option<&Url>) -> String {
    let mut output = String::new();
    for child in element.children() {
        match child.value() {
            Node::Text(text) => output.push_str(&squeeze_whitespace(text)),
            Node::Element(node) => {
                let name = node.name();
                if is_chrome(name, "markdown") {
                    continue;
                }
                let Some(child_element) = ElementRef::wrap(child) else {
                    continue;
                };
                match name {
                    "br" => output.push('\n'),
                    "a" => {
                        let label = visible_text(child_element, "markdown")
                            .replace(['[', ']', '\r', '\n'], "");
                        let label = label.trim();
                        match node.attr("href").and_then(|href| safe_href(href, base_url)) {
                            Some(link) if !label.is_empty() => {
                                output.push_str(&format!("[{label}]({link})"));
                            }
                            _ => output.push_str(label),
                        }
                    }
                    "code" => {
                        let code: String = child_element.text().collect();
                        output.push_str(&format!("`{code}`"));
                    }
                    "strong" | "b" => {
                        let inner = inline_markdown(child_element, base_url);
                        if !inner.is_empty() {
                            output.push_str(&format!("**{inner}**"));
                        }
                    }
                    "em" | "i" => {
                        let inner = inline_markdown(child_element, base_url);
                        if !inner.is_empty() {
                            output.push_str(&format!("*{inner}*"));
                        }
                    }
                    "ul" | "ol" => {
                        output.push(' ');
                        output.push_str(&inline_markdown(child_element, base_url));
                    }
                    _ => output.push_str(&inline_markdown(child_element, base_url)),
                }
            }
            _ => {}
        }
    }
    output
}

fn render_markdown(element: ElementRef<'_>, parts: &mut Vec<String>, base_url: Option<&Url>) {
    for child in element.children() {
        match child.value() {
            Node::Text(text) => {
                let text = text.trim();
                if !text.is_empty() {
                    parts.push(text.to_owned());
                }
            }
            Node::Element(node) => {
                let name = node.name();
                if is_chrome(name, "markdown") {
                    continue;
                }
                let Some(child_element) = ElementRef::wrap(child) else {
                    continue;
                };
                match name {
                    "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                        let level = name[1..].parse::<usize>().unwrap_or(1);
                        let text = inline_markdown(child_element, base_url).trim().to_owned();
                        parts.push(format!("{} {text}", "#".repeat(level)));
                        parts.push(String::new());
                    }
                    "p" => {
                        let text = inline_markdown(child_element, base_url).trim().to_owned();
                        if !text.is_empty() {
                            parts.push(text);
                            parts.push(String::new());
                        }
                    }
                    "pre" => {
                        let code: String = child_element.text().collect();
                        let code = code.strip_suffix('\n').unwrap_or(&code);
                        parts.push(format!("```\n{code}\n```"));
                        parts.push(String::new());
                    }
                    "ul" | "ol" => {
                        let items = child_element
                            .children()
                            .filter_map(ElementRef::wrap)
                            .filter(|item| item.value().name() == "li");
                        for (index, item) in items.enumerate() {
                            let bullet = if name == "ol" {
                                format!("{}.", index + 1)
                            } else {
                                "-".to_owned()
                            };
                            parts.push(format!(
                                "{bullet} {}",
                                inline_markdown(item, base_url).trim()
                            ));
                        }
                        parts.push(String::new());
                    }
                    "blockquote" => {
                        let quote = inline_markdown(child_element, base_url).trim().to_owned();
                        if !quote.is_empty() {
                            parts.push(format!("> {quote}"));
                            parts.push(String::new());
                        }
                    }
                    "hr" => {
                        parts.push("---".to_owned());
                        parts.push(String::new());
                    }
                    _ => render_markdown(child_element, parts, base_url),
                }
            }
            _ => {}
        }
    }
}

/// Replace runs of three or more newlines with a single blank line, then trim.
fn collapse_blank_lines(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut newlines = 0usize;
    for ch in text.chars() {
        if ch == '\n' {
            newlines += 1;
            if newlines <= 2 {
                output.push(ch);
            }
        } else {
            newlines = 0;
            output.push(ch);
        }
    }
    output.trim().to_owned()
}

/// Parse HTML into LLM-friendly text.
///
/// Modes:
/// - `text` (default): strip chrome, collapse whitespace.
/// - `main`: keep only the primary article/main content, then collapse.
/// - `markdown`: primary content as lightweight markdown (headings, lists, links).
pub fn html_to_text(html: &str, mode: &str, base_url: Option<&Url>) -> Result<String, String> {
    if !SUPPORTED_MODES.contains(&mode) {
        return Err(format!(
            "Unknown parse_mode '{mode}'. Supported: {SUPPORTED_MODES:?}"
        ));
    }
    let document = Html::parse_document(html);
    if mode == "text" {
        let mut output = String::new();
        plain_text(document.root_element(), mode, &mut output);
        return Ok(collapse_whitespace(&output));
    }
    let root = choose_main(&document);
    if mode == "main" {
        let mut output = String::new();
        plain_text(root, mode, &mut output);
        return Ok(collapse_whitespace(&output));
    }
    let mut parts = Vec::new();
    render_markdown(root, &mut parts, base_url);
    Ok(collapse_blank_lines(&parts.join("\n")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_mode_removes_chrome_and_collapses_whitespace() {
        let html = "<nav>Menu</nav><main><p>Hello <b>world</b></p><script>bad()</script></main>";
        assert_eq!(html_to_text(html, "text", None).unwrap(), "Hello world");
    }

    #[test]
    fn text_mode_separates_adjacent_blocks() {
        let html = "<html><body><h1>Title</h1><p>First</p><p>Second</p></body></html>";
        assert_eq!(
            html_to_text(html, "text", None).unwrap(),
            "Title First Second"
        );
    }

    #[test]
    fn main_and_markdown_modes_select_article_content() {
        let html = "<header>Header text ignored</header><main><h1>Title</h1><p>";
        let html = format!(
            "{html}{} <a href=\"https://example.com/a)\">link</a></p></main>",
            "body content ".repeat(5)
        );
        assert!(
            html_to_text(&html, "main", None)
                .unwrap()
                .starts_with("Title body")
        );
        let markdown = html_to_text(&html, "markdown", None).unwrap();
        assert!(markdown.contains("# Title"));
        assert!(markdown.contains("[link](https://example.com/a%29)"));
    }

    #[test]
    fn markdown_preserves_structure() {
        let html = concat!(
            "<article><h2>Head</h2>",
            "<p>Hello <b>bold</b> and <a href=\"javascript:alert(1)\">bad</a></p>",
            "<ul><li>One</li><li>Two</li></ul>",
            "<pre>let x = 1;\n</pre>",
            "<blockquote>Quoted</blockquote>",
            "<!-- hidden comment --></article>"
        );
        let markdown = html_to_text(html, "markdown", None).unwrap();
        assert_eq!(
            markdown,
            "## Head\n\nHello **bold** and bad\n\n- One\n- Two\n\n```\nlet x = 1;\n```\n\n> Quoted"
        );
    }

    #[test]
    fn markdown_keeps_only_direct_list_items() {
        let html =
            "<article><ol><li>First<ul><li>Nested</li></ul></li><li>Second</li></ol></article>";
        let markdown = html_to_text(html, "markdown", None).unwrap();
        assert_eq!(markdown, "1. First Nested\n2. Second");
    }

    #[test]
    fn markdown_href_allows_only_http_https() {
        assert_eq!(
            safe_href("https://ex.com/a", None).as_deref(),
            Some("https://ex.com/a")
        );
        assert_eq!(
            safe_href("http://ex.com/a", None).as_deref(),
            Some("http://ex.com/a")
        );
        assert_eq!(safe_href("javascript:alert(1)", None), None);
        assert_eq!(safe_href("data:text/html,x", None), None);
        assert_eq!(safe_href("/relative", None), None);
        assert_eq!(safe_href("https://ex.com/a\n) extra", None), None);
    }

    #[test]
    fn main_mode_falls_back_to_body_when_candidate_is_too_short() {
        let html = "<html><body><article>Tiny</article>\n<p>The real body has enough words to be selected as the main content.</p></body></html>";
        let text = html_to_text(html, "main", None).unwrap();
        assert!(text.starts_with("Tiny The real body"), "{text}");
        assert!(text.ends_with("main content."), "{text}");
    }

    #[test]
    fn main_mode_drops_sidebar_and_keeps_article() {
        let html = "<html><body><nav>Site Nav</nav><aside>Related junk</aside><article><h1>Primary Title</h1><p>The real article paragraph with <a href=\"https://ex.com/more\">a link</a>.</p></article><footer>Copyright</footer></body></html>";
        let text = html_to_text(html, "main", None).unwrap();
        assert!(text.contains("Primary Title"));
        assert!(text.contains("real article paragraph"));
        assert!(!text.contains("Site Nav"));
        assert!(!text.contains("Related junk"));
        assert!(!text.contains("Copyright"));
    }

    #[test]
    fn markdown_resolves_relative_links_and_keeps_nested_links() {
        let base = Url::parse("https://example.com/docs/page").unwrap();
        let html = concat!(
            "<article><h2><a href='../guide'>Guide</a></h2>",
            "<p><strong><a href='/book'>Book</a></strong> ",
            "<a href='//cdn.example.com/file'>CDN</a> ",
            "<a href='#section'>Section</a></p>",
            "<ul><li><a href='next'>Next</a></li></ul>",
            "<blockquote><em><a href='?q=rust'>Query</a></em></blockquote>",
            "<p><a href='javascript:alert(1)'>Bad</a><a href='data:text/html,x'>Data</a></p></article>"
        );
        let markdown = html_to_text(html, "markdown", Some(&base)).unwrap();
        for link in [
            "## [Guide](https://example.com/guide)",
            "**[Book](https://example.com/book)**",
            "[CDN](https://cdn.example.com/file)",
            "[Section](https://example.com/docs/page#section)",
            "- [Next](https://example.com/docs/next)",
            "> *[Query](https://example.com/docs/page?q=rust)*",
        ] {
            assert!(markdown.contains(link), "{markdown}");
        }
        assert!(!markdown.contains("javascript:"));
        assert!(!markdown.contains("data:"));
    }

    #[test]
    fn unknown_mode_is_rejected() {
        assert!(html_to_text("<p>x</p>", "bogus", None).is_err());
    }
}
