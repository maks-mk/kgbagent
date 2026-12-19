# Iced recipes for 0.13 and 0.14

Use these snippets as starting points only. Confirm the project's exact version, target, and enabled features before copying them. Prefer an equivalent pattern already present in the project.

## Function-based application

The simple function-based entry point is suitable when the app needs no builder configuration and its state can be initialized by the API:

```rust
use iced::widget::{button, column, text};
use iced::Element;

fn main() -> iced::Result {
    iced::run(update, view)
}

#[derive(Default)]
struct State {
    count: i64,
}

#[derive(Debug, Clone, Copy)]
enum Message {
    Increment,
}

fn update(state: &mut State, message: Message) {
    match message {
        Message::Increment => state.count += 1,
    }
}

fn view(state: &State) -> Element<'_, Message> {
    column![
        text(state.count),
        button("Increment").on_press(Message::Increment),
    ]
    .spacing(12)
    .padding(16)
    .into()
}
```

Use `iced::application(title, update, view)` when configuring the window, theme, subscriptions, or initialization. Builder methods and initialization signatures can vary; check the matched release docs.

## Async task and explicit result handling

Return a task from `update` to perform asynchronous work without blocking the UI. Model success and failure explicitly so the view can present both states and retries can reset them.

```rust
use iced::Task;

#[derive(Debug, Clone)]
enum Message {
    Load,
    Loaded(Result<String, String>),
}

fn update(state: &mut State, message: Message) -> Task<Message> {
    match message {
        Message::Load => {
            state.loading = true;
            state.error = None;
            Task::perform(fetch_value(), Message::Loaded)
        }
        Message::Loaded(Ok(value)) => {
            state.loading = false;
            state.value = Some(value);
            Task::none()
        }
        Message::Loaded(Err(error)) => {
            state.loading = false;
            state.error = Some(error);
            Task::none()
        }
    }
}

async fn fetch_value() -> Result<String, String> {
    // Call the project's async service and convert its error to an owned value.
    Ok("loaded".to_owned())
}

struct State {
    loading: bool,
    value: Option<String>,
    error: Option<String>,
}
```

The future and result must satisfy the target API's ownership and thread-safety bounds. Use the executor configured by the app; do not add a runtime feature by guesswork. Prevent duplicate requests or stale responses when the product behavior requires it.

## Subscriptions

Use a subscription for ongoing streams, not one-shot operations. Gate it on the state that requires it so it stops when no longer needed.

```rust
use iced::time::{self, Duration};
use iced::Subscription;

fn subscription(state: &State) -> Subscription<Message> {
    if state.running {
        time::every(Duration::from_secs(1)).map(|_| Message::Tick)
    } else {
        Subscription::none()
    }
}
```

Availability and runtime support for time streams depend on the build configuration and target. Verify them in the version-matched docs.

## Layout and styling

Use `row![]`, `column![]`, and `container(...)` to compose widgets. `.spacing()` separates siblings; `.padding()` adds space inside a widget. `Fill`, `Shrink`, `Center`, and numeric lengths are convenient APIs, but confirm imports and accepted types in the target version.

When a built-in theme is used, derive custom colors from its palette when possible so the UI remains coherent across themes. Style callbacks and status enums are version-sensitive; consult the local version docs rather than copying a callback signature blindly.

For responsive layouts, base the composition on available space or allow content to wrap/scroll. Avoid assuming a desktop window always has the sample width. Test long labels and translated text where the app supports them.

## Features and optional widgets

Check the exact crate's feature list in the lockfile-resolved source or versioned docs. Optional widgets and integrations may require features. Common examples include `canvas`, `image`, `svg`, and `markdown`; available names and defaults can change between releases.

Async support is not synonymous with the Tokio feature. Determine whether the app uses Iced's default executor or an explicitly selected executor, and check the runtime requirements of libraries such as HTTP clients or databases for the actual native or web target. Add only the features and runtime dependencies the app needs.

## Version mismatch triage

When an example does not compile:

1. Read the exact resolved `iced` version and enabled features.
2. Locate the same API in that release's docs or crate source.
3. Compare the application entry point, update return type, style callback, and widget method signatures.
4. Check target-specific cfgs and executor selection.
5. Adapt the example to local conventions; do not upgrade the crate just to make a snippet compile unless the task calls for an upgrade.
6. Run the narrowest project check and report unresolved incompatibilities precisely.
