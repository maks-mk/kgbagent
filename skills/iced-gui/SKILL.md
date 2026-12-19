---
name: iced-gui
description: Build, improve, and debug Rust desktop or cross-platform user interfaces with the Iced GUI framework. Use for Iced application architecture, widgets, layout, styling, async tasks, subscriptions, and version-specific API questions; check the project's pinned Iced version before applying examples.
---

# Iced GUI Development

Use this skill when a task changes an application built with the Rust `iced` crate. Follow the project's existing architecture and visual language unless the user asks for a redesign.

## Workflow

1. **Identify the exact dependency version and features.** Read `Cargo.toml` and, when available, `Cargo.lock`. Resolve the locked version and enabled features; a manifest range such as `0.13` is not the same as a precise pin. Check workspace manifests and feature unification if the dependency is declared elsewhere.
2. **Inspect the nearest working code.** Find the app entry point, state, message enum, update and view functions, theme, and existing widgets. Reuse local conventions and existing components.
3. **Confirm version-sensitive APIs.** Use the project's examples, installed crate source, or version-matched Iced documentation. Treat examples in this skill as orientation, not proof that a call compiles for every release. Iced 0.13 and 0.14 use the function-based application API; older releases differ substantially.
4. **Make the smallest complete change.** Keep state as application data, represent events as messages, render from state, and return effects as `Task` when the project's API supports it. Keep unrelated refactors out of scope.
5. **Check the user-visible behavior and build.** If the user requests implementation, run the narrowest relevant project check when available and report exactly what ran. For UI changes, inspect window resizing, empty/loading/error states, keyboard use, and text overflow where relevant. Do not claim a visual result from compilation alone.

If the version or feature set cannot be established, say which API detail is uncertain and avoid silently upgrading dependencies. Ask only if that uncertainty blocks a safe implementation.

## Architecture

Iced commonly follows an Elm-style update loop:

- **State** holds durable application data and widget state handles such as input IDs where needed; do not store ephemeral widget trees.
- **Message** describes user input and external events. Keep payloads owned when messages must outlive the current call.
- **Update** changes state and returns a `Task<Message>` for effects, or returns `()` in APIs and examples that use the simpler synchronous form.
- **View** derives widgets from current state. Keep it free of application side effects; send intent through messages.
- **Subscription** describes ongoing event streams such as timers or keyboard input. Use it only while the feature is needed and map events to messages.

For Iced 0.13/0.14, simple apps commonly start with `iced::run(update, view)`; apps that need configuration use `iced::application(title, update, view)` and its builder. Confirm exact signatures against the project's version before editing. See [references/iced-recipes.md](references/iced-recipes.md) for short patterns.

## UI design and interaction

Treat design values as project decisions, not framework rules. Follow an existing design system; when none exists, establish a small consistent set of spacing, type, and semantic color tokens and apply them consistently.

- Group related controls, give distinct sections clearer separation, and provide enough window and panel padding for the content to breathe. Adapt spacing to density and available window size instead of enforcing fixed pixel minimums.
- Use a restrained type scale and clear hierarchy. Preserve legibility when the window is narrow or text is localized.
- Prefer the active theme palette where practical. Check text contrast and provide visibly distinct hover, focused, pressed, and disabled states where the widget supports them.
- Make primary and secondary actions visually distinct. Destructive actions should be identifiable and should not be accidentally promoted to the primary action.
- Give forms labels and useful validation feedback. Do not rely on placeholder text as the only label.
- Show intentional empty, loading, success, and error states when those states are possible. Keep layout useful when content grows; use scrolling or responsive composition where appropriate.
- Preserve keyboard navigation and visible focus behavior. Do not communicate status by color alone.

These are design checks, not mandates to redesign a screen that is outside the task.

## Version and feature rules

- Inspect the actual resolved `iced` version before copying an API example. Do not mix Iced 0.12 trait-based `Application`/`Command` examples with the newer function-based API.
- Check enabled crate features before using optional widgets or integrations such as `canvas`, `image`, `svg`, `markdown`, or a particular executor. A widget mentioned in a reference may require a feature.
- Do not assume that `Task::perform` requires enabling Iced's `tokio` feature. The executor and feature requirements depend on the selected Iced version, target, and async dependencies. Check the crate documentation and project's runtime setup; add a feature only when that evidence requires it.
- Check method signatures, widget style callback parameters, `Length` conveniences, and subscription APIs against the target version. These are common sources of minor-version incompatibility.
- Keep examples minimal and internally consistent. Compile a snippet in the project when it is intended to be pasted directly; otherwise label pseudocode and version assumptions.

## Common failure modes to check

- Returning different concrete widget types from branches before converting each branch to a common `Element`.
- Holding references in messages or async results whose lifetimes cannot outlive the call; use owned payloads where required.
- Starting duplicate work on repeated input or leaving loading/error state uncleared when a task completes.
- Running blocking work on the UI executor. Move long CPU or blocking I/O work to an appropriate background mechanism and return its result as a message.
- Applying fixed widths or rigid spacing that clips content at smaller window sizes.
- Styling only the default state while leaving focus, hover, disabled, or error states unreadable.
- Using optional widgets without confirming the matching Cargo feature.
- Copying old `Command`/trait-based examples into a project using the newer `Task`/builder API, or vice versa.

## Quick completion checklist

- [ ] The dependency version and relevant features are known.
- [ ] The change follows the app's current state, message, update, and view conventions.
- [ ] Async effects and subscriptions have clear completion, error, and cancellation/lifecycle behavior where relevant.
- [ ] Layout, text, and interactive states remain usable at expected window sizes.
- [ ] The narrowest relevant build or check was run when requested or appropriate, and its result is reported accurately.

For version-specific snippets and focused recipes, read [references/iced-recipes.md](references/iced-recipes.md) as needed.
