# Accessibility

Format follows [ACCESSIBILITY.md](https://github.com/mgifford/ACCESSIBILITY.md).

## Project information

- **Project:** FlightSense AI, web tester (`app/frontend`) and API (`app/backend`)
- **Owner / contact:** Matthew Walker, via GitHub issues on this repository
- **Target standard:** WCAG 2.2 Level AA
- **Stretch goal:** WCAG 2.2 AAA contrast (7:1) for body text
- **Conformance status:** Partially conformant, self-assessed. No third-party audit.
- **Last reviewed:** 2026-12-09

## Commitment

The page is a class project, but it is meant to be usable by keyboard, screen reader and low-vision users. Accessibility defects are treated as bugs, not polish.

## Scope

- **In scope:** the React page at `app/frontend` (Ask and Weather alerts tabs, result card, browse-flights form).
- **Out of scope:** the Colab notebook, the Python API's JSON (not a user interface), teammates' notebooks, the presentation deck.

## Implementation requirements (what the page does)

- Landmarks: one `<main>`, a skip link as the first focusable element, an `<h1>` and hidden `<h2>`/`<h3>` for the result and its reasons.
- Native controls only: `<button>`, `<input>`, `<select>`, `<details>`. Tabs follow the ARIA APG tabs pattern (`role="tablist"`, arrow keys, Home/End, roving tabindex).
- Every input has a label (`<label>` or `.sr-only` label plus `aria-describedby` hint).
- Visible focus on every control: 3 px `#ffd166` ring via `:focus-visible` (11:1 on the background, 3.6:1 on the accent), never removed. Forced-colors mode gets a `CanvasText` ring.
- Pointer targets at least 44 × 44 CSS px for buttons, inputs and tabs.
- Contrast on the dark theme: white on background 13.9:1, silver secondary text 7.6:1 on cards, accent button text 6.2:1, status text on its tile ≥ 7:1.
- Meaning never by colour alone: risk level is written out ("moderate risk"); ▲ ▼ markers carry hidden text ("Increases risk").
- Dynamic updates: server state and "working" messages use `role="status"` (polite); errors use `role="alert"`. When a result arrives, focus moves to the result card.
- Motion: only 160 ms colour transitions, disabled under `prefers-reduced-motion: reduce`.
- Reflow: single column; at ≤ 560 px the ask box stacks and the result tile stacks above its text.
- Text can be resized to 200% without loss; no fixed heights on text containers.

## Testing and validation

- **Automated:** axe DevTools or Lighthouse accessibility audit on the home page and on a result (e.g. the "Stormy day" example). Target: no AA violations.
- **Manual, each release:** Tab through the page (skip link → tabs → question box → Ask → examples → browse → result), arrow keys on the tabs, Enter and Space on all buttons, zoom to 200%, 320 px width.
- **Assistive technology tried:** NVDA + Chrome on Windows (owner's machine). Not yet tested: JAWS, VoiceOver, TalkBack.

## Reporting a barrier

Open a GitHub issue with the page, what you tried, the browser and assistive technology, and what happened. Expect a reply within a week during the course; best effort afterwards.

## Severity

- **Blocker:** a task cannot be completed with keyboard or screen reader (e.g. result not reachable).
- **Major:** completable only with a workaround (e.g. unlabeled control, lost focus).
- **Minor:** friction (e.g. verbose announcement, small target).

## Known limitations

- The Inter web font loads from rsms.me; if blocked, the page falls back to the system font (no functional impact).
- The Weather alerts result list is announced by count only; individual alerts are read in order.
- Dynamic and Single-LLM answer modes need Gemini on the server and are hidden otherwise.
- No light theme yet; `color-scheme: dark` is declared so form controls match.

## Maintaining this file

Review when the page's controls change or at least once per term. Updated by the owner; AI-assisted edits are reviewed by a person before merge.
