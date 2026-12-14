# Desktop operator guide

Experimental. The subscription accepted audio in an earlier prototype; only one of three blind tasks was entirely correct. This implementation has been tested with a loopback provider, not validated for live perception. Video defaults to closed. Use your own private Desktop conversation on a Linux host.

## What it does

* **No staging, no conversion, no exact phrase.** In a Hermes Desktop chat, attach an audio or video file the usual
  way (📎 / drag and drop) and ask in your own words, in that message or any later one: "listen to this", "what do
  you think of the song?", "play it again from 1:20", "listen to the second one".
* **The audio goes to the conversation's own model.** The decoded audio goes as `input_audio` into the turn's own user
  message, in that turn's **first** request only. There is no second analyst, no transcription, no summary
  substitute and no fallback model.
* **Formats:** AAC (raw ADTS, including the common `song.aac` with an ID3 tag and cover art in front), MP3, WAV,
  FLAC, M4A/MP4 audio, Ogg, and the soundtrack of MP4, MOV, MKV and WebM. Cover art and tags are dropped; the
  default audio track is chosen; a bounded window (≤ 600 s, ≤ 36 MiB) is decoded to 16-bit PCM WAV in memory.
* **Controls, by asking:** "pause" (nothing is sent until "resume"), "stop" (that file can't be used again until you
  attach it again), "forget it" (the conversation's record is deleted). Your files are never touched.
* **Visible:** every turn where Senses sent, refused or asked ends with a `> Hermes Senses …` line naming what was
  sent (file, length, window, route) or why nothing was. Attaching alone shows "noted …; nothing was sent".
* **Video (closed until the operator opens ONE mode; the two are separate opt-ins, never substituted):**
  * `native` (the model's own loop, `native.py`): "watch this" gives the model, for **this message only**, a fresh
    per-turn handle (`video_id`) for the interval you asked about (or the whole video) and the client `video_read`
    tool. The model chooses the ranges, fps and frame size itself and may seek and re-read; each read comes back as
    frames plus the synchronised audio of exactly that range, paired by `call_id`. Limits: ≤ 60 s, ≤ 32 frames,
    ≤ 4 fps, ≤ 768 px per read; ≤ 8 reads, 128 frames, 240 s of audio per message; ≤ 40 MiB of media per request
    (oldest reads released first). "What happens at 0:42?" on a later message is a new ask with a new handle;
    nothing from an earlier message is replayed. It runs in ordinary Hermes iterations (one model call each): the
    model's `video_read_call` is turned into a call of the plugin's internal bridge tool `senses_desktop_video_read`,
    Hermes runs it (a text receipt only), and the next request of the same message swaps the pair back into the
    native call plus its `video_read_call_output`.
  * `window`: "watch this" sends one adaptive window in that message: your time selection (or the opening minute),
    up to 32 frames each after its timestamp, then the audio of exactly that window.

## What it never does

* No upload just because a file was attached, quoted, pasted, mentioned in an earlier message, or named by
  Hermes-synthesized text (crash auto-continue, notifications, hidden sends). Background reviews, `/btw` and plugin
  forks never carry media.
* No ambient capture, no scanning of earlier messages, no other conversation's files, no paths the user did not
  attach or type: only `@file:` refs in **this** message's typed text that Hermes itself expanded, and only inside
  this conversation's workspace or Desktop's own `attachments/` (never Hermes' caches, uploads, pastes, state, other
  profiles or anywhere else). Hermes' expansion text is not trusted as proof: a forged "📎 … available on disk"
  line (typed or pasted after a fake separator, or inside an attached text file) cannot open a path outside those
  roots.
* No resend on tool-loop follow-ups, retries or later turns unless you ask again. A failed media request is final
  (no retry, no fallback route). Native video reads are replayed only inside the same message's own requests (the
  request is stateless); a new message never sees them.
* No media copies: nothing is written to disk by the plugin except a small per-conversation record (see below).
  History, request dumps, hooks and logs never contain media (the bridge tool's result is a text receipt).
* No slash commands or system-prompt changes. One static tool (the bridge) is registered when Hermes loads the
  plugin; it is never added or removed during a turn. Enabling the plugin never changes a running turn.
* No auxiliary model, transcription or summary in place of the media.
* No time-limited grants: what you attached stays usable in that conversation until you stop or forget it, the file
  changes, or the conversation's id changes.

## What is stored, and where

`<home>/senses_desktop/` (0700; files 0600):

| File | Content |
|---|---|
| `conversations/<hash>.json` | per conversation that attached media: session id, pause flag, up to 8 items (file name, kind, local path, file identity: device/inode/size/mtime, container, duration, track flags, state, send count) and up to 20 short text events. **No media.** |
| `policy.json` | the operator switch: `{"audio": "experimental"|"closed", "video": "native"|"window"|"closed"}`; missing = audio experimental, video closed; unreadable = everything closed; the 0.2.0 value `"video": "experimental"` now reads as video **closed** (audio unaffected): choose a mode explicitly |
| `loaded.json` | pid, time and version of the process that last loaded the plugin (health check) |

A record is bound to its conversation: copied or renamed to another one, it is refused. A file that changed, moved
or was replaced after it was attached is refused ("attach it again") and marked stopped.

## Install (targeted, reversible)

Prerequisites on the Hermes host: `ffmpeg` and `ffprobe` on `PATH`; Hermes v0.23.3 (the seams are pinned by
`tests/seam/test_desktop_seams.py`; re-run the suite after any Hermes upgrade).

0. **Know the home.** `<home>` is the Hermes home (profile directory) the Desktop backend uses, e.g. `~/.hermes`.
1. **Back up** what this touches (plugins directory and config only):
   ```bash
   ts=$(date +%Y%m%d-%H%M%S)
   cp -a <home>/config.yaml <home>/config.yaml.bak-$ts
   tar -C <home> -czf <home>/plugins.bak-$ts.tgz plugins
   ```
2. Disable any earlier Senses plugins and restart the Desktop backend before proceeding.
3. **Copy the plugin** (leave out `__pycache__`):
   ```bash
   cp -r plugin/senses_desktop <home>/plugins/senses_desktop
   ```
4. **Enable and restart.** `hermes plugins enable senses_desktop` (or Desktop → Plugins → enable), then **quit and
   reopen Hermes Desktop**. The restart is needed because the trial's hooks stay wired in a running process until it
   restarts; it is also what makes the new plugin the only Senses middleware, and what loads the bridge tool (on a
   hot enable Hermes defers plugin tools to the next start: audio works at once, native video refuses visibly with
   "the Senses video bridge tool is not available" until the restart). Keep the `senses_desktop` toolset enabled
   for Desktop (plugin toolsets are on by default; with Tool Search on, the bridge is reached through `tool_call`).

## Health verification (no media sent)

```bash
python3 -I -B ops/senses_desktop.py status --home <home>
```

Expect: `Plugin last loaded by pid N … (still running)` with the Desktop backend's pid, `Policy: audio experimental,
video closed`, `Listen trial: not present`. Then, in a **new** Desktop chat on `openai-codex` / `gpt-6.3-astra`:

1. Type `hello`: the reply has **no** `> Hermes Senses` line (inert in ordinary chat).
2. Attach a short file and say only "here's a file": the reply ends with `… noted “<name>” … nothing was sent`.
3. Say "pause", then "listen to it": `… is paused …; nothing was sent`. Say "resume".
4. Live use (sends the file): "listen to it" → `> Hermes Senses sent “<name>” (audio, …) once …`.
   `status` shows `sent 1x` and a `sent` event. Then "forget it": `status` no longer lists that conversation.

## Revoke and roll back

| Goal | Command | Takes effect |
|---|---|---|
| Stop one conversation | say "stop" or "forget it" in it; or `ops/senses_desktop.py forget --home <home> --session <id>` | immediately |
| Stop all audio at once | `python3 -I -B ops/senses_desktop.py policy --home <home> --audio closed` | the next request (no restart) |
| Stop all video at once | `python3 -I -B ops/senses_desktop.py policy --home <home> --video closed` | the next request, including the next request of a native watch already running (no further reads or replays) |
| Forget everything | `python3 -I -B ops/senses_desktop.py forget --home <home> --all` | immediately |
| Stop loading the plugin | `hermes plugins disable senses_desktop` | config only: hooks stay wired (and obey the policy) until Desktop restarts |
| Remove completely | policy `--audio closed`, disable, `rm -r <home>/plugins/senses_desktop`, `ops/senses_desktop.py cleanup --home <home>`, restart Desktop | after the restart nothing of it is loaded |
| Restore the backup | `cp -a <home>/config.yaml.bak-<ts> <home>/config.yaml`; `tar -C <home> -xzf <home>/plugins.bak-<ts>.tgz`; restart Desktop | after restart |

## Promotion path for video (precise; not done)

Video is closed on the real route because G3/G4 (does the endpoint accept and use video input; does a seek on a
later turn work) have never run **for this implementation**. Each mode is promoted on its own; passing one never
opens the other.

Offline evidence for `native` (FIXTURE, the exact production code):
`tests/e2e_fixture/test_e2e_desktop_native.py` (12) and the rehearsal
`timeout 595 bash tests/run.sh probe/desktop_rehearsal.py`. The rehearsal's fixture model knows no answer key and
answers only from bytes on its wire: it reads the audio, finds the click in the delivered WAV, reads frames there,
decodes the delivered JPEG and reports the square's colour and quadrant; turn 2 must read again with a new handle.
Controls: video closed (nothing delivered) and a mismatched key (wrong). Evidence (no media, no paths):
`.scratch/desktop_rehearsal/<ts>/evidence.json`. For `window`: `test_e2e_desktop_video.py`.

1. Before opening a mode for normal use, test in a disposable profile with synthetic stimuli and your own explicitly approved route. Require successful delivery, correct blind answers and negative controls for that mode. A live harness for this version is not included. Never infer live support from the rehearsal.
2. **If and only if that passes for a mode:** `python3 -I -B ops/senses_desktop.py policy --home <home> --video
   native` (or `window`). Effective on the next request, no restart (the bridge tool must already be loaded: a
   restart after install). Revert with `--video closed`.

## Hermes internals this plugin relies on (non-public; pinned by tests/seam)

The plugin uses Hermes' public plugin API (`register_tool`, `register_middleware`, `register_hook`) plus these
installed internals, each pinned by a seam test so a Hermes upgrade fails the suite before the plugin misbehaves:

| Import | Why | Pin |
|---|---|---|
| `agent.transports.get_transport`, `agent.codex_responses_adapter.drops_replay_item_ids` | run Hermes' own Codex preflight on the request copy | S1–S4, D6 |
| `agent.context_references.parse_context_references` | parse the typed `@file:` refs exactly as Hermes does | D2 |
| `agent.file_safety.get_read_block_error` | Hermes' credential deny-list | D5 |
| `tools.terminal_tool.resolve_task_overrides` | this session's workspace (Desktop registers it per task key) for the proper-roots check | D11 |
| `hermes_cli.plugins._delivery_manager` (private) | refuse when another Senses plugin or a later `llm_execution` middleware is loaded | chain check |
| `hermes_cli.plugins._thread_tool_whitelist` (private), `agent.plugin_session_fork.current_turn_origin` | refuse inside background/plugin forks | S15 |
| `agent.relay_runtime.resolve_execution_context` | refuse under Relay managed execution | — |
| `hermes_constants.get_hermes_home` | the profile home for records | D8 |

It does not monkeypatch, rebind or override anything in Hermes (no `override=True`, no core edits); the bridge
tool's name is its own.

Audio stays labelled experimental until a blind discrimination rerun (G2) passes; promotion of audio is a wording
change only, never a capability-table or `allow_unverified` change.

## Limits and residual risks

* **Author identity:** Hermes gives plugins no turn author. Any non-synthesized turn in the conversation counts as
  the user. Use it in your own Desktop chats, not shared bot-relay or hosted-room sessions.
* **Natural wording is heuristic.** Clear requests and clear non-requests are tested; borderline wording may need
  rephrasing ("listen to the song"). Anything ambiguous between several files is asked, not guessed.
* **Conversation id changes** (context compression rotates it) end access in that conversation: the record stays
  under the old id and nothing is sent; attach again. A `/branch` copy never inherits access.
* **Error-path notice:** when the media request itself fails, Hermes shows its own error text instead of the
  notice; `status` records `send_failed`. Hermes applies only the first plugin's output rewrite.
* **Send-time window:** a stop/forget/policy change after the request was built cannot recall bytes already
  leaving. Relay managed execution, a later `llm_execution` middleware and `OPENAI_LOG` debug are refused.
* **Remote/container terminal backends:** Hermes shows the agent a container path for staged attachments; the
  plugin needs the host path and then refuses ("the file is gone"). Local Desktop backends are the tested case.
* **Forged expansion text:** a ref's path comes from Hermes' expansion block, but it must also lie inside this
  conversation's workspace or `<home>/attachments/` (checked independently) and agree with what was typed. A forged
  block can at most point a typed ref at another file with the same name inside those roots. Conflicting blocks for
  one ref are refused. Without a session workspace (Desktop "No workspace"), only staged attachments count.
* **Native video:**
  * The bridge tool is visible to the model in every Desktop chat; calling it directly reads nothing.
  * The bridge must be in the agent's scope: directly, or listed in Tool Search's deferred catalog. A very large
    catalog that omits it makes native video refuse visibly; it never falls back to the window.
  * Within one message, reads made earlier are re-sent on each later request of that message (a stateless API), up
    to the per-request cap.
  * A revocation (policy, stop, forget, file change, pause, route change) takes effect on the next request of the
    message. Bytes already sent cannot be recalled.
  * Shapes follow the public guide. Whether the subscription endpoint accepts `input_video_reference`,
    `video_read_call_output` or the metadata call is unknown until the live gate runs.
