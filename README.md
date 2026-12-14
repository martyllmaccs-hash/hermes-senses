# Hermes Senses

![Hermes Senses: headphones on, feet up in a home cinema](docs/assets/hermes-senses-poster.jpg)

Attach a recording in Hermes Desktop and ask **“What do you hear at 1:20?”** Senses is built to put the sound into the current chat's model input. It doesn't ask another model to listen for you or turn the recording into a transcript.

**Experimental · Linux backend · Hermes Agent 0.23.3 · `openai-codex` / `gpt-6.3-astra` only.** This is an independent community project, not an official Nous release. It never switches your model or billing route.

### What works, and what we know

- **Audio** is experimental and on by default for that exact subscription route when you enable the plugin. Attach AAC, MP3, FLAC, WAV, M4A, Ogg or a supported movie, then ask to listen now or later. Ask again to revisit a passage. No timed grant or magic phrase.
- **Video is off by default.** Native mode lets the model request timed frames and audio, choose sampling density, and seek again. Window mode sends a bounded set of timestamped frames with the matching audio. They are separate opt-ins, never silent fallbacks. Both have only been exercised against a simulated endpoint.
- **Delivery is not understanding.** An earlier audio prototype reached the subscription endpoint, but only one of three blind trials was entirely correct. This release was tested offline with the real Hermes Desktop backend code and a loopback provider. Neither live video support nor reliable perception is claimed.

### Before enabling

Use a private, single-user Desktop conversation with a local Linux backend, FFmpeg and ffprobe on PATH. The plugin runs in the Hermes host process. It reads Desktop attachment references, probes recordings locally and decodes the selected media in memory. **A recognised request sends media to OpenAI through the conversation's existing connection** and can consume your allowance. Intent matching is heuristic, not a separate confirmation dialog. Don't attach sensitive files to a shared chat. No microphone, camera, transcription service, telemetry, self-updater, extra API key or independent background service.

The plugin keeps per-conversation file paths, identity, state and recent event metadata under the profile's `senses_desktop/` directory. **Pause** suspends sending; **stop** requires a fresh attachment; **forget it** removes the Senses conversation record, not the original attachment, chat history or anything already sent. A changed session ID can require reattachment. See [scope, data flow and limitations](docs/DESKTOP.md).

### Install from source

Review the code first. From a checkout on the backend, with the intended profile active, back up its config and plugins. Do not install alongside older Senses prototypes. The following refuses an existing installation:

```bash
set -e
home="${HERMES_HOME:-$HOME/.hermes}"
hermes plugins validate plugin/senses_desktop --install-deps
mkdir -p "$home/plugins"
test ! -e "$home/plugins/senses_desktop"
cp -R plugin/senses_desktop "$home/plugins/senses_desktop"
hermes plugins enable senses_desktop --no-allow-tool-override
```

Restart the **Desktop backend** when idle. Check `python3 -I -B ops/senses_desktop.py status --home "$home"`. To stop sends immediately, run `python3 -I -B ops/senses_desktop.py policy --home "$home" --audio closed --video closed`. To uninstall, disable with `hermes plugins disable senses_desktop`, restart the backend and move the plugin directory out of `plugins/`. See the [operator guide](docs/DESKTOP.md) for cleanup, video gates and rollback.

### Compatibility and tests

The validator flags `/proc/self/fd` access: FFmpeg reads already-opened descriptors, not a user-supplied URL. The plugin uses public registration hooks and middleware and does not patch core. It also reads **non-public Hermes interfaces** for session and fork checks, route formatting, Relay, workspace resolution and middleware ordering. These may break after upgrades. Review the [dependency table](docs/DESKTOP.md#hermes-internals-this-plugin-relies-on-non-public-pinned-by-testsseam) and rerun tests before upgrading.

Use a Hermes source tree with its populated `.venv` (tested with Python 3.14, Hermes `caafe538`, OpenAI SDK 2.54.0). Tests use blank homes, generated media and local simulated responses, not your credentials. The legacy middleware fixture is a marker for coexistence tests only.

```bash
HERMES_SRC=/path/to/hermes-agent bash tests/run.sh
HERMES_SRC=/path/to/hermes-agent bash tests/run.sh probe/desktop_rehearsal.py
```

[MIT license](LICENSE) · AI-assisted development and artwork.
