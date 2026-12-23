# Timing suggestions with language models

WalkEdit runs with the deterministic English parser by default. AI suggestions
are optional. They support one timing change, reset or undo per request. In the ACCAD demo they can also propose one [upper-body style](GENERATION.md) with a strength. The local generator computes poses.

## Try it without SMPL-X

From the repository root, install the demo dependencies.

```bash
python -m pip install -r requirements-demo.txt
python walkedit_app.py --demo
```

Open http://127.0.0.1:7863. Try `Set speed to 1.5x` first. Demo mode
resamples the bundled ACCAD joint positions with linear interpolation.
It provides skeleton playback, foot contact comparison and an edit JSON
download. Use the full app dependencies and a body model for video or
parameter tensor exports. Omit `--demo` for the regular workspace.

## Choose a provider

Restart WalkEdit after changing the environment. The default setting is
`WALKEDIT_LLM=off`. A key alone never enables cloud inference.

### Local llama.cpp

Start a llama.cpp server with a compatible instruction model in one terminal.
The integration was exercised with llama.cpp b6500 and Qwen2.5 1.5B Instruct
Q4_K_M. Obtain model weights separately under the provider's license.

```bash
llama-server -m path/to/model.gguf --host 127.0.0.1 --port 8080 -c 2048
```

In a second terminal run the following command.

```bash
WALKEDIT_LLM=local python walkedit_app.py --demo
```

On PowerShell first run `$env:WALKEDIT_LLM = "local"`, then run
`python walkedit_app.py --demo`. Local requests use the loopback server's
Chat Completions endpoint. No cloud API key is sent to it.

### OpenAI

Set `OPENAI_API_KEY` privately in the server environment, then launch with
`WALKEDIT_LLM=openai python walkedit_app.py --demo`. On PowerShell set
`$env:WALKEDIT_LLM = "openai"` before launching. The default model is
`gpt-4.1-mini`. Override `WALKEDIT_LLM_MODEL` with a Chat Completions model
that supports strict JSON Schema and temperature zero. Usage may incur charges.
Keep the app on localhost as it has no authentication.

## Review and apply

1. Check **Suggest with local AI** or **Suggest with OpenAI**.
2. Type a request such as “Play the first second at half speed” or
   “Make it 20% slower”. Language support and interpretation vary by model.
3. Check the proposed speed, source interval and transition. Choose **Apply**
   to render or **Dismiss** to close the preview. Editing the input hides it.
   Quick buttons and the dedicated Undo button always use the local parser.

Only the current request, edit settings and source span accompany the fixed
instructions and schema. Uploaded clips, tensors, paths and chat history stay
local. OpenAI requests set `store` to false. Provider retention policies still
apply. Failure leaves the previous edit intact. There is no automatic cloud
fallback. Uncheck the option to continue with deterministic commands.

## API and concurrency

`POST /api/sessions/{id}/suggestions` accepts a JSON text field and returns
a proposal ID, description and plan. The provider returns a constrained intent.
WalkEdit resolves percentages against the active speed and validates the result.
A valid response can still misinterpret intent. The server stores the latest
proposal in the session file. Dismiss only closes the browser preview.

`POST /api/sessions/{id}/suggestions/{token}/apply` consumes the saved proposal
under the session lock. A new suggestion supersedes the old one. A local
command invalidates it. A response arriving after session changes is rejected
with HTTP 409. Applying never invokes the provider a second time.
