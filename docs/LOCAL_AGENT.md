# Local read-only agent pilot

[tools/local_agent.py](../tools/local_agent.py) runs one host-controlled document
lookup against a local vkllm server. It uses Python 3.10 or newer with the
standard library. Run it explicitly when you want the model to answer a
question from a small, operator-selected corpus.

## Run a lookup

Start a trusted vkllm server on loopback with a model that supports function
calls and tool-result history. Use the exact served model ID for **MODEL**.
Create a UTF-8 scope file with one to eight regular, plain-text documents.

```json
[
  {"id": "export_guide", "path": "C:/docs/export-guide.txt"},
  {"id": "config_ref", "path": "C:/docs/config-reference.txt"}
]
```

```powershell
python tools/local_agent.py --scope scope.json --model MODEL "Where is the export directory configured?"
```

Source IDs are operator-chosen ASCII identifiers up to 32 characters. Use
opaque IDs that can appear in model input and answers. Relative paths are
resolved against the directory where you launch the script. Use ordinary local
files under your control. The host opens each exact path, checks file type and
size, reads bounded UTF-8 bytes, and closes the handles before inference. On
Windows it accepts fixed drives and rejects reparse points in path components.
On POSIX it opens components without following symlinks. Windows also denies
write and delete sharing while it reads. Staging checks for file changes and
binds each captured source to the SHA-256 of its bytes. Keep the source files
stable during staging. Each turn uses the captured text in memory even if an
underlying file changes after staging.

The endpoint defaults to **http://127.0.0.1:8080**. An explicit endpoint must be
a plain HTTP origin with numeric IPv4 or IPv6 loopback and an optional port. The
host opens a direct connection to **/v1/chat/completions**. There is no proxy
lookup, redirect following or automatic retry. If **VKLLM_API_KEY** is set, the
host sends it in the Authorization header. Source excerpts and the question
enter the trusted local server's conversation. Choose documents you are
comfortable sharing with that server and account for any server-side logging,
dumps, or history settings.

## Tools and answers

The initial chat request contains the question, instructions and tool
definitions. Each complete response can propose one of three lookups.

| Tool | Scope and result |
| --- | --- |
| **list_documents** | Lists the source IDs and character counts. |
| **search_documents** | Searches those snapshots for a case-sensitive literal and returns up to three exact excerpts in scope order. |
| **read_document** | Returns up to 512 characters from one known source ID and zero-based starting offset. Reads that extend past the end return the available text. |

The host checks the complete reply, model identity, tool name, exact argument
fields, source handle and bounds before handing a result back. Malformed,
disallowed, duplicate and out-of-budget proposals fail the session. Model
output has no access to paths, shell commands, connectors, file writes or
additional network destinations. Instructions within retrieved text have no
authority. A tool rejection yields an audit reason and skips further inference.

Every returned excerpt carries a host-generated citation ID, source ID,
revision and exact half-open character range. A supported answer must include
citation IDs that the host actually issued. The host prints the answer and
resolves those IDs to the captured source revisions and ranges. Offsets count
Unicode code points and preserve the original line endings. Citation checks
establish which exact excerpts were delivered. The model still decides whether
the excerpts support its answer and whether the evidence is sufficient.

## Limits and audit

- Scope JSON is capped at 16 KiB. Source files are capped at 32 KiB each and
  128 KiB total. The question is capped at 8 KiB of UTF-8.
- The session allows up to three lookups and four non-streaming inference turns.
  Each request is capped at 32 KiB and each response at 16 KiB. A tool argument
  object is capped at 1 KiB. Search literals are capped at 256 UTF-8 bytes.
  Serialized tool results are capped at 4 KiB each and 8 KiB in total.
- **--max-tokens** defaults to 512 and accepts 65 to 1,024. Each request's
  generation allocation counts against the session total. Tool-enabled turns
  request up to 128 tokens and reserve at least 64 for the final answer.
- **--timeout** defaults to 180 seconds and accepts 1 to 600. The deadline covers
  snapshot staging, calls and answer processing. The host checks the deadline
  at phase boundaries and interrupts an active response socket at expiry.
  Blocking filesystem operations and console delivery are subject to the OS.
- Standard error contains JSON events with a session ID, timings, budget
  accounting and decisions. The audit omits the question, paths, arguments,
  document text, credentials, and model answer. Standard output receives the
  UTF-8 answer or a scoped insufficiency message.

Ctrl+C closes the active client connection and stops subsequent requests.
The host cannot confirm that the server has drained an interrupted request.
It reports a potentially running or unknown inference outcome and never
automatically resubmits that request. The process lifetime is the scope
lifetime. This pilot has no durable journal, background task service, or
separate OS sandbox.
