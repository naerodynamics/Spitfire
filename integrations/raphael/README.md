# Raphael Research · 0.2.1

A standalone VS Code sidebar for Millet Z on Spitfire. It makes direct HTTP requests to your existing Millet bridge. It has no Copilot dependency, starts no containers, and leaves your Scout profiles alone. It is intended for a trusted Fedora host or Linux Dev Container with a trusted local bridge network.

## First flight

1. Start your usual Millet server and thinking bridge. Use the Field relay only if you want that separate instrumentation.
2. Open the NAERO workspace. Run **Extensions: Install from VSIX...** and choose the VSIX. In a Dev Container, ensure Raphael Research is installed in the container. Reload if prompted.
3. Run **Raphael: Open Research** or click the feather. Pick a bridge from the top left. Container presets use millet4-thinking on 17013 or millet4-vscode on 17012. Host presets use 127.0.0.1 on those ports.
4. Click **Key** and enter the existing 48-character bridge key from ~/.local/share/millet-q4/vscode.key on the host. Keep it out of chat. VS Code SecretStorage holds a key for each host/container pair. Use **Raphael: Forget Bridge Key** to remove the selected pair's key.
5. Click **Test**. This checks model discovery only. Switch the tool count to zero and ask for a short reply to verify streaming. Switch back to four and ask “Read mod/naero/p45build.lua. Which early returns write to ability[key]? Cite lines.”

A DNS error on a container preset means the extension host could not resolve the bridge name. Check the selected preset, running bridge and shared Podman network. HTTP 401 means check the key. For a reasoning-only response try Standard if that bridge is running. The Thinking preset requests a 2048-token reasoning budget. Actual support depends on the bridge and template.

## Research boundaries

- Four tools by default. List a directory, find a literal path substring, search literal text and read up to 120 lines. Searches are bounded and may miss results. Disk reads see saved files in the first workspace folder. Use **+ Selection** for unsaved edits and review the draft before sending.
- Tools skip symlinks, hidden paths, common build directories and some sensitive filenames. They deliberately include supported Git-ignored source for the upstream tree. These filters cannot detect all secrets. Only enable tools in trusted folders whose contents you can send to the bridge. Explicit selections can include text outside the folder.
- Zero tools omits the tool definitions and blocks dispatch. Changing tools or bridge clears the chat. Each new extension session defaults to four tools. No edit, shell, other agent or web tools. This setting applies only to Raphael.
- Requests include your prompt, Raphael instructions, previous turns and retrieved evidence. HTTP is unencrypted. Use only a trusted local network. Chats stay in memory unless you save them. Your bridge or relay may log independently.
- One active request per panel. Up to five tool rounds, eight calls per question, eight completed turns and a 62,000-byte serialized message guard. Start a new chat at the limit. No automatic summaries. Stop cancels the client request and excludes partial turns from the model history. Server cancellation depends on the bridge.
- Panel timings describe individual requests. Server counters are available only when forwarded. The Scout marker belongs to the separate Copilot profile and is unnecessary here.

## Source

Run `node --test test/*.test.js` with Node 20 or newer. Tests use a loopback mock bridge and temporary files. For a development session open this folder in VS Code and launch an Extension Development Host. Package with `vsce package --no-dependencies --allow-missing-repository --skip-license`. No runtime npm dependencies.

Use **Copy message** below a response to copy the original Markdown without statistics or tool events. **Copy code** copies only the fenced block contents. Clipboard writes use the VS Code clipboard API on click.

### 0.1.2

File-scoped literal search is supported. The activity log shows calls used out of eight. At the research limit Raphael asks for a final answer with the tools disabled. An unparsed tool request or over-budget batch can trigger one extra answer-only request to the same bridge with the existing transcript. Raphael never executes text markup. A failed retry reports an incomplete turn. With tools off there is no retry.

### Sessions in 0.2.0

After a completed reply choose Sessions → Save as new session. Further completed questions and answers in that session autosave. New chats start unsaved. Reopen the same workspace and select Sessions → title → Resume. Resume restores the tool setting and uses the currently selected bridge. No model request is made until you send. Select Delete to remove a saved copy. Deleting the open session leaves the in-memory chat open until New.

Local VS Code workspace state is plain text outside your repository. Saved prompts include selections, and replies can quote files. Avoid saving sensitive content. Raw tool results, intermediate messages, metrics, drafts, failed turns and bridge credentials are excluded. Restored chats should recheck the source. Up to 20 named sessions per first workspace folder, 160,000 bytes per record. The eight-turn limit still applies. Workspace storage may be lost when the environment is removed.

### Composer sizing

Drag the top grip up to expand the question box and down to shrink it. Double-click to reset. With the grip focused, use Up or Down for 20-pixel increments, Home or End for the size limits, and Enter to reset.
