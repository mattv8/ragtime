# Previews, exports and the 3D view

Two read-only operations give the user a picture or a file of the model. Neither changes or saves
the source document.

- `model.preview`: a PNG render. Arguments: `document` (a `doc-N` id or the full path of an open
  document, as in the other operations; optional when exactly one document is open), `view`
  (`isometric` by default, or `front`, `top`, `right`), `width` and `height` (256 to 2048;
  SolidWorks may use the graphics window size instead, and a warning says so). For a drawing it
  renders the sheet.
- `model.export`: a file. Arguments: `document` (as above), `format` (`step`, `stl`, `3mf`, `glb`
  or `native`), `configuration` (optional) and `include_preview` (true to render a preview image
  with the file).

```json
{"operation": "model.preview", "arguments": {"document": "doc-1", "view": "front"}}
{"operation": "model.export", "arguments": {"document": "C:\\Parts\\bracket.sldprt", "format": "step"}}
```

## What the result gives you

`result.artifact` describes the main file: `page_url`, `content_url`, `file_name`, `format`,
`size_bytes`, `expires_at`. For a preview it also has `preview_image_url`. `result.artifacts` lists any
other files, and `result.warnings` may explain a skipped step. The result never contains a local path.

## When to call `model.preview`

- After each build step that changes the geometry, so the user sees design progress. Ragtime chat
  shows the image in the conversation, and the model sees the latest preview image too.
- Start with `isometric`. Use `front`, `top` or `right` when the user asks about a profile, a hole
  position or a dimension.
- Do not call it again for the same model state. If nothing changed, the picture is the same.

## When to call `model.export`

- At milestones: a finished part, an approved assembly, or when the user asks for a file. Not after
  every step.
- `step` for exchange with other CAD systems. `stl` or `3mf` for printing or meshes. `glb` for fast
  3D viewing.
- `native` gives the SolidWorks file itself. A part or drawing comes as a copy of its file. An
  assembly comes as a `zip` with the assembly and the files it references, in the same folder
  structure.
- Drawings support only `native` and `model.preview`. Any other format returns `invalid_arguments`.
- Assemblies support `step`, `3mf`, `glb` and `native`, not `stl` (SolidWorks writes one STL per component).
- The document must be open. In attach mode, the user must have it open. In background mode, open it
  with `document.open` first.
- Files are kept for 7 days (`expires_at`). After that the link stops working; export again if the
  user still needs the file.
- A file over 100 MB is refused. Export a part on its own, or ask the user what to leave out.

## Errors

- `export_failed`: SolidWorks could not write that format, for example `glb` or `3mf` on an older
  SolidWorks. Try `step`, or `stl` for a part.
- `preview_unavailable`: SolidWorks could not render a picture, often in background mode. Export a
  file instead, or ask the user to open the model in attach mode.
- `artifact_too_large`: over 100 MB. `artifact_transfer_failed`: the file could not be copied to
  Ragtime or failed its check. Report it. Do not rerun SolidWorks for it automatically; a deliberate re-export may reuse the derivative if it is still available.

## Telling the user

- In Ragtime chat, give the user the model page or card with the 3D view, file facts and download.
  In MCP, give the absolute `ResourceLink` when present, not a relative `page_url` as a universal link.
  Downloads and the 3D view need Ragtime sign-in, so say so.
- Do not paste file paths or `content_url` values into the answer. Say that the link or the card in
  the chat has the file.
- If a preview or link says it has expired, say so and export the file again.
- Clients outside Ragtime chat may show the picture inline and offer the link instead.
- Do not call `model.preview` or `model.export` in an automatic retry loop. Distinct configurations and
  deliberate recovery are separate calls; repeat a preview when the model state changed.

## Exterior STEP of retained geometry (guided pilot)

Use this for an exterior STEP of a model whose retained bodies a plain `model.export` does not deliver. It is a
guided pilot, not an operation. A production run on SolidWorks 2024 SP5 with scripts enabled was a demonstration,
not qualification, even for that sample. Do not add a CAD script from memory.

1. Resolve the exact vault file and configuration first. Ask only if still ambiguous; one resolved configuration needs
   no question.
2. Check `status` for `scripts_enabled` and load `solidworks-scripts`; the derivative requires `script.run`.
   If scripts are disabled, stop and explain the prerequisite. Confirm the background instance is owned by the
   SolidWorks agent. In attach mode, or with a user's document open, stop: do not reuse it.
3. Open the source read-only with `document.open`. Confirm the returned read-only flag, file path and configuration match
   step 1. Carry the returned instance ID to `script.run` as `arguments.instance` in the operation arguments, not in
   the script's nested payload. Within that instance, re-identify the exact read-only source path and active
   configuration; reject any drift. Never save, rename or change the source.
4. Build a new standalone part in the work folder using `script.run` on that instance, with the retained bodies copied as B-rep at their placement.
   Keep glass-visible and uncertain geometry; do not infer concealment from hidden or suppressed status or one view.
   Capture excluded occurrences and the reason for each exclusion; validate the retained body count against the
   identified retained geometry. An unresolved retained body fails the derivative. Determine the impact of each
   missing saved reference on retained geometry; if it affects retained geometry or its impact is unknown, fail.
   Never treat a failed copy as editable or drop required geometry to pass.
5. Open the derivative while the source remains available. Before publishing, compare available retained geometry
   counts, placement transforms, units and bounds between source and derivative where supported. Stop on mismatch;
   report checks that could not be performed.
6. Export `step` with `model.export`, targeting the derivative's exact returned `document_id`, not the active document.
   The artifact is immediately available through chat or MCP. If the user requires verification before anything is
   downloadable, stop before `model.export` unless verification already happened on an unpublished output through a
   supported workflow. Reimport only when a supported import tool exists; `document.open` rejects `.step`. Compare
   count, positions, units and bounds where supported. If reimport detects a mismatch, withhold the link and report
   failed; explicitly label the already available artifact failed and do not use it. Omitting the link does not retract
   the artifact. If no supported import tool exists, report reimport as **not performed**, not passed.
7. Close the source with `document.close` and close the derivative in a finally step, even if derivative creation,
   comparison or export fails.
8. Say in the reply that native feature history and structure are not preserved and appearances may be lost.
9. Make no PDM change to the derivative or the source.

One derivative per distinct model and configuration, serially on one host. Report each as ready or failed on its own.

Delivery: use the authenticated model page in Ragtime chat and the absolute MCP `ResourceLink` when present in
bring-your-own-harness (BYOH) clients. If no full address is available, instruct the user to sign in at the issuing
Ragtime site and relay the validated relative artifact page path if present, labeled relative to the issuing site.
Do not guess the host or paste a relative URL as a universal link. Ask once only if the user cannot use this route or
asks for another destination. Do not promise a route the tool does not offer.

Tell the failures apart:

- CAD conversion or export failure (`export_failed`, `solidworks_error`): the STEP was not produced. Report the reason;
  do not retry in a loop.
- Handoff (`artifact_transfer_failed`): no downloadable artifact is available. Report `error.details.phase` when
  present, including transfer, verification or storage failures. Do not rerun SolidWorks automatically; a deliberate
  re-export may reuse the derivative if it still exists.
- Limit (`artifact_too_large`, over 100 MB): report the limit; include the file size only when the result gives it.
- Access (`scripts_not_allowed`, `write_not_allowed`, `document_not_found`, sign-in): report what an admin or the user
  can change, using `error.details`.
- Expiry: the link stops working after 7 days. Export again only if the user still needs the file.
