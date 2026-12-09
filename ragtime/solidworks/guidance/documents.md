# Documents, properties and mass

## The `document` argument

Most operations take `document`. It accepts either:

- the `document_id` from `documents.list` or `document.open` (for example `"doc-1"`), or
- the full path of a document that is already open (for example `C:\Parts\bracket.sldprt`).

If you get `document_not_open`, call `document.open` with the path first.

## Operations

**`documents.list`** (paged, no arguments). Open documents in every instance. Key items:
`document_id`, `title`, `path`, `type` (`part`, `assembly`, `drawing`), `active_configuration`,
`opened_by_host`, `read_only`, `modified`.

**`document.open`** `path` (required), `configuration` (optional). Returns the document item.
`path` must be an absolute local drive path ending in `.sldprt`, `.sldasm` or `.slddrw`.
The document is opened read-only and silently. A missing file gives `document_not_found`;
UNC or relative paths give `invalid_arguments`.

The result adds `load_warnings`, the names of the SolidWorks open warnings (for example
`references_not_found`; `[]` when there are none), and `missing_references`, up to 50 referenced
paths that are not on disk. A document with missing references still opens. Read both before you
trust a mate or component list.

**`document.copy`** `document`, `include_references` (default true). A full copy
(`include_references` true) takes the exact saved local path of a closed source, for example
`C:\Parts\bracket.sldprt`, and needs a cold SolidWorks session that the SolidWorks agent owns, with no
documents open (not attach mode). A top-only copy (`include_references` false) takes an open document
(`doc-N` or its full path) and copies only the top file; its references still point at the original
files, and `warnings` notes unsaved changes the copy leaves out. Copies go into a new folder under the
work folder (`<work folder>\copies\<id>\`) and return
`{folder, path, files, count, files_truncated, warnings, references_verified}`. `path` is the copy of
the top file; `files` lists each `source` and its copied `path`, at most 50 entries (`files_truncated`
says when there are more; `count` is every file). More than 500 files fails with `result_too_large`.
Copies older than 7 days are removed automatically.

A full copy is verified within this envelope:

- SolidWorks 2024 SP5 (revision 32.5.0), with its options for loading and finding referenced files
  at the qualified settings (the refusal names the option);
- at most 500 files, every referenced file present on this machine;
- every component resolved (not suppressed, lightweight, virtual or SpeedPak);
- every file with one configuration and no design table; no Toolbox parts;
- parts without external references (derived, mirrored or in-context parts are refused);
- each file's saved references equal to the references SolidWorks finds when it searches for them
  (a stale path that resolves to another file with the same name is refused).

The source is never opened. The copied files are opened read-only in a cold session and must load from
the copy without errors or warnings. The one allowed warning is the sharing warning SolidWorks raises
because the SolidWorks agent keeps the copied files locked against writing; every referenced file
must then be loaded read-only. Most failed checks refuse the copy with `solidworks_error` and a
reason that names the file, option or session and the condition (for example "design table"); more
than 500 files gives `result_too_large`, and a passed deadline gives `operation_timeout`. Report the
reason and do not use the copy. An `operation_timeout` with `details.outcome` `unknown` names the copy
`folder` whose receipt may or may not exist: do not use that copy; start a new full copy.

Some guarded copy failures return `solidworks_error` with `error.details.reason`, `phase` and `file`:
`reason` is one of `drive_unavailable` (the named drive is not ready), `drive_not_fixed` (not a fixed local drive),
`missing_file`, `access_denied`, `sharing_conflict` (another process holds the file), `unsafe_path` or `read_failed`.
`phase` is `source_guard` (the saved source) or `copy_guard` (a file being copied). `file` is the file name; `path`
appears only when it is a safe local path. Fields may be absent; report the message and quote the reason and file as
data when present. Other failures may also carry details. Do not copy the file by hand or retry in a loop.

`references_verified: true` means every check passed. It comes with a one-use receipt,
`.ragtime-verified-copy.json`, in the copy folder, which `OpenVerifiedCopy` needs (see `scripts`). The
receipt is written only after the copy result is accepted. `OpenVerifiedCopy` edits assembly copies
only.

For repair, require a full copy whose result explicitly reports `references_verified: true`. If the
field is missing or false, use the result for diagnosis only: do not edit it or use the repair flow to
add or check out files in PDM. See `repair-assembly`.

**`document.close`** `document`. Closes a document the SolidWorks agent (the Ragtime program on the
Windows machine) opened (`opened_by_host` true) and returns `{closed: true}`. It never saves. Use it
when you are finished, because background instances hold a licence. Documents the user opened are
refused with `invalid_arguments`.

**`model.summary`** `document`. One call to see what the model is. Key fields:
`type`, `title`, `active_configuration`, `configuration_count`, `feature_count`,
`features_with_errors`, `features_with_warnings`, `material`, `custom_property_count`,
`needs_rebuild`, `units`. Parts also have `solid_body_count`; assemblies have `component_count`,
`mate_count` and `missing_component_count` (components whose file is not on this machine). Read this
before any large listing.

**`configurations.list`** `document` (paged). Items: `name`, `is_active`, `description`, `parent`.

**`properties.get`** `document`, `configuration` (optional; omit for file-level properties).
Result: `{scope, properties: [{name, type, value, resolved_value}]}`.
- `value` is the property as stored in the file, which may be a formula or a reference.
- `resolved_value` is the value SolidWorks computes for it. Quote `resolved_value` to the user
  unless it is empty, then fall back to `value`.
- File-level properties (no `configuration`) are the document's own. Configuration properties
  override them for that configuration, so call once per configuration when they differ.

**`equations.list`** `document` (paged). Items: `index`, `equation`, `value`,
`is_global_variable`, `suppressed`. Equations are the model's named relations between dimensions.

**`mass_properties.get`** `document`. Result: `mass`, `volume`, `surface_area`, `density`,
`center_of_mass` ([x, y, z]), `principal_moments` ([3]), `moments_of_inertia` ([9]), `bounding_box` ([6], optional), `units`. Mass is kilograms, volume cubic metres,
area square metres, density kg/m^3, lengths metres. Convert for the user, for example
grams, cubic centimetres, or mm for the centre of mass.

## Recipes

**What is this part made of, and how heavy is it?**
1. `documents.list` or `document.open` to get a `document_id`.
2. `model.summary`: check `material`, `solid_body_count`, `needs_rebuild`.
3. `mass_properties.get`: report `mass` (kg) and `density`. If `mass` is missing or zero,
   say the model may need a rebuild or contains no solid body, and do not guess.

**Which configurations exist?**
1. `model.summary` for `configuration_count` and `active_configuration`.
2. `configurations.list` for the names, the active flag and each `description`.

**Read the custom properties for the BOM.**
1. `properties.get` with no `configuration` for file-level values.
2. For each configuration in `configurations.list`, call `properties.get` with
   `configuration` set to its `name`. Build one row per configuration, using `resolved_value`.
3. Report the properties that differ between configurations, and mention which values were
   taken from file-level properties.
