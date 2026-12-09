# Scripts: C# 5 syntax to avoid

Do not use `$"…"` string interpolation, `?.`, `nameof`, expression-bodied members,
`out var`, auto-property initializers, `using static`, tuples, or pattern matching.
Scripts compile as C# 5 against the assemblies shipped with the SolidWorks agent (the Ragtime program on the Windows machine).
Source is limited to 16 KB UTF-8; keep scripts small; split big jobs into several runs.

Use `public static class RagtimeScript` with `public static object Run(ScriptContext ctx)`.
The context exposes `App` (the SolidWorks application), `Arguments` (a JSON object),
`WorkFolder`, `Log(string)`, `NewWorkPath(string)` for a unique work-folder path,
and `DefaultTemplate(int)` to find an installed template or return null.
Activate the target document with `ActivateDoc3` before sketch or feature calls.
Use silent options and never show dialogs. Return plain JSON values, never SolidWorks
objects. Prefer bulk APIs for heavy work to avoid excessive COM calls.

Scripts are not sandboxed; they run with the permissions of the Windows account the SolidWorks agent runs as. Content protection
reviews each script when enabled; surface-level protection may review the call as well.
If a script times out, it may have partly changed open documents: re-read with
`documents.list` before retrying. Compile errors include line, column and code; common
modern-syntax errors include a C# 5 hint. Check the indicated source line.
Run time is limited by the tool's timeout setting (default 100 s) and by 600 s, whichever is lower.
The script gets at least 15 s less than the requested timeout, kept for the connection and the cleanup afterwards.
Compiling and attaching come out of what is left, and a cold SolidWorks start costs about 10 s more. Request at
least 30 s (`timeout` 30 leaves roughly 10 s for `Run`); shorter requests are refused with "Not enough time remains".

Send `timeout` at the top level, beside `operation`, never inside `arguments`. `arguments` of `script.run` takes only
`source`, `purpose`, `arguments` and `instance`. A larger `timeout` is clamped to the tool's configured maximum (default
100 s), and `script.run` never runs longer than 600 s. Example call (the script only logs and returns a value):

```json
{
  "operation": "script.run",
  "arguments": {
    "purpose": "Confirm that a script request reaches the SolidWorks agent",
    "source": "using Ragtime.SolidWorks.Scripting;\n\npublic static class RagtimeScript\n{\n    public static object Run(ScriptContext ctx)\n    {\n        ctx.Log(\"Script started.\");\n        return \"ok\";\n    }\n}"
  },
  "timeout": 60
}
```

Build flow: run the script, save into `work_folder`, then use `pdm.file.add` and
`pdm.file.checkin`. Do not call PDM APIs directly from scripts.

For design revisions, variants or repair of an existing verified copy in `work_folder`, scripts can
opt into `ctx.OpenVerifiedCopy(path)` for read-write access. Initially it supports assemblies and writes only the verified
top document; it owns opening, closing, and the rebuild and one save attempt of the top assembly only. Edits that
need components or subassemblies rebuilt are outside this flow. Follow the full-copy gate and
examples in `repair-assembly`: a fresh copy must report `references_verified: true` and have a valid
receipt; a refused copy means stop at diagnosis. Never save a file under a vault view or over a source file. Do not automatically retry a failed
or uncertain save. A top-only copy cannot carry dependencies.

This helper is optional and adds no prerequisite to read-only inspection, new-model creation or
unrelated `script.run` scripts. Scripts are not sandboxed and the helper does not constrain other APIs.

When scripts are off, `script.run` is refused with `scripts_not_allowed`. Read `error.details`, tell
the user what an admin can change, and do not retry.

## Example: 20 × 30 × 10 mm block

```csharp
using System;
using Ragtime.SolidWorks.Scripting;
using SolidWorks.Interop.sldworks;
using SolidWorks.Interop.swconst;

public static class RagtimeScript
{
    public static object Run(ScriptContext ctx)
    {
        string template = ctx.DefaultTemplate((int)swDocumentTypes_e.swDocPART);
        if (template == null) throw new InvalidOperationException("No part template found.");
        ModelDoc2 model = (ModelDoc2)ctx.App.NewDocument(template, 0, 0, 0);
        if (model == null) throw new InvalidOperationException("Part creation failed.");
        int activationError = 0;
        ctx.App.ActivateDoc3(model.GetTitle(), false, 0, ref activationError);
        if (activationError != 0) throw new InvalidOperationException("Activation failed.");
        if (!model.Extension.SelectByID2("Front Plane", "PLANE", 0, 0, 0, false, 0, null, 0))
            throw new InvalidOperationException("Front Plane was not found.");
        model.SketchManager.InsertSketch(true);
        model.SketchManager.CreateCornerRectangle(0, 0, 0, 0.02, 0.03, 0);
        model.SketchManager.InsertSketch(true);
        Feature feature = model.FeatureManager.FeatureExtrusion2(
            true, false, false, 0, 0, 0.01, 0, false, false, false, false, 0, 0,
            false, false, false, false, true, true, true, 0, 0, false);
        if (feature == null) throw new InvalidOperationException("Extrusion failed.");
        string path = ctx.NewWorkPath("block.SLDPRT");
        int errors = 0;
        int warnings = 0;
        bool saved = model.Extension.SaveAs3(path, 0,
            (int)swSaveAsOptions_e.swSaveAsOptions_Silent, null, null, ref errors, ref warnings);
        if (!saved || errors != 0) throw new InvalidOperationException("Save failed: " + errors);
        ctx.Log("Saved a 20 x 30 x 10 mm block.");
        return path;
    }
}
```
