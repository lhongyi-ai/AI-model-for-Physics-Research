# Zotero Workflow

The Zotero plugin is not exposed as a callable tool in this session. The project therefore implements a stable fallback that Zotero can import directly.

## Import Steps

1. Run the pipeline:

```bash
python -m physics_hypothesis_model.cli all
```

2. Open Zotero.
3. Choose `File > Import`.
4. Select `zotero/references.bib`.
5. Enable importing file links if Zotero asks.

The generated BibTeX includes each local PDF path in the `file` field, plus mechanism tags in `keywords`.

## Future API Replacement

If a Zotero connector becomes available later, replace `physics_hypothesis_model/zotero.py` with API writes while keeping the same paper records. The rest of the pipeline should not need to change.

