# Studio integration (Malhar)
Studio shows a processed batch folder (from `wearwise-nakul pipeline run`): items.json, pipeline_log.json, cutouts/, overlays/, redacted/.
1. Attributes: write <batch>/attributes.json = {"<item_id>": [{"name": "floral", "probability": 0.82, "status": "predicted"}]}.
   status "unknown" means the attribute does not apply to this class (policy v1); no probability is shown.
2. Outfit engine: a function `suggest(wardrobe: list[dict]) -> list[dict]`.
   Each wardrobe entry: {"group_id", "item_ids", "garment_class", "classes", "cutout_paths"}; only confirmed garments are passed in.
   Return [{"title": str, "group_ids": [group_id, ...], "rationale": str}]. Studio drops any suggestion naming an unknown group.
   Run: wearwise-nakul studio serve --batch <batch> --outfit-engine path\to\engine.py:suggest
3. Rules: do not read or write studio.db yourself. A planned outfit is not a worn event.