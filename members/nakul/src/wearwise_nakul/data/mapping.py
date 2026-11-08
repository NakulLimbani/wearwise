"""Bind the versioned taxonomy to the category IDs of a concrete Fashionpedia JSON."""

from __future__ import annotations

from wearwise_core.taxonomy import ClassDef, GarmentTaxonomy

from wearwise_nakul.data.annotations import Annotations


def missing_source_names(ann: Annotations, taxonomy: GarmentTaxonomy) -> list[str]:
    from wearwise_core.taxonomy import normalize_source_name

    have = {normalize_source_name(c["name"]) for c in ann.categories.values()}
    return [s for s in taxonomy.all_source_names() if normalize_source_name(s) not in have]


def build_category_lookup(ann: Annotations, taxonomy: GarmentTaxonomy) -> dict[int, ClassDef]:
    """source category id -> canonical class. Raises if the mapping does not match the release."""
    missing = missing_source_names(ann, taxonomy)
    if missing:
        available = sorted(c["name"] for c in ann.categories.values())
        raise ValueError(
            f"taxonomy {taxonomy.version} names not found in {ann.path.name}: {missing}. "
            f"Available categories: {available}. Fix the mapping deliberately and bump the taxonomy version."
        )
    lookup: dict[int, ClassDef] = {}
    for cid, cat in ann.categories.items():
        cls = taxonomy.class_for_source_name(cat["name"])
        if cls is not None:
            lookup[cid] = cls
    return lookup