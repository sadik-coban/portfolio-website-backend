"""Canonical row filter shared across the backend BI layer."""

# ── The canonical row set ────────────────────────────────────────────
# Every surface that reports a number about the listing population — the BI
# dashboard and the offline pipeline that writes the technical report — has to
# agree on which rows count. This predicate is that agreement.
#
# gb_plate_origin reads like a market segmentation but is not one: it holds
# '(TR) Türkiye' on 45,159 rows and NULL on 118, with no foreign-plate value
# anywhere in the table. Those 118 are scrapes where a whole block of the listing
# page failed to parse — gb_usage_type is NULL on exactly the same rows and on no
# others, and 23 of the 77 ads involved appear fully parsed on another date.
TR_ROWS = "price > 0 AND gb_plate_origin = '(TR) Türkiye'"
