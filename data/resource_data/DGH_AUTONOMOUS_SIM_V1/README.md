# DGH_AUTONOMOUS_SIM_V1

Immutable, PHI-free synthetic resource fixtures for autonomous PathwayAgent
research. Values in this directory are simulation assumptions and are not NHS
capacity claims.

Runtime readers use `package_manifest.json` and strict JSON tables. Capacity
calendar rows are half-open `[start_slot, end_slot)` spans; the loader proves
that every active resource covers all 672 UTC slots without gaps or overlaps.
`reserved_capacity` already represents anonymous demand and commitments, so a
scheduler must not subtract those records a second time.

The checked-in package is self-contained. Runtime code does not depend on raw
CSV/Parquet sources or on a separate data-generation repository.
