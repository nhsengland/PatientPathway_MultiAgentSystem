# Resource data

`DGH_AUTONOMOUS_SIM_V1/` is the only resource dataset required by the current
application and tests. It is a versioned, synthetic, PHI-free scenario package;
its own README documents assumptions and fixture coverage.

The sibling Parquet analysis tables and `runtime/` SQLite files are local
derivatives. They are deliberately excluded from version control because the
planning runtime neither imports nor queries them.
