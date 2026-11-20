# Mantis, version 1 architecture (copied)

Copied without change, except that `architecture/__init__.py` no longer imports version 2, from the
package `mantis-tsfm` 1.1.0 (Apache License 2.0, see LICENSE). Mantis: Feofanov et al. 2025,
arXiv:2502.15637; weights `paris-noah/Mantis-8M` (Apache-2.0), downloaded at run time, never committed.

The package itself asks for pandas < 3, which requirements.txt cannot meet (pandas 3 is pinned), so
the architecture is copied here instead of installed. It needs torch, einops and huggingface_hub.
