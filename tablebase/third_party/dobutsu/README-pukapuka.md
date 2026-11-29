# Vendored: clausecker/dobutsu

Source: https://github.com/clausecker/dobutsu, commit
`dfcf133355c80ccc85ae61b9c8ed864b316ac809` (2024-09-11).
License: BSD 2-clause style, see `COPYING` (must be kept when redistributing, also in
binary distributions).

Only the files needed for rules, tablebase generation and probing are included.
Modifications made for pukapuka-fight-AI (marked `[pukapuka-fight-AI modification]`):

* `moves.c`: portable `ffs()` for MSVC.
* `tbaccess.c`: liblzma made optional (`DOBUTSU_HAVE_LZMA`); without it only the
  uncompressed `dobutsu.tb` can be read (the loader in `../../src/dobutsu_shim.c` is used).

Everything else is unchanged.
