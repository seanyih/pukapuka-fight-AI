# Third-party notices

pukapuka-fight-AI itself is licensed under the MIT License (see `LICENSE`).

It contains, in `tablebase/third_party/dobutsu/`, code from
[clausecker/dobutsu](https://github.com/clausecker/dobutsu) (commit `dfcf133`),
licensed under the BSD 2-clause license below.  That code is compiled into the
`pukapuka` command line tool, the test tools and the Python extension
`pukapuka_az._core`, and it generates the 3x4 tablebase file `dobutsu.tb`.

**Whoever redistributes this project — as source, as binaries (CLI, Python wheel,
future PC app) or together with a generated `dobutsu.tb` — must include the notice
below.**  The binaries print it with `pukapuka licenses` and
`python -c "import pukapuka_az; print(pukapuka_az.licenses())"`; `cmake --install`
and the Python wheel install it as a file.

---

```
This project is distributed under the following terms:

Copyright (c) 2016--2017, 2021--2023 Robert Clausecker.  All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:
1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
SUCH DAMAGE.
```
