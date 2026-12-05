# Source of data/20/problems.jsonl.gz

150 "interview" problems from APPS (Hendrycks et al. 2021, "Measuring Coding Challenge Competence With APPS", https://arxiv.org/abs/2105.09938; code and data https://github.com/hendrycks/apps), read from https://huggingface.co/datasets/codeparrot/apps at revision `21e74ddf8de1a21436da12e3e653065c5213e9d1`. Each row keeps the problem's statement, its source URL, up to 15 of its tests (the shortest inputs first) and two of its reference solutions; nothing else is changed. `scripts/fetch_problems_20.py` makes the file and `data/20/problems_meta.json` records the rule. APPS collected its problems from open-access sites such as Codeforces and AtCoder. The APPS authors release it under the MIT licence:

MIT License

Copyright (c) 2021 Dan Hendrycks

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
