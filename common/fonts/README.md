# Bundled fonts

Inter 4.1 by Rasmus Andersson and the Inter Project Authors, under the SIL Open Font License 1.1 (`LICENSE.txt`).
`common/plots.py` registers these files with matplotlib at import, so every machine draws figures in the same font
with no system install. A missing file is an error.

Source: https://github.com/rsms/inter/releases/download/v4.1/Inter-4.1.zip
(release v4.1, 16 Nov 2024; zip sha256 `9883fdd4a49d4fb66bd8177ba6625ef9a64aa45899767dde3d36aa425756b11e`).
The TTFs are the static files from `extras/ttf/` in the zip; the licence is `LICENSE.txt` from the zip root.
Only the weights the figure code uses are included: regular, bold and italic.

| File | sha256 |
|---|---|
| Inter-Regular.ttf | `40d692fce188e4471e2b3cba937be967878f631ad3ebbbdcd587687c7ebe0c82` |
| Inter-Bold.ttf | `288316099b1e0a47a4716d159098005eef7c0066921f34e3200393dbdb01947f` |
| Inter-Italic.ttf | `bbc051dd204b5019a1aa0bc0ae2aa8a05ab13e7a3f979fa357631dc7feb6833a` |
| LICENSE.txt | `262481e844521b326f5ecd053e59b98c8b2da78c8ee1bdbb6e8174305e54935a` |
