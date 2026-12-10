# Differences between this repository and the package executed on the study machine

The study run used code version `0b7ec9c`. The files of this repository are the
executed files, with the exceptions listed here. `docs/CODE_MANIFEST.sha256` holds
the SHA-256 checksums of the files as published.

Of the 84 files of the executed package, 69 are published unchanged, 3 were
edited and 12 are not published.

None of the removed or edited files takes part in training, evaluation, the
planned analyses or the post hoc analyses. No result file depends on them.

## Files that are not published

These files built other manuscript drafts from the result files (Word documents
and their figures) and tested that builder. They are not used by the pipeline.

| File | SHA-256 in the executed package |
|---|---|
| `paper_er/authors.json` | `c907fdbf27115dda510ea8e8946bfc5c80ca6d3fc7d7b7bcab2c9d3ca97a706f` |
| `paper_er/disclosure.md` | `d54d54baf637db2bc81f22714d36985e78454c7296ecc781d5f826d8c78288b5` |
| `paper_er/main.md` | `90cbdb5a9978c1ad1e91326cc0b20b8daa0b8ec1645ba7872adae76f4cccafe5` |
| `paper_er/references.json` | `baa22b8f650f0adbce4f69a94308bfa615fdbd9ef651cb44affb63e95a3c3f56` |
| `paper_er/render_docx.js` | `942a682c5654b97b5198cd888eb7dbde3dee77e946104ec4370343c70065115a` |
| `paper_er/supplement.md` | `7f95d53a8473b16424c870ff60e719f2d2c6f5f33a4b7cae78fe6c11a11359f2` |
| `paper_er/title_page.md` | `a716e30af884f9bfb7020696c38dc821509307fcc9a322eb5ea019881d6e4739` |
| `scripts/build_er_frontmatter.py` | `6dba8382ef9448fd5ba65a05f953572e0d7d0d94af488422061461b4ca48bfd9` |
| `scripts/build_er_manuscript.py` | `3c080254b631cfcc0f1e113ce20cb1c5c0ee02677783113f89f6a15b7db36447` |
| `scripts/build_er_supplement.py` | `868e5ab58322b88e0ae2812dc399a1961f17fc634492c28fab6d802c8cda8627` |
| `scripts/er_figures.py` | `2d3728cf2dd42348e5235a53891d5698a9d0dd6e092764cea9987f5ede3e73be` |
| `tests/test_er_manuscript.py` | `34a4af38e5d26c534045844da84324ba28cd81690f0f9c98d09ed49d988ee803` |

## Files that were edited

| File | Change | SHA-256 executed | SHA-256 published |
|---|---|---|---|
| `scripts/fill_placeholders.py` | In the usage example of the header comment, the name of a manuscript template that is not published was replaced by `paper/template.tex`. No executable line changed. | `128fdda8603f10f7032664f351472136d8337fa88649c856779fcf5f78bd704c` | `3e3aa849cd0deafe4be880f9162c506a0e99bc595e1eb65e4c445f9e6a3e6e4f` |
| `scripts/run_all.sh` | In one printed hint (line 175), the name of a manuscript template that is not published was replaced by `paper/template.tex`. No other line changed. | `a2c604f3bcf23cb934679fa9ad25e38cacdbc8b197510a647446a17bd3497fa1` | `42fa0ff37967be88beed972c500deb36e0b3ea40e1581d0a6b15b9999cecadb0` |
| `tests/test_fill_placeholders.py` | One test was removed: `test_the_shipped_template_uses_only_placeholders_the_script_knows`. It read a manuscript template that is not part of this repository. The other 23 tests of the file are unchanged. | `829f2508af455f6aa9f9d9a637b8eabe29ec0da2c114c94cf4589dafe19af9e5` | `7e0063c32367a9390ff8bbc549cc3235b730229aa2136dc3775fe776861d4d4a` |

## Documentation

`data/README.md`: one sentence that pointed to an internal review note, which is
not published, was removed. The documents `README.md`, `docs/`, `analysis/`,
`results/README.md`, `results/derived/`, `model/MODEL_CARD.md`, `LICENSE` and
`CITATION.cff` were written for this repository and were not part of the
executed package.

## Effect on the test suite

On the study machine the test suite had 237 tests: 235 passed and 2 were skipped
(`results/local/pytest_report.txt`). Eleven of them are not in this repository:
the 10 tests of `tests/test_er_manuscript.py` (8 passed; 2 were skipped because
they need Node.js) and the one test removed from `tests/test_fill_placeholders.py`.
The repository therefore holds 226 tests in 13 files. All 226 passed on the study
machine.
