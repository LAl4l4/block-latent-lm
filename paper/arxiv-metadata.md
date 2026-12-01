# arXiv submission metadata (v1)

The upload is `arxiv-upload.zip`, built from `main.tex` (ICLR 2027 layout, "Preprint" header, named author) by `scripts/make_upload.py`.

**Zenodo first (2026-12-01).** Version 2 (`main-v2-rope.tex`, rotary positions) is public on Zenodo as a preprint: DOI [10.5281/zenodo.24706462](https://doi.org/10.5281/zenodo.24706462), concept DOI [10.5281/zenodo.24706461](https://doi.org/10.5281/zenodo.24706461). Details are in `zenodo-metadata.md`. arXiv's own DOI field is for a journal version, so don't put the Zenodo DOI there. Once the paper is on arXiv, link the two from the Zenodo record instead.

## Title

Write the Seam Last: Which Dependencies Should a Block-Parallel Decoder Drop?

## Authors

Qiran Li

(The paper lists the affiliation as "Independent researcher". No email is printed.)

## Abstract (plain text, 1376 characters; arXiv limit 1920)

Paste this exactly. It contains no LaTeX (the paper's $20\times$ is written 20x).

```text
Block-parallel decoders speed up language-model generation by starting a block before the previous one is finished, so some dependencies between tokens must be dropped. Staggered pipelines that write each block left to right drop the seam, the dependency between a block's first token and the token just before it. We instead write the seam last, by reordering the tokens inside each block, and give two such orders that leave both the parallelism and the number of dropped dependencies unchanged, yet move every dropped dependency at least a block away. To measure what this buys, we train models that differ only in their attention mask and split each schedule's excess cross-entropy, for a given model and training budget, into the cost of learning its write order and the incremental cost of its restricted context. At 1.75 tokens per step, moving the dropped dependencies away from the seam makes the second cost more than 20x smaller and, in our better schedule, largely removes the seam failure from samples; because the new order is harder to learn, the total excess cross-entropy falls by about a fifth. What remains is mostly ordering cost, which peaks at a single token per block and which neither scale nor a block-level plan removes in our experiments; this points to learnability, rather than lost information, as the next bottleneck for block-parallel decoding.
```

## Categories

- Primary: cs.CL (Computation and Language)
- Cross-list: cs.LG (Machine Learning)

If the endorser can only endorse cs.LG, make cs.LG primary and cross-list cs.CL.

## Comments field

`25 pages, 3 figures, 16 tables`

## License

CC BY 4.0 (Creative Commons Attribution 4.0 International). This is the author's choice; confirm or change it on the arXiv form.

## Before submitting

- Recompile with `--keep-intermediates` and rerun `scripts/make_upload.py` after any edit, so that `main.bbl` matches the source; the script refuses a stale `.bbl`.
- arXiv publishes the source, comments included. `main.tex` has no TODO comments; keep it that way.
- The Reproducibility statement links https://github.com/LAl4l4/block-latent-lm (directory `stage2/`), and Appendix B ("Commands and run settings") lists the commands and flags behind every result. As of 2026-11-05 the repository is private (the URL returns 404): make it public before submitting, and push the commits the paper depends on. The repository has no LICENSE file yet.
- Check the PDF that arXiv builds in its preview before confirming.
