# Zenodo submission metadata (paper v2, RoPE testbed)

**Published 2026-12-01.** Version DOI [10.5281/zenodo.24706462](https://doi.org/10.5281/zenodo.24706462) (this version, version 1), concept DOI [10.5281/zenodo.24706461](https://doi.org/10.5281/zenodo.24706461) (always resolves to the latest version, so cite this one for the paper in general). Checked through the Zenodo API the same day: title, preprint type, CC BY 4.0, the related-works link and the PDF are as below, and the uploaded PDF has the same MD5 as the local copy (`ff023b939841b51a71629bcbd45b8e1d`, 254,453 bytes). Only the keywords went in as one string. They can be split in the record's metadata without a new version.

What was filled in on <https://zenodo.org/uploads/new> for `main-v2-rope.tex`. Once a Zenodo record is published, its files can't be changed or deleted. Later versions go up with "New version" under the same concept DOI. Metadata (title, description, keywords, links) can still be edited afterwards.

## File

`build/zenodo/Li-2026-Write-the-Seam-Last.pdf`: a copy of `build/main-v2-rope.pdf` compiled with Tectonic on 2026-12-01 from commit 431b141, plus the PDF title/author metadata (`\hypersetup` line). It has 29 pages, and the 10-page main text ends at the top of page 11.

If you rebuild it after any edit, copy it again:

```powershell
Copy-Item build\main-v2-rope.pdf build\zenodo\Li-2026-Write-the-Seam-Last.pdf
```

## Form fields

| Field | Value |
|---|---|
| Resource type | Publication → Preprint |
| Title | Write the Seam Last: Which Dependencies Should a Block-Parallel Decoder Drop? |
| Publication date | the upload date (default) |
| Creators | Li, Qiran. Role: none needed. Affiliation: leave empty, or type "Independent researcher" (as in the paper). Add your ORCID iD if you have one. |
| Description | the abstract below |
| License | Creative Commons Attribution 4.0 International (CC BY 4.0). It is compatible with a later arXiv posting and with ML venues. |
| Keywords | eight separate entries, one per box: block-parallel decoding · parallel decoding · language models · generation order · staggered decoding · block diffusion · multi-token prediction · non-autoregressive generation |
| Language | English |
| Version | 1 |
| Publisher | Zenodo (default) |
| Funding | none |
| Related works | *Is supplemented by* → URL `https://github.com/LAl4l4/block-latent-lm/tree/431b14165db12924367918c55a46903afd976e2d` → resource type *Software* |
| Communities | none needed |

The related-works link points to the exact commit the paper describes. GitHub's `master` was at that commit on 2026-12-01, and the folders the Reproducibility statement names (`stage2/`, `stage2/baselines/`, `common/`, `data_prep/`, `stage3/two_stream/`, `colab/`) are all public. The PDF itself only adds the `\hypersetup` line, which changes no text.

## Description (plain text, 1578 characters)

Generated from the LaTeX abstract (`\rev` → Reverse, `\sfill` → SkipFill). Paste it as is.

```text
Block-parallel decoders that start a block before its predecessor is finished break at the seam: written left to right, a block's first token is produced before the previous block's last token exists. We write the seam last. Two within-block orders, Reverse and SkipFill, keep the parallelism and the number of dropped token dependencies of forward staggering but move every dropped pair at least a block apart. In a controlled study whose models differ only in their attention masks, an order-only control separates the cost of the new write order from the cost of the context it drops. Reordering cuts the latter by more than an order of magnitude at moderate parallelism and gives the best causal schedule at both speeds we test, and ten times more data widen its lead. At seven tokens per step, Reverse beats non-causal read-ahead in likelihood and matches it in samples; block diffusion trained at the same scale must slow to about four tokens per step to come close to its samples, and lossy multi-token prediction does not come close at any speed. At low parallelism the comparison turns: lossless self-speculative decoding produces better samples, and so does block diffusion that unmasks by confidence, at a marked loss of diversity. What remains is a fill-in junction, where the tokens written last must join two fixed sides. It shrinks with training, and on an earlier testbed with learned positions, reinforcement learning with a junction reward cut the share of Reverse spans an LLM judge finds broken from 55% to 10%, although it raised cross-entropy on real text.
```

## Before publishing

- The code repository has no LICENSE file. Without one, the public code is "all rights reserved", and others may read it but not reuse it.
- Check the preview Zenodo shows before clicking Publish. A typo in the PDF needs a new version to fix; a typo in the metadata can be edited.
- Optional: Zenodo's GitHub integration archives each GitHub release with its own DOI. It only works for public repositories, which this one now is.
- After publishing, write the DOI here and in `arxiv-metadata.md` (done 2026-12-01). When the paper later goes to arXiv, add the arXiv link to the Zenodo record as *Is identical to* or *Is new version of*, whichever fits.
