# Submission Checklist

## Anonymization (checked this step, not just assumed)

- [x] Author/affiliation block reads "Omitted for Review" (`paper/main.tex`).
- [x] No email addresses anywhere in `paper/sections/` or `paper/main.tex`
      (checked via grep for `@gmail`/`@outlook`/`@yahoo` and common patterns).
- [x] No GitHub/personal URLs anywhere in the paper text (checked via grep
      for `http://`/`https://` across every section file — zero matches;
      the code is referred to only by relative path, e.g.
      `src/models/gated_lora_moe.py`, never a real repository URL).
- [ ] **Not yet checked**: whether any *institution-specific* compute
      resource, grant number, or acknowledgment text has been drafted
      anywhere — none exists yet in this draft, but add this check again
      once an Acknowledgments section is written for camera-ready.
- [ ] **Not yet checked**: supplementary code archive (if submitted
      separately) — this repo's `README.md`/`docs/` currently have no
      author names either, but re-run this same grep pass over the whole
      repo (not just `paper/`) before uploading it anywhere for review:
      ```bash
      grep -rn "@gmail\|@outlook\|@yahoo" . --include="*.md" --include="*.tex" --include="*.py"
      ```

## Before submitting: replace every placeholder

```bash
grep -rn '\todo{' paper/sections/
```
Every remaining hit is either (a) a real number that only exists once
Phase 4 training/evaluation completes (`docs/experiments_guide.md`), or
(b) a structural note that should be deleted once the corresponding
content lands. Neither category should survive into a submitted PDF.

## LaTeX build health (re-check after ANY edit, not just at the end)

```bash
make paper
grep -c "Overfull" paper/main.log   # expect 0, or the single documented
                                     # 6.1pt warning confirmed imperceptible
                                     # via direct visual inspection this project did
grep -i "undefined" paper/main.log  # expect no output
```

## Venue-specific items (fill in once venue is finalized — currently
targeting INTERSPEECH 2027 per `README.md`'s stated reasoning; confirm this
is still correct before submitting, since venue deadlines change)

- [ ] Page limit compliance (check current page count: `pdfinfo paper/main.pdf | grep Pages`).
- [ ] Correct template/class file, if the venue's official one differs from
      this project's hand-built approximation (`paper/main.tex`'s header
      comment explains exactly what to swap and confirms no section content
      needs to change for that swap).
- [ ] Supplementary material policy — confirm whether code should be
      submitted alongside the PDF or only linked, and whether the
      video-ID-only corpus release policy (Section 7, Limitations) matches
      the venue's data-availability requirements.
- [ ] Reproducibility checklist / responsible-NLP-research checklist, if
      the venue requires one — this repo's `docs/reproducibility.md` and
      `docs/compute_budget.md` cover most of the standard items (seed
      control, compute budget, hyperparameters as versioned config files)
      but haven't been mapped explicitly onto any specific venue's checklist
      template yet.

## Final pre-submission command

```bash
make reproduce-all   # full test suite + both LaTeX documents, from a clean checkout
```
If this doesn't pass on a fresh clone of the repository, do not submit —
something is inconsistent between what's committed and what was actually
verified.
