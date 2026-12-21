# Git Workflow — `beam_fea`

`beam_fea` uses a simple **single-repository, trunk-based workflow** on `main`.

---

## Repository Setup

| Item | Value |
|------|-------|
| Remote | `origin` → `https://github.com/fededif99/beam_fea.git` |
| Permanent branch | `main` |
| Version stream | Single semantic versioning stream (`v1.x.x`) |
| Changelog | Single `CHANGELOG.md` (source of truth for `beam_fea.__version__`) |

---

## Day-to-Day Development

### Small changes & fixes

Commit directly to `main` and push:

```bash
git checkout main
git pull
# Make changes and run tests: pytest tests/
git add <files>
git commit -m "fix: concise summary of change"
git push
```

### Larger features & refactors

Use a short-lived branch, open a PR into `main`, then delete the branch after merging:

```bash
git checkout main
git pull
git checkout -b feat/<short-name>
# Make changes, run tests, commit
git push -u origin feat/<short-name>
# Open PR on GitHub -> merge into main -> branch auto-deletes
```

Back on your machine after merge:

```bash
git checkout main
git pull
git branch -d feat/<short-name>
```

---

## Cutting a Release

Follow [Semantic Versioning](https://semver.org):

- **PATCH** (`v1.1.x`) — bug fixes, docs, internal refactors with no API change
- **MINOR** (`v1.x.0`) — new backwards-compatible features
- **MAJOR** (`vx.0.0`) — breaking API changes

Steps:

1. Add a new `## [v1.x.x] - YYYY-MM-DD` entry at the top of `CHANGELOG.md` (`beam_fea/_version.py` reads this automatically).
2. Update the `Latest Version` line in `README.md`.
3. Run verification:
   ```bash
   python -c "import beam_fea; print(beam_fea.__version__)"
   pytest tests/
   python scripts/validate_accuracy.py
   ```
4. Commit, tag, and push:
   ```bash
   git add CHANGELOG.md README.md
   git commit -m "v1.x.x: <brief release summary>"
   git push
   git tag v1.x.x
   git push origin v1.x.x
   ```
