# GitHub Workflow Guide for ReSense

Repository: https://github.com/Praveen-dev970/ReSense  
Default branch: `main`

This guide covers safe documentation and code updates for the existing repository. It does not describe creating a new repository.

## 1. Clone the existing repository

```powershell
git clone https://github.com/Praveen-dev970/ReSense.git
cd ReSense
git branch
git remote -v
```

## 2. Pull the latest changes before editing

```powershell
git switch main
git pull --ff-only origin main
git status --short
```

If the working tree contains local changes, inspect them before proceeding. Do not overwrite work you have not reviewed.

## 3. Make focused changes

Edit only the files needed for the task. Before staging, inspect the diff:

```powershell
git diff -- README.md
git diff --check
git status --short
```

Stage specific files rather than blindly staging the entire working tree:

```powershell
git add README.md QUICKSTART.md
git diff --cached
git commit -m "docs: update project documentation"
git push origin main
```

Replace the example filenames with the exact files you intend to commit.

**Avoid** `git add .`, `git clean`, and destructive reset commands when research data, generated artifacts, or unrelated local files may be present. Do not delete or stage local research data as part of a documentation update.

## 4. Commit message suggestions

- `docs: update ReSense setup documentation`
- `docs: document video preprocessing and model limitations`
- `fix: correct questionnaire validation`
- `test: add questionnaire validation coverage`

## 5. Protect sensitive and research data

Do not commit:

- Participant-level research data, identifiable videos, or private records.
- Local database files or database dumps containing personal data.
- Environment files, passwords, tokens, or private keys.
- Virtual environments, caches, and temporary upload files.
- Trained models or datasets unless their licences, access terms, consent, and institutional permissions allow distribution.

The OpenPose ADOS research archive and trained ReSense CNN are maintained outside this repository. A public repository does not grant rights to redistribute research data.

## 6. Verify a push

```powershell
git status --short
git log -1 --oneline
git fetch origin
git status -sb
```

Open the repository on GitHub and confirm that the expected commit and files appear on `main`.

## 7. Authentication

Use Git Credential Manager or SSH authentication. Never paste a personal access token into source files, README documents, command history, or public issues.

## 8. Existing project links

- [Repository](https://github.com/Praveen-dev970/ReSense)
- [Main README](https://github.com/Praveen-dev970/ReSense/blob/main/README.md)
- [Issues](https://github.com/Praveen-dev970/ReSense/issues)

_Last updated: 2 December 2026._
