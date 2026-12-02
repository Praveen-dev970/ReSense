# Research Data and Large-File Handling for ReSense

This guide describes how to keep the ReSense source repository separate from research datasets, participant data, and trained model artifacts.

## Current project arrangement

The research-data directory used by the project is outside the Django repository:

```text
C:\ReSenseResearchData
```

The OpenPose ADOS archive and trained video CNN are not distributed as part of a fresh repository clone. The application inference script currently expects the model at:

```text
C:\ReSenseResearchData\video\processed\cnn_regularized\video_frame_cnn_regularized.h5
```

See [README.md](README.md) for the current workflow and model limitations.

## Data-management principles

- Keep original datasets unchanged.
- Separate raw source files from processed outputs.
- Maintain dataset source, version, licence, access conditions, checksum, consent/permission notes, and processing records.
- Do not combine modalities unless participant-level linkage and the necessary permissions are documented.
- Do not commit identifiable videos, participant records, private data, or database dumps.
- Do not redistribute a dataset merely because a public landing page is available. Verify its licence, consent conditions, institutional permission, and underlying media rights.

## Recommended directory layout outside the repository

```text
C:\ReSenseResearchData\
├── video\
│   ├── raw\
│   │   └── OpenPose_ADOS\
│   └── processed\
│       └── cnn_regularized\
│           └── video_frame_cnn_regularized.h5
├── questionnaire\
└── documentation\
```

This is a recommended organization, not a claim that every listed folder currently exists. Keep source archives unchanged and write derived files to separate processed locations.

## GitHub and large files

GitHub repositories are intended for source code and documentation. Avoid committing large datasets, participant media, generated frame folders, local database files, and model binaries. Git LFS can track permitted large artifacts, but it does not solve dataset licensing, consent, privacy, or institutional permission requirements.

Before adding any large artifact:

1. Confirm that you have the right to publish and redistribute it.
2. Check whether the file contains personal or participant information.
3. Check the repository's intended audience and access level.
4. Record the exact source, version, checksum, and licence.
5. Prefer a documented external access process when redistribution is not permitted.

## Safe Git commands

Inspect what is tracked and what is changing:

```powershell
git status --short
git ls-files
git diff --stat
```

Stage only explicitly reviewed source or documentation files:

```powershell
git add README.md
git add QUICKSTART.md
git diff --cached
```

Do not use `git add .` as a shortcut in a working directory that may contain research data or generated outputs. Do not use `git clean` or destructive reset commands to tidy research folders.

_Last updated: 2 December 2026._
