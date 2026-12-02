# Contributing to ReSense

Thank you for your interest in improving ReSense — an AI-assisted autism screening and behavioral assessment system.

ReSense is a B.Tech final-year project. Contributions should preserve the project's research integrity, privacy requirements, and clear distinction between implemented, tested, experimental, and proposed functionality.

> ReSense provides preliminary screening support only. It is not a medical diagnostic system and must not replace professional clinical assessment or diagnosis.

## Before contributing

- Read [README.md](README.md) for the current implementation and limitations.
- Read [QUICKSTART.md](QUICKSTART.md) to configure the Windows development environment.
- Check existing issues before starting substantial work.
- Discuss large changes before implementing them.

## Development environment

The recorded development baseline is Windows, Python 3.9.4, Django 2.2.8, MySQL 8.0.x, TensorFlow 2.6.2, and OpenCV 4.5.5. Install the pinned packages from `requirements.txt`. Check compatibility before changing versions.

## Development workflow

1. Fork or clone the repository.
2. Create a focused branch from `main`.
3. Inspect the existing implementation before modifying it.
4. Make the smallest change that addresses the issue.
5. Add or update tests where appropriate.
6. Run relevant checks.
7. Review the diff for accidental data, secrets, or generated files.
8. Open a pull request with a clear description and test evidence.

Example:

```powershell
git switch main
git pull --ff-only origin main
git switch -c docs/describe-assessment-workflow
```

Stage only the intended files. Avoid blindly staging the entire working directory.

## Testing

For changes to the Django application, run relevant checks such as:

```powershell
python manage.py check
python manage.py test textutils
```

For video preprocessing code:

```powershell
python -m py_compile main.py process_video.py video_cnn_inference.py
```

Describe which tests were run and whether external services, MySQL, video files, or trained models were mocked or required. Passing software tests does not establish clinical validity.

## Research and dataset safeguards

- Never commit participant-identifiable videos, images, records, or private datasets.
- Keep original research datasets unchanged and store them outside the application repository.
- Preserve dataset provenance, version, licence, access conditions, checksums, and processing records.
- Do not assume permission to use or redistribute a dataset.
- Do not combine modalities without documented participant-level linkage and appropriate permissions.
- Do not invent dataset details, model architecture, training settings, or evaluation results.

## Medical and ethical wording

Describe the project as an **AI-assisted autism screening and behavioral assessment system**. Do not call it a diagnostic system or clinically validated tool. Questionnaire and experimental video results must not be presented as a medical diagnosis.

## Pull request checklist

- [ ] The change is focused and explained.
- [ ] Existing functionality is preserved where possible.
- [ ] Relevant tests or checks were run and reported accurately.
- [ ] Documentation matches the actual implementation.
- [ ] No secrets, personal data, participant data, or unauthorized datasets are included.
- [ ] Claims about performance and validation are supported by evidence.

## Commit message examples

- `docs: clarify ReSense video workflow`
- `fix: validate questionnaire submission token`
- `test: cover Q-CHAT-10 response scoring`

Thank you for helping keep ReSense accurate, maintainable, and responsible.

_Last updated: 2 December 2026._
