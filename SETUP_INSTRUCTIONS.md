# ReSense — Development Setup Instructions

This is the detailed Windows setup reference for the current ReSense repository. For a shorter path, see [QUICKSTART.md](QUICKSTART.md). For database details, see [MYSQL_SETUP.md](MYSQL_SETUP.md).

> ReSense is an AI-assisted autism screening and behavioral assessment system for preliminary screening support. It is not a medical diagnostic system and must not replace professional clinical assessment or diagnosis.

## 1. Verified development baseline

- Windows
- Python 3.9.4 virtual environment
- Django 2.2.8
- MySQL 8.0.x
- TensorFlow 2.6.2
- OpenCV 4.5.5

The pinned package list is in `requirements.txt`. These versions are legacy and should not be upgraded without a compatibility check.

## 2. Clone the repository

```powershell
git clone https://github.com/Praveen-dev970/ReSense.git
cd ReSense
```

## 3. Create and activate the virtual environment

```powershell
py -3.9 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Command Prompt alternative:

```bat
venv\Scripts\activate.bat
```

## 4. Configure environment variables

Django settings require `DJANGO_SECRET_KEY`. The permitted administrator usernames are read from `RESENSE_ADMIN_USERIDS` as comma-separated values.

```powershell
$env:DJANGO_SECRET_KEY = "replace-with-a-long-random-development-secret"
$env:RESENSE_ADMIN_USERIDS = "your-admin-username"
```

These variables must be set in the shell session used to run Django. Use secure secret management for deployment.

## 5. Configure MySQL

The current `textutils/settings.py` uses database `autism`, host `127.0.0.1`, port `3307`, and a locally configured root account. Change the connection values to match your MySQL installation. Do not commit passwords.

Create the database if necessary:

```sql
CREATE DATABASE autism CHARACTER SET utf8mb4;
```

The application contains both Django ORM models and legacy raw-SQL references to `users` and `vfiles`. Review [MYSQL_SETUP.md](MYSQL_SETUP.md) and the actual SQL in `textutils/views.py` to confirm those legacy tables are present. Do not assume migrations create them.

## 6. Apply migrations and run checks

```powershell
python manage.py migrate
python manage.py check
python manage.py showmigrations
```

## 7. Configure video inference (optional)

Video inference requires the trained CNN model at the path configured in `video_cnn_inference.py`:

```text
C:\ReSenseResearchData\video\processed\cnn_regularized\video_frame_cnn_regularized.h5
```

The trained model and research datasets are not included in the repository. Keep research data outside the Django project, preserve original files, and verify licence, consent, privacy, and institutional permissions before use. Only use data you are authorized to access.

The current video workflow extracts eight evenly spaced frames at 64×64 pixels, saves JPEGs at quality 90, and performs inference on the fifth extracted frame. The model's output is experimental and not clinically validated.

## 8. Run the application

```powershell
python manage.py runserver
```

Open http://127.0.0.1:8000/.

## 9. Run available checks

```powershell
python manage.py check
python -m py_compile main.py process_video.py video_cnn_inference.py
python manage.py test textutils
```

The automated video test mocks the processing subprocess. It does not replace a real upload/inference test.

## Current implemented workflow summary

- Q-CHAT-10 questionnaire screening with ten items and demographic/background fields; configured for ages 18–30 months.
- Video upload with extension and size validation, OpenCV frame extraction, and experimental CNN inference.
- MySQL persistence for questionnaire and video assessment results.
- Dashboard histories display questionnaire and video results separately and do not calculate a combined score.

## Known limitations

- Questionnaire and video outputs are preliminary screening support only.
- The video CNN's historical participant-level test accuracy was 51.25%, with ROC-AUC 0.5394; this is close to chance and indicates limited discrimination.
- The application inference workflow classifies one selected frame, while the historical experiment used participant-level aggregation of segment predictions. Do not conflate the two protocols.
- The historical metrics have not been recalculated after the runtime preprocessing alignment commit.
- No clinical validation or diagnostic performance is established.

_Last updated: 2 December 2026._
