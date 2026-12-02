# ReSense Quick Start (Windows)

This guide starts the current Django development application. For full context, see [README.md](README.md). For MySQL-specific preparation, see [MYSQL_SETUP.md](MYSQL_SETUP.md).

> ReSense is an AI-assisted autism screening and behavioral assessment system. It provides preliminary screening support and does not replace professional clinical assessment or diagnosis.

## 1. Prerequisites

The development environment recorded for this project is Windows, Python 3.9.4, Django 2.2.8, MySQL 8.0.x, TensorFlow 2.6.2, and OpenCV 4.5.5. Use the pinned dependencies in `requirements.txt`; do not upgrade packages casually because this is a legacy-compatible environment.

## 2. Clone and create the virtual environment

```powershell
git clone https://github.com/Praveen-dev970/ReSense.git
cd ReSense

py -3.9 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:

```bat
venv\Scripts\activate.bat
```

## 3. Configure Django and MySQL

The application requires `DJANGO_SECRET_KEY` and reads allowed admin user IDs from `RESENSE_ADMIN_USERIDS`.

```powershell
$env:DJANGO_SECRET_KEY = "replace-with-a-long-random-development-secret"
$env:RESENSE_ADMIN_USERIDS = "your-admin-username"
```

The current checked-in `textutils/settings.py` points to MySQL database `autism` at `127.0.0.1:3307`, with local development credentials currently configured in that file. Change the database connection values to match your own local MySQL installation. Never use development credentials in production.

Create the database if needed:

```sql
CREATE DATABASE autism CHARACTER SET utf8mb4;
```

Some legacy application paths use a pre-existing `users` table and `vfiles` table in addition to Django-managed tables. Review [MYSQL_SETUP.md](MYSQL_SETUP.md) before assuming migrations create every required table.

## 4. Apply migrations

```powershell
python manage.py migrate
```

## 5. Configure the experimental video model (only if using video inference)

The inference code expects the model outside the repository at:

```text
C:\ReSenseResearchData\video\processed\cnn_regularized\video_frame_cnn_regularized.h5
```

The model and research dataset are not distributed in this repository. They must be obtained and used only under applicable access, consent, privacy, and institutional conditions. If your authorized model is stored elsewhere, update `MODEL_PATH` in `video_cnn_inference.py`.

## 6. Run the application

```powershell
python manage.py runserver
```

Open http://127.0.0.1:8000/.

## 7. Useful checks

```powershell
python manage.py check
python -m py_compile main.py process_video.py video_cnn_inference.py
python manage.py test textutils
```

The project's automated video test mocks the external processing subprocess; it does not independently validate CNN inference. A real video upload test is separate.

## Current workflow summary

- Questionnaire: ten Q-CHAT-10 items, configured for ages 18–30 months; result is a screening threshold label.
- Video: upload supported video, extract eight evenly sampled 64×64 JPEG frames, run the CNN on the fifth extracted frame, and store the experimental result.
- Dashboard: questionnaire and video histories are displayed separately; no combined score is calculated.

The historical participant-level CNN test accuracy was 51.25% (ROC-AUC 0.5394), close to chance. Do not present the video model as a reliable classifier or diagnostic tool.

## Troubleshooting

- **Missing `DJANGO_SECRET_KEY`:** set the environment variable in the same PowerShell session before running Django.
- **MySQL connection error:** verify the MySQL service, database name, port, username, password, and legacy tables. See [MYSQL_SETUP.md](MYSQL_SETUP.md).
- **Missing CNN model:** confirm the external model exists at the configured `MODEL_PATH`; do not expect it inside the clone.
- **TensorFlow/OpenCV installation errors:** verify Python 3.9.4 and pinned package compatibility before changing versions.
- **Video processing timeout:** try a shorter supported video; the upload workflow has a 180-second subprocess timeout.

_Last updated: 2 December 2026._
