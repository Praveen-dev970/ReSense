# ReSense — Intelligent Autism Screening and Behavioral Assessment System

ReSense is an **AI-assisted autism screening and behavioral assessment system**. It provides preliminary screening support through a questionnaire workflow and an experimental video-frame analysis workflow.

> **Important:** ReSense is not a medical diagnostic system. Its outputs are preliminary screening support and should not replace professional clinical assessment or diagnosis.

## Project status

**Application development and integration:** Core questionnaire, video-upload/inference workflow, user dashboard, and result persistence have been implemented and tested by the project developer.

**Research status:** The video CNN is experimental. Its historical participant-level evaluation showed performance close to chance; it should not be interpreted as a reliable ASD classifier. The application’s questionnaire and video results are displayed separately and are not combined into a single score or diagnosis.

This README describes the current implementation and known limitations. Features that are not verified in the application are not presented as completed.

## Main features

### 1. Q-CHAT-10 questionnaire screening

- Ten questionnaire items with demographic/background fields.
- Configured for children aged **18–30 months**.
- Validates all ten responses and required demographic fields.
- Calculates the documented Q-CHAT-10 screening score.
- Scoring implemented in `textutils/questionnaire.py`:
  - A1–A9: **Sometimes, Rarely, Never** score 1.
  - A10: **Always, Usually, Sometimes** score 1.
  - Configured threshold: **3**; a score greater than 3 is labelled **Above threshold**, otherwise **At or below threshold**.
- Saves the submitted answers and result for the authenticated user.
- Uses a unique submission token to help prevent duplicate questionnaire submissions.
- Previously saved answers are reconstructed and displayed with the result.

The questionnaire output is a screening result, not a diagnosis.

### 2. Video upload and experimental CNN inference

- Authenticated users can upload `.mp4`, `.avi`, `.mov`, and `.mkv` videos.
- Maximum upload size enforced by the view: **100 MB**.
- OpenCV extracts **8 evenly sampled frames** from a video.
- Each extracted frame is resized to **64 × 64** and saved as JPEG at quality **90**.
- The inference script selects the **fifth extracted frame** (`frame_004.jpg`) for CNN inference.
- The selected frame is decoded as RGB, resized to 64 × 64, and normalized to the range [0, 1].
- The CNN returns an experimental class label (**ASD** or **TD**) and a raw model score.
- Successful video assessment metadata is stored in MySQL for the authenticated user.
- The temporary uploaded video is deleted after processing.

The displayed model score is a raw model output, **not a calibrated probability or a measure of diagnostic certainty**. The video workflow is experimental and must not be used to make clinical decisions.

### 3. User dashboard and data separation

- Questionnaire and video assessment histories are stored and displayed separately.
- The dashboard does not calculate a combined score or combined ASD probability.
- A result from one assessment type does not imply that the other assessment has been completed.
- User-facing records are scoped to the authenticated user.
- Administrative access is protected separately from ordinary user access.

## Application architecture

```text
User
 |
 v
Django web application
 |------------------------------|
 |                              |
 v                              v
Q-CHAT-10 workflow          Video upload workflow
 |                              |
 v                              v
Questionnaire scoring       process_video.py
 |                              |
 v                              v
MySQL screening records     main.py (OpenCV frame extraction)
                                |
                                v
                         video_cnn_inference.py
                                |
                                v
                         Trained CNN model
                                |
                                v
                         MySQL video result
 |                              |
 |--------------|---------------|
                v
        User dashboard
   (separate result histories)
```

## Technologies

| Area | Technology |
|---|---|
| Language | Python |
| Web framework | Django 2.2.8 |
| Database | MySQL |
| Video processing | OpenCV 4.5.5 |
| Deep learning inference | TensorFlow 2.6.2 / Keras 2.6.0 |
| Data and ML utilities | NumPy, pandas, scikit-learn |
| Front end | Django templates, HTML, CSS, JavaScript |

Pinned Python dependencies are listed in [requirements.txt](requirements.txt). Streamlit is present in the dependency list, but a current Streamlit workflow is not documented here as an implemented application feature.

## Development environment

The project has been developed and tested in the following environment:

- Windows
- Python 3.9.4 virtual environment
- Django 2.2.8
- MySQL 8.0.x
- TensorFlow 2.6.2
- OpenCV 4.5.5

Other environments and dependency combinations have not been established by this project documentation.

## Setup and running (Windows)

The steps below describe the development setup. They are not a production deployment guide.

### 1. Clone the repository

```powershell
git clone https://github.com/Praveen-dev970/ReSense.git
cd ReSense
```

### 2. Create and activate a virtual environment

```powershell
py -3.9 -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks script activation, use the execution-policy procedure approved for your machine, or activate the environment from Command Prompt:

```bat
venv\Scripts\activate.bat
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The pinned legacy framework versions may require a compatible Python and Windows package environment. If installation fails, verify the Python version and package availability before changing dependency versions.

### 4. Configure environment and database

The Django settings require the `DJANGO_SECRET_KEY` environment variable. The admin user IDs are read from the comma-separated `RESENSE_ADMIN_USERIDS` environment variable.

Example PowerShell session:

```powershell
$env:DJANGO_SECRET_KEY = "replace-with-a-long-random-development-secret"
$env:RESENSE_ADMIN_USERIDS = "your-admin-username"
```

The current `textutils/settings.py` database configuration uses a MySQL database named `autism`, host `127.0.0.1`, port `3307`, user `root`, and an empty password. **Change these local development settings to match your own MySQL configuration before running the application. Do not use an empty database password or development settings in production.**

Create the database in MySQL if it does not already exist:

```sql
CREATE DATABASE autism CHARACTER SET utf8mb4;
```

The project also contains legacy database-table usage. Ensure the required legacy tables are present in your local database before exercising those workflows. Do not assume that Django migrations create every legacy table used by the application.

### 5. Apply Django migrations

```powershell
python manage.py migrate
```

### 6. Configure the video CNN model file

The inference module currently expects the trained model at:

```text
C:\ReSenseResearchData\video\processed\cnn_regularized\video_frame_cnn_regularized.h5
```

The research data and trained model are **not included in this Git repository**. Keep original research datasets outside the application repository and do not commit participant data or model files without the required permissions. If your model is stored elsewhere, update `MODEL_PATH` in `video_cnn_inference.py` to the correct local path.

### 7. Start the Django development server

```powershell
python manage.py runserver
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) in your browser.

## Video processing details

The frame-extraction settings in `main.py` are:

| Setting | Value |
|---|---:|
| Frames sampled per video | 8 |
| Frame dimensions | 64 × 64 |
| JPEG quality | 90 |
| Frame selected for CNN inference | Fifth extracted frame (index 4) |

The preprocessing was aligned with the CNN training pipeline in commit [b18289a](https://github.com/Praveen-dev970/ReSense/commit/b18289a7db827c6f1e9c6a3f59929b4a99059cbe). This correction aligns frame sampling and image preprocessing; **it does not demonstrate improved model performance**. The historical evaluation metrics below were not recalculated after this application preprocessing correction.

## Experimental video CNN: model and evaluation

The research CNN used for the video-frame experiment is separate from the questionnaire scoring logic.

### Training configuration recorded for the experiment

- Input image size: 64 × 64 RGB.
- CNN convolution blocks: 16, 32, and 64 filters (3 × 3, ReLU), with max pooling.
- Dense layer: 32 units with ReLU.
- Dropout: 0.4.
- Output: one sigmoid unit.
- L2 regularization: 1e-4.
- Optimizer: Adam, learning rate 0.0001.
- Loss: binary cross-entropy.
- Batch size: 32; maximum 15 epochs.
- Early stopping on validation loss (patience 3; restore best weights).
- Training/validation/test split was participant-based using class-prefixed participant keys.

### Historical participant-level test results

The recorded evaluation used 80 test participants (40 ASD and 40 TD). Segment-level predictions were averaged per participant before classification.

| Metric | Result |
|---|---:|
| Accuracy | 51.25% |
| Balanced accuracy | 51.25% |
| Precision | 51.16% |
| Sensitivity (recall) | 55.00% |
| Specificity | 47.50% |
| F1-score | 53.01% |
| ROC-AUC | 0.5394 |

Confusion matrix (actual rows; predicted columns):

|  | Predicted TD | Predicted ASD |
|---|---:|---:|
| Actual TD | 19 | 21 |
| Actual ASD | 18 | 22 |

These historical results are close to chance and indicate limited discrimination on that evaluation set. They do **not** establish reliable ASD-versus-TD classification or clinical validity. They are research results, not a performance guarantee for an individual uploaded video. The application's inference uses one selected frame per uploaded video; do not equate that application workflow with the participant-level aggregation protocol used for the historical experiment.

## Dataset and research-data handling

The video CNN experiment used the **OpenPose ADOS Dataset**, Zenodo record [10.5281/zenodo.22641170](https://doi.org/10.5281/zenodo.22641170), version 3.

The dataset record describes 160 children (80 ASD and 80 TD). The research archive is maintained outside this repository under the project's research-data directory. The original archive checksum was checked against the dataset record by the project developer.

The dataset record identifies a **CC BY 4.0** licence. This does not remove the need to check participant privacy, consent, institutional permissions, underlying video rights, and the dataset's applicable conditions before processing, publication, or redistribution. Do not assume that this repository grants access to the dataset.

Original research data should remain unchanged. Keep raw and processed data separate and retain source, licence, access, checksum, and processing records.

## Testing status

The following checks have been reported by the project developer:

- Django system check passed.
- Python compilation check for the corrected frame-extraction script passed.
- Eight sampled frames were checked for the expected 64 × 64 × 3 dimensions.
- A real video upload was processed through the application and a result was persisted in MySQL.
- Django automated tests: 14 passed using the project's isolated test settings and in-memory SQLite database.
- Additional developer-reported application test runs covered authentication, questionnaire, video assessment, dashboard, and data-access checks.

The automated video test mocks the external processing subprocess; it does not by itself validate real CNN inference. The real-upload test was performed separately. These software tests do not constitute clinical validation or prove diagnostic performance.

## Known limitations

- ReSense is a preliminary screening-support project, not a diagnostic system.
- The questionnaire and video workflows are separate; there is no combined multimodal score.
- The video CNN has limited historical test performance (51.25% accuracy and ROC-AUC 0.5394 at participant level).
- The model score is not calibrated as a clinical probability.
- Runtime video inference uses one selected frame from the eight extracted frames.
- The trained model and research dataset are stored outside the repository, so a fresh clone does not contain everything required to run video inference.
- The current settings and dependency versions are development-era configuration and need a security and compatibility review before deployment.
- Clinical validation, prospective evaluation, and assessment of generalization to independent populations have not been established.

## Repository structure (key files)

```text
ReSense/
├── manage.py
├── requirements.txt
├── main.py                       # OpenCV frame extraction
├── process_video.py              # Video processing orchestration
├── video_cnn_inference.py        # Selected-frame CNN inference
├── textutils/
│   ├── questionnaire.py           # Q-CHAT-10 scoring logic
│   ├── models.py                  # Questionnaire/video result models
│   ├── views.py                   # Django request and assessment workflows
│   ├── settings.py
│   └── test_settings.py           # Isolated automated-test settings
├── templates/                     # Django templates
├── static/                        # Static assets and upload directory
└── output_frames/                 # Generated frame output (runtime)
```

## Academic and ethical use

When describing or presenting ReSense:

- Use the term **AI-assisted autism screening and behavioral assessment system**.
- Describe outputs as preliminary screening support.
- Do not claim clinical diagnosis, clinical validation, or reliable diagnostic performance.
- Report the historical CNN evaluation honestly, including its limitations.
- Do not merge results from separate datasets or research experiments unless participant-level linkage and permissions are documented.
- Cite the source dataset and relevant research publications when using their data or methods.

## Citation

If you refer to the dataset used in the video CNN experiment, cite the dataset record:

> S. Natraj, N. Kojovic, T. Maillart, and M. Schaer, “OpenPose ADOS Dataset,” Zenodo, version 3, 2026, doi: [10.5281/zenodo.22641170](https://doi.org/10.5281/zenodo.22641170).

## Disclaimer

ReSense provides preliminary screening support only. It is not a medical diagnostic system and must not replace professional clinical assessment or diagnosis. Do not use its questionnaire labels or experimental video-model outputs as the sole basis for healthcare decisions.

---

**Project repository:** [https://github.com/Praveen-dev970/ReSense](https://github.com/Praveen-dev970/ReSense)

_Last updated: 2 December 2026_
