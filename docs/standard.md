# Project Standards: Naming Conventions & Folder Structure
This document defines the naming conventions and folder structure standards to be followed across the project to ensure consistency, readability, and maintainability of the codebases.

## Naming Conventions
### General Rules
- Use English for all names (files, folders, variables, functions).
- Be descriptive and consistent.
- Avoid abbreviations unless widely recognized (e.g., `id`, `url`).
- Separate words using appropriate case formats depending on context.

### Snake Case: `snake_case`
Use snake_case for:
- File names: `data_import.py`, `train_model.py`
- Folder names: `data_processing/`, `model_utils/`
- Function and variable names: `load_data()`, `emotion_labels`

### Pascal Case: `PascalCase`
Use PascalCase for:
- Class names: `TextPreprocessor`, `EmotionClassifier`

### Camel Case: `camelCase`
Use camelCase only for:
- JSON keys (if interacting with external APIs that require it)

## Folder Structure
```
tastelab/
│
├── computer_vision/                                # Person tracking and re-identification
│   ├── Iterations/                                 # Model training iterations and evaluation report
│   └── pipeline/                                   # Person re-identification pipeline code
│
├── config/                                         # Dagster and rclone configuration
│
├── deployment/
│   └── cli/                                        # Video organizer CLI
│
├── dashboard/                                      # TasteLab Dashboard source code
│   ├── docs/                                       # Dashboard-specific documentation
│   ├── static/                                     # Static assets (CSS, images)
│   └── templates/                                  # HTML templates for Flask
│
├── docs/                                           # Project documentation
│   ├── reports/                                    # Reports and compliance documents
│   └── visuals/                                    # Diagrams and floor plan
│
├── pipeline/                                       # TasteLab Dagster pipeline code
│
├── whisper_school_02/                              # Speech-to-text with speaker diarization
│   └── whisper_school_02/                          # Source code and documentation
│
├── .flake8                                         # flake8 configuration
├── .gitignore                                      # Files to ignore in version control
├── .pre-commit-config.yaml                         # Pre-commit hooks configuration
├── docker_compose.yml                              # Docker Compose configuration for the dashboard
└── README.md                                       # Project overview
```

## File Naming Rules
- Use `snake_case` for all file names.
- File names should be short and descriptive of their content or purpose.
- Avoid redundant prefixes/suffixes (e.g., model_model.py is incorrect).

| File Type      | Example                   |
| -------------- | ------------------------- |
| Python scripts | `train_model.py`          |
| Config files   | `model_config.yaml`       |
| Test files     | `test_data_processing.py` |
| Notebook files | `eda_emotions.ipynb`      |
