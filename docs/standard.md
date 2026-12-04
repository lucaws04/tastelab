# Project standards: naming conventions and folder structure

These conventions keep the code consistent and easy to read. They apply to code, configuration and new files. Reports, notebooks and other existing documents keep their original names.

## Naming conventions

### General rules

- Use English for all names (files, folders, variables, functions).
- Be descriptive and consistent.
- Avoid abbreviations unless they are widely known (for example `id` or `url`).
- Separate words with the case format that fits the context.

### snake_case

Use snake_case for:

- file names: `data_import.py`, `train_model.py`
- folder names: `data_processing/`, `model_utils/`
- function and variable names: `load_data()`, `emotion_labels`

### PascalCase

Use PascalCase for class names: `TextPreprocessor`, `EmotionClassifier`.

### camelCase

Use camelCase only for JSON keys, when an external API requires it.

## Folder structure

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
│   ├── docs/                                       # Dashboard documentation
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
├── .gitignore                                      # Files that git ignores
├── .pre-commit-config.yaml                         # Pre-commit hooks
├── docker_compose.yml                              # Docker Compose configuration for the dashboard
└── README.md                                       # Project overview
```

## File naming rules

- Use snake_case for file names.
- Keep file names short and make them describe the content or purpose.
- Avoid repeated prefixes or suffixes (`model_model.py` is wrong).

| File type      | Example                   |
| -------------- | ------------------------- |
| Python scripts | `train_model.py`          |
| Config files   | `model_config.yaml`       |
| Test files     | `test_data_processing.py` |
| Notebook files | `eda_emotions.ipynb`      |
