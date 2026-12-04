# TasteLab Dashboard: templates

This folder holds the HTML templates of the dashboard. They use Jinja2 and Flask's template inheritance: `base.html` contains the page structure, the navigation and the shared styling, and every other page extends it.

## Templates

```
templates/
├── 404.html (page not found)
├── 500.html (server error)
├── add-experiment.html (add an experiment by hand)
├── base.html (base template)
├── detection-tracking.html (computer vision results)
├── experiments.html (experiment overview)
├── help.html (help page)
├── home.html (home page)
├── login.html (login)
├── logout.html (not used: /logout redirects to /login)
├── manual-annotation-label.html (labeling one job)
├── manual-annotation.html (overview of labeling jobs)
├── privacy-policy.html (privacy policy, sample text)
├── profile.html (user profile)
├── signup.html (sign-up)
├── single-experiment.html (experiment detail page)
├── speech-to-text.html (transcript and NLP results)
└── terms-of-service.html (terms of service, sample text)
```

## Base and home

### `base.html`

Every page extends this template. It contains the HTML structure, the navigation, the footer, the CSS and JavaScript libraries (loaded from CDNs), the flash messages and shared UI parts.

```jinja
{% extends 'base.html' %}
{% block content %}
    <!-- Your content here -->
{% endblock %}
```

### `home.html`

The home page: statistics for all experiments, quick actions, an overview of the selected experiment, a participant trend chart, a tag chart and recent activity.

Route: `/`

## Accounts

### `login.html`

Login with email and password, with a link to the sign-up page.

Route: `/login`

### `signup.html`

The sign-up form. It checks the length of the email address, the names and the password.

Route: `/sign-up`

### `logout.html`

Not used. `/logout` logs the user out and redirects to `/login` with a message.

### `profile.html`

Shows the user's details and lets them change their name and email after confirming their password. The change-password button and the photo upload are only in the interface; the backend does not handle them.

Route: `/profile`

## Experiments

### `add-experiment.html`

A form to add an experiment by hand: title, date, description, number of participants, duration and tags.

Route: `/experiments/add-experiment`

### `experiments.html`

The overview of all experiments, with tag and month filters and the option to archive and restore experiments.

Route: `/experiments`

### `single-experiment.html`

The detail page of one experiment: metadata, the AI summary, the first transcript lines with their emotions, an emotion chart, questions and action items, a movement heatmap and a timeline slider that replays where participants were.

Route: `/experiments/<id>`

## Analysis pages

### `detection-tracking.html`

The computer vision results: a heatmap of the camera zones, tracking statistics per participant and a timeline.

Route: `/detection-tracking`

### `speech-to-text.html`

The NLP results: the transcript with timestamps, the summary, highlights, action items, moments with mixed emotions and the questions people asked.

Route: `/speech-to-text`

### `manual-annotation.html` and `manual-annotation-label.html`

The overview of labeling jobs and the page where researchers label person crops. Both need a MinIO server with labeling jobs from the pipeline.

Routes: `/manual-annotation` and `/manual-annotation/job/<job_id>`

## Information pages

### `help.html`

Explanations of the features, a step-by-step labeling guide and a FAQ, with a search box.

Route: `/help`

### `privacy-policy.html` and `terms-of-service.html`

Sample legal text for the student project. A note at the top of each page says it is not a legal document.

Routes: `/privacy-policy` and `/terms-of-service`

## Error pages

`404.html` is shown when a page does not exist, and `500.html` when the server runs into an error. Both show an image and a Go Back button.

## Conventions

### Blocks

`base.html` defines these blocks:

- `{% block title %}`: the page title
- `{% block head %}` and `{% block extra_css %}`: extra tags and stylesheets in the page head
- `{% block content %}`: the main content, including page-specific scripts

### Flash messages

```jinja
{% with messages = get_flashed_messages(with_categories=true) %}
    {% if messages %}
        <!-- Show the messages -->
    {% endif %}
{% endwith %}
```

### Static files

```jinja
<link rel="stylesheet" href="{{ url_for('static', filename='css/home.css') }}">
<img src="{{ url_for('static', filename='images/buas.gif') }}" alt="Logo">
```

### URLs

```jinja
<a href="{{ url_for('views.experiments') }}">Experiments</a>
<a href="{{ url_for('views.speech_to_text', exp_id=experiment.id) }}">Speech to text</a>
```

## Styling and scripts

The templates combine Bootstrap 5, the stylesheets in `static/css/` and a few inline styles. Page-specific JavaScript sits in a `<script>` tag inside the `content` block. Libraries such as Chart.js, ApexCharts and Font Awesome are loaded from CDNs in `base.html`.

## Adding a template

1. Create the file in this folder and extend `base.html`:
   ```jinja
   {% extends 'base.html' %}
   {% block title %}Page title{% endblock %}
   {% block content %}
   <div class="container">
       <h1>Page heading</h1>
   </div>
   {% endblock %}
   ```
2. Add a route in `views.py`.
3. Add the template to this README.
4. Check the layout on a phone and a desktop.

When you show data, use Jinja2 filters such as `{{ value|default('N/A') }}` for missing values. Jinja2 escapes user input by default.

## Known limitations

- The forms have no CSRF protection, because the app does not use Flask-WTF.
- The change-password button and the profile photo upload are not implemented.

## Related files

- Routes: `views.py` and `auth.py` in the dashboard folder
- Styles: `static/css/`
- Base layout: `base.html`

---

Last updated: December 2026

Developed by: Ayumi K.
