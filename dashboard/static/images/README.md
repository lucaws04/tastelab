# TasteLab Dashboard: images

This folder holds the images of the dashboard.

```
images/
├── buas.gif           # BUas logo (navigation bar and favicon)
├── 404.jpg            # Image on the 404 page
└── 500.jpg            # Image on the 500 page
```

## Logo (`buas.gif`)

`base.html` uses the logo in the navigation bar and as the icon in the browser tab:

```html
<img src="{{ url_for('static', filename='images/buas.gif') }}"
     alt="Logo"
     width="40" height="40">
```

## Error pages

`404.html` shows `404.jpg` when a page does not exist:

```html
<img src="{{ url_for('static', filename='images/404.jpg') }}"
     alt="404 - page not found">
```

`500.html` shows `500.jpg` when the server runs into an error:

```html
<img src="{{ url_for('static', filename='images/500.jpg') }}"
     alt="500 - internal server error">
```

## Adding images

1. Compress and resize the image.
2. Put it in this folder.
3. Link it with Flask's URL helper:
   ```python
   url_for('static', filename='images/filename.png')
   ```
4. Add it to this README.

## Naming

- Use lowercase with hyphens, like `buas.gif` and `404.jpg`.
- Pick names that describe the image: `500.jpg`, not `error5.jpg`.
- No spaces in file names.

---

Last updated: December 2026

Developed by: Ayumi K.
