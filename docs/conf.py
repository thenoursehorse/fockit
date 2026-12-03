# ruff: noqa: D100, D103
from __future__ import annotations

import importlib.metadata

from sphinx.ext.intersphinx import missing_reference

project = "fockit"
copyright = "2026 H. L. Nourse"
author = "H. L. Nourse"
try:
    version = release = importlib.metadata.version("fockit")
except importlib.metadata.PackageNotFoundError:
    version = release = "0.0.0"

extensions = [
    "myst_nb",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_immaterial",
    "sphinx.ext.autodoc",
]

# Don't show typehints/annotations
autodoc_typehints = "none"

# Show docstring types as written: they hold generics and array shapes, which
# do not parse as references
napoleon_use_param = False
napoleon_use_rtype = False
# Document dataclass fields once, from the Attributes section
napoleon_use_ivar = True

exclude_patterns = [
    "_build",
    "jupyter_execute",
    ".jupyter_cache",
    "**.ipynb_checkpoints",
    "Thumbs.db",
    ".DS_Store",
    ".env",
    ".venv",
]

html_theme = "sphinx_immaterial"
html_title = "fockit"
html_theme_options = {
    "font": False,
    "palette": [
        {
            "media": "(prefers-color-scheme: light)",
            "scheme": "default",
            "primary": "indigo",
            "toggle": {"icon": "material/weather-night", "name": "Dark mode"},
        },
        {
            "media": "(prefers-color-scheme: dark)",
            "scheme": "slate",
            "primary": "indigo",
            "toggle": {"icon": "material/weather-sunny", "name": "Light mode"},
        },
    ],
    "features": ["toc.follow"],
}

# Run a page's code cells when the page changes, and fail on any error
nb_execution_mode = "cache"
nb_execution_raise_on_error = True
nb_execution_show_tb = True
nb_merge_streams = True

# Generate anchors for headings so pages can link to e.g. page.md#heading
myst_heading_anchors = 3

myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "linkify",
    "smartquotes",
    "substitution",
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
}

nitpick_ignore = [
    # private type aliases and array shapes in Basis attribute types
    ("py:class", "OnsiteSymmetry"),
    ("py:class", "OnsiteTable"),
    ("py:class", "PermutationSymmetry"),
    ("py:class", "len"),
    ("py:class", "shape"),
]

myst_substitutions = {
    "ED": r"{abbr}`ED (exact diagonalization)`",
    "TPQ": r"{abbr}`TPQ (thermal pure quantum)`",
}


# Names in docstring types that an inventory documents under another path:
# (role, target in an inventory)
_external_targets = {
    "ndarray": ("class", "numpy.ndarray"),
}


def _resolve_external_reference(app, env, node, contnode):
    if node.get("refdomain") != "py" or node["reftarget"] not in _external_targets:
        return None
    node["reftype"], node["reftarget"] = _external_targets[node["reftarget"]]
    return missing_reference(app, env, node, contnode)


def setup(app):
    app.connect("missing-reference", _resolve_external_reference)
