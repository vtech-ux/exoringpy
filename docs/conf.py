"""Sphinx configuration for the ExoRingPy website.

Build:  python -m sphinx -b html -d docs/_build/doctrees docs site      (from the repository root)
The built ``site/`` folder is committed and served as-is by Vercel (see vercel.json).
"""

import os
import sys
import warnings

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
warnings.filterwarnings("ignore")

import exoringpy  # noqa: E402

project = "ExoRingPy"
copyright = "2026, ExoRingPy contributors"
release = exoringpy.__version__
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_gallery.gen_gallery",
    "sphinx_copybutton",
]

autosummary_generate = True
autodoc_member_order = "bysource"
autodoc_typehints = "description"
napoleon_numpy_docstring = True
napoleon_google_docstring = False
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

sphinx_gallery_conf = {
    "examples_dirs": ["tutorials", "gallery"],
    "gallery_dirs": ["auto_tutorials", "auto_gallery"],
    "filename_pattern": r"plot_",  # no path separator: must also work on Windows
    "within_subsection_order": "FileNameSortKey",
    "matplotlib_animations": True,
    "remove_config_comments": True,
    "download_all_examples": False,
    "show_memory": False,
    "min_reported_time": 9999,
    "reset_modules": ("matplotlib",),
}

exclude_patterns = ["_build", "benchmark_results.json", "tutorials/README.rst", "gallery/README.rst"]
templates_path = ["_templates"]

html_theme = "pydata_sphinx_theme"
html_title = "ExoRingPy"
html_static_path = ["_static", "images"]  # images/ is shared with the README
html_css_files = ["custom.css"]
html_logo = "_static/logo.svg"
html_favicon = "_static/logo.svg"
html_show_sourcelink = False
html_copy_source = False  # keeps the deployed site small
html_theme_options = {
    "github_url": "https://github.com/vtech-ux/exoringpy",
    "navbar_align": "left",
    "header_links_before_dropdown": 6,
    "show_toc_level": 2,
    "secondary_sidebar_items": ["page-toc"],
    "footer_start": ["copyright", "analytics-notice"],
    "footer_end": ["sphinx-version"],
    "logo": {"text": "ExoRingPy"},
    "pygments_light_style": "friendly",
    "pygments_dark_style": "monokai",
}
html_sidebars = {"index": [], "mission": [], "install": []}
