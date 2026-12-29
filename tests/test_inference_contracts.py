"""
Image inference contract tests.

Run from the project root:
    python -m pytest -q

These tests validate image inputs without downloading a model checkpoint.
"""

from pathlib import Path
import sys

from PIL import Image

PROJECT_FOLDER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_FOLDER))

from inference import validate_image_upload


def test_image_validation_accepts_rgb_image():
    image = Image.new("RGB", (32, 32))
    assert validate_image_upload(image)


def test_image_validation_accepts_grayscale_image():
    image = Image.new("L", (32, 32))
    assert validate_image_upload(image)


def test_image_validation_rejects_non_image_values():
    assert not validate_image_upload(None)
    assert not validate_image_upload("not an image")


def test_image_validation_rejects_images_larger_than_limit():
    image = Image.new("RGB", (2049, 10))
    assert not validate_image_upload(image)
