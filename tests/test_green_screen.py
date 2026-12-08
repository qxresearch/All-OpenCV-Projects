import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "Neural style transfer"
    / "Green screen effect.py"
)
spec = importlib.util.spec_from_file_location("green_screen", SOURCE)
green_screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(green_screen)


class GreenScreenTests(unittest.TestCase):
    def setUp(self):
        self.foreground = np.array(
            [[[0, 255, 0], [0, 0, 255]], [[255, 0, 0], [10, 220, 10]]], dtype=np.uint8
        )
        self.background = np.full((2, 2, 3), [10, 20, 30], dtype=np.uint8)

    def test_replaces_green_and_preserves_foreground_colors(self):
        result = green_screen.replace_background(self.foreground, self.background)
        np.testing.assert_array_equal(
            result,
            [[[10, 20, 30], [0, 0, 255]], [[255, 0, 0], [10, 20, 30]]],
        )
        self.assertEqual(result.dtype, np.uint8)

    def test_resizes_a_different_sized_background(self):
        result = green_screen.replace_background(
            self.foreground, self.background[:1, :1]
        )
        expected = green_screen.replace_background(self.foreground, self.background)
        np.testing.assert_array_equal(result, expected)

    def test_does_not_modify_input_images(self):
        original_foreground = self.foreground.copy()
        original_background = self.background.copy()
        result = green_screen.replace_background(self.foreground, self.background)
        result[:] = 0
        np.testing.assert_array_equal(self.foreground, original_foreground)
        np.testing.assert_array_equal(self.background, original_background)

    def test_rejects_invalid_images(self):
        invalid_images = [
            None,
            np.zeros((2, 2), dtype=np.uint8),
            np.zeros((0, 2, 3), dtype=np.uint8),
            np.zeros((2, 2, 3)),
        ]
        for invalid in invalid_images:
            for position in (0, 1):
                with self.subTest(
                    position=position, shape=getattr(invalid, "shape", None)
                ):
                    images = [self.foreground, self.background]
                    images[position] = invalid
                    with self.assertRaises(ValueError):
                        green_screen.replace_background(*images)

    def test_command_writes_image_from_paths_with_spaces(self):
        with tempfile.TemporaryDirectory() as directory:
            foreground = Path(directory) / "green screen.png"
            background = Path(directory) / "new background.png"
            output = Path(directory) / "result.png"
            cv2.imwrite(str(foreground), self.foreground)
            cv2.imwrite(str(background), self.background[:1, :1])
            self.assertEqual(
                green_screen.main(
                    [
                        "--foreground",
                        str(foreground),
                        "--background",
                        str(background),
                        "--output",
                        str(output),
                    ]
                ),
                0,
            )
            np.testing.assert_array_equal(
                cv2.imread(str(output)),
                green_screen.replace_background(self.foreground, self.background),
            )

    def test_missing_image_is_a_cli_error(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = str(Path(directory) / "missing.png")
            error = io.StringIO()
            with (
                contextlib.redirect_stderr(error),
                self.assertRaises(SystemExit) as raised,
            ):
                green_screen.main(
                    [
                        "--foreground",
                        missing,
                        "--background",
                        missing,
                        "--output",
                        str(Path(directory) / "result.png"),
                    ]
                )
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("could not read image", error.getvalue())

    def test_unwritable_output_is_a_cli_error(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.png"
            cv2.imwrite(str(source), self.foreground)
            for output in (
                Path(directory) / "missing" / "result.png",
                Path(directory) / "result.unsupported",
            ):
                with self.subTest(output=output):
                    error = io.StringIO()
                    with (
                        contextlib.redirect_stderr(error),
                        self.assertRaises(SystemExit) as raised,
                    ):
                        green_screen.main(
                            [
                                "--foreground",
                                str(source),
                                "--background",
                                str(source),
                                "--output",
                                str(output),
                            ]
                        )
                    self.assertEqual(raised.exception.code, 2)
                    self.assertIn("could not write image", error.getvalue())


if __name__ == "__main__":
    unittest.main()
