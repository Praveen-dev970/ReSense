import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import process_video


class ProcessVideoCleanupTests(unittest.TestCase):

    @patch("process_video.shutil.rmtree")
    @patch("process_video.predict_video_folder")
    @patch("process_video.extract_frames")
    def test_extracted_frames_are_removed_after_success(
        self, mock_extract, mock_predict, mock_rmtree
    ):
        output_dir = Path("temporary-test-frames")
        mock_extract.return_value = (output_dir, 100, 8)
        mock_predict.return_value = {
            "predicted_class": "TD",
            "model_score": 0.2,
            "selected_frame": "frame_004.jpg",
            "frames_processed": 8,
        }

        with patch.object(sys, "argv", ["process_video.py", "sample.mp4"]):
            with contextlib.redirect_stdout(io.StringIO()):
                result = process_video.main()

        self.assertEqual(result, 0)
        mock_rmtree.assert_called_once_with(output_dir, ignore_errors=True)

    @patch("process_video.shutil.rmtree")
    @patch("process_video.predict_video_folder", side_effect=RuntimeError("inference failed"))
    @patch("process_video.extract_frames")
    def test_extracted_frames_are_removed_after_inference_failure(
        self, mock_extract, mock_predict, mock_rmtree
    ):
        output_dir = Path("temporary-test-frames")
        mock_extract.return_value = (output_dir, 100, 8)

        with patch.object(sys, "argv", ["process_video.py", "sample.mp4"]):
            with contextlib.redirect_stderr(io.StringIO()):
                result = process_video.main()

        self.assertEqual(result, 1)
        mock_rmtree.assert_called_once_with(output_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
