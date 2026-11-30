"""eval/overlay.py 그리기 단계 테스트 (모델·실제 영상 없이). 실행: python -m unittest discover -s tests -t . -v"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pandas as pd

from eval.overlay import RESULT_COLORS, render, result_label

EVAL_CFG = {"blur_margin": 0.15, "blur_kernel_frac": 0.5, "blur_plate_frac": 0.4}
SITE_CFG = {
    "crosswalk": {"corners_px": [[20, 60], [140, 60], [140, 100], [20, 100]]},
    "other_crosswalks_px": {"near": [[5, 10], [15, 10], [15, 50], [5, 50]]},
}
N_FRAMES, FPS, SIZE = 12, 10.0, (160, 120)


def write_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
    rng = np.random.default_rng(0)
    for _ in range(N_FRAMES):
        writer.write(rng.integers(0, 256, (SIZE[1], SIZE[0], 3), dtype=np.uint8))
    writer.release()


def read_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


class ResultLabelTest(unittest.TestCase):
    def test_ped_only_when_no_red_judgment(self):
        # 적색 판정이 없거나(None·nan) 판정 대상이 아니면(na·exclude) 보행자 글자만
        for red in (None, float("nan"), "na", "exclude"):
            self.assertEqual(result_label("yield", red), ("양보", RESULT_COLORS["yield"]))

    def test_red_judgment_is_appended(self):
        self.assertEqual(result_label("yield", "stopped"), ("양보 · 일시정지", RESULT_COLORS["yield"]))
        self.assertEqual(result_label("no_yield", "stopped"), ("미양보 · 일시정지", RESULT_COLORS["no_yield"]))

    def test_not_stopped_uses_violation_color(self):
        self.assertEqual(result_label("yield", "not_stopped"), ("양보 · 미정지", RESULT_COLORS["no_yield"]))
        self.assertEqual(result_label("exclude", "not_stopped"), ("제외 · 미정지", RESULT_COLORS["no_yield"]))

    def test_stopped_minor_is_shown_like_stopped(self):
        # 경미 정지는 보통 모드에서 위반이 아니므로 일시정지와 같은 색
        self.assertEqual(result_label("yield", "stopped_minor"), ("양보 · 일시정지(경미)", RESULT_COLORS["yield"]))

    def test_unjudged_red_is_shown(self):
        # 신호·정지 여부를 알 수 없어 뺀 차는 "양보"만 보이지 않게 한다. 다른 사유나 사유 없는 제외는 그대로
        for reason in ("signal_unknown", "stopline_hidden", "zone_unseen"):
            self.assertEqual(result_label("yield", "exclude", None, reason), ("양보 · 정지 판정 불가", RESULT_COLORS["yield"]))
        for reason in (None, float("nan"), "rturn_signal", "camera_moved"):
            self.assertEqual(result_label("yield", "exclude", None, reason), ("양보", RESULT_COLORS["yield"]))
        self.assertEqual(result_label("yield", "na", None, "signal_unknown"), ("양보", RESULT_COLORS["yield"]))

    def test_exclude_reason_is_appended(self):
        for reason, text in (("camera_moved", "카메라 이동"), ("occluded", "가림 의심"), ("not_right_turn", "우회전 아님")):
            self.assertEqual(result_label("exclude", "exclude", reason), (f"제외({text})", RESULT_COLORS["exclude"]))

    def test_exclude_without_known_reason_is_plain(self):
        # 이유가 비었거나(None·nan) 모르는 값이면 "제외"만, 제외가 아니면 이유를 붙이지 않는다
        for reason in (None, float("nan"), "", "something_new"):
            self.assertEqual(result_label("exclude", None, reason), ("제외", RESULT_COLORS["exclude"]))
        self.assertEqual(result_label("yield", None, "camera_moved"), ("양보", RESULT_COLORS["yield"]))


class RenderTest(unittest.TestCase):
    def test_renders_with_red_result_column(self):
        tracks = pd.DataFrame({
            "frame": range(N_FRAMES), "track_id": 7, "cls": "vehicle", "x1": 10, "y1": 60, "x2": 50, "y2": 100,
        })
        judged = pd.DataFrame({"track_id": [7], "t_enter_s": [0.6], "ped_result": ["yield"], "red_result": ["not_stopped"]})
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "src.mp4", Path(tmp) / "out.mp4"
            write_video(src)
            with mock.patch("eval.overlay.put_korean") as put_korean:
                render(str(src), [], tracks, judged, SITE_CFG, EVAL_CFG, str(out))
            self.assertEqual(len(read_frames(out)), N_FRAMES)
        self.assertEqual(put_korean.call_args.args[1], "양보 · 미정지")
        self.assertEqual(put_korean.call_args.args[4], RESULT_COLORS["no_yield"])

    def test_renders_exclude_reason_from_judged(self):
        tracks = pd.DataFrame({
            "frame": range(N_FRAMES), "track_id": 7, "cls": "vehicle", "x1": 10, "y1": 60, "x2": 50, "y2": 100,
        })
        judged = pd.DataFrame({
            "track_id": [7], "t_enter_s": [0.6], "ped_result": ["exclude"], "ped_exclude_reason": ["camera_moved"],
            "red_result": ["exclude"],
        })
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "src.mp4", Path(tmp) / "out.mp4"
            write_video(src)
            with mock.patch("eval.overlay.put_korean") as put_korean:
                render(str(src), [], tracks, judged, SITE_CFG, EVAL_CFG, str(out))
        self.assertEqual(put_korean.call_args.args[1], "제외(카메라 이동)")

    def test_label_starts_at_exit_entry(self):
        # 글자는 출구 횡단보도 진입 시각(0.55초)부터: 12프레임(10fps) 중 6~11번 프레임에서만 그린다
        tracks = pd.DataFrame({
            "frame": range(N_FRAMES), "track_id": 7, "cls": "vehicle", "x1": 10, "y1": 60, "x2": 50, "y2": 100,
        })
        judged = pd.DataFrame({"track_id": [7], "t_enter_s": [0.55], "ped_result": ["yield"]})
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "src.mp4", Path(tmp) / "out.mp4"
            write_video(src)
            with mock.patch("eval.overlay.put_korean") as put_korean:
                render(str(src), [], tracks, judged, SITE_CFG, EVAL_CFG, str(out))
        self.assertEqual(put_korean.call_count, 6)

    def test_output_matches_input_length_and_size(self):
        tracks = pd.DataFrame({
            "frame": range(N_FRAMES),
            "track_id": 7,
            "cls": "vehicle",
            "x1": [10 + 5 * f for f in range(N_FRAMES)],
            "y1": 30,
            "x2": [50 + 5 * f for f in range(N_FRAMES)],
            "y2": 70,
        })
        judged = pd.DataFrame({"track_id": [7], "t_enter_s": [0.6], "ped_result": ["no_yield"]})
        blur_boxes = [[("vehicle", 10 + 5 * f, 30, 50 + 5 * f, 70)] for f in range(N_FRAMES)]
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "src.mp4", Path(tmp) / "out.mp4"
            write_video(src)
            render(str(src), blur_boxes, tracks, judged, SITE_CFG, EVAL_CFG, str(out))
            frames = read_frames(out)
        self.assertEqual(len(frames), N_FRAMES)
        self.assertEqual(frames[0].shape, (SIZE[1], SIZE[0], 3))

    def test_empty_tracks_and_judged(self):
        tracks = pd.DataFrame(columns=["frame", "track_id", "cls", "x1", "y1", "x2", "y2"])
        judged = pd.DataFrame(columns=["track_id", "t_enter_s", "ped_result"])
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "src.mp4", Path(tmp) / "out.mp4"
            write_video(src)
            render(str(src), [], tracks, judged, SITE_CFG, EVAL_CFG, str(out))
            self.assertEqual(len(read_frames(out)), N_FRAMES)

    def test_draws_area_px_when_given(self):
        area = [[20, 60], [150, 55], [140, 100], [20, 100], [10, 80]]
        site = {**SITE_CFG, "crosswalk": {**SITE_CFG["crosswalk"], "area_px": area}}
        tracks = pd.DataFrame(columns=["frame", "track_id", "cls", "x1", "y1", "x2", "y2"])
        judged = pd.DataFrame(columns=["track_id", "t_enter_s", "ped_result"])
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "src.mp4", Path(tmp) / "out.mp4"
            write_video(src)
            with mock.patch("eval.overlay.cv2.polylines") as polylines:
                render(str(src), [], tracks, judged, site, EVAL_CFG, str(out))
        self.assertEqual(polylines.call_args_list[0].args[1][0].tolist(), area)



if __name__ == "__main__":
    unittest.main()
