"""Regression tests for FizzScribe's dependency-free formatting helpers."""

import unittest
from types import SimpleNamespace

from utils import (
    build_srt,
    format_duration,
    format_segment,
    format_speed_ratio,
    format_srt_timestamp,
    format_timestamp,
)


class TimestampTests(unittest.TestCase):
    def test_segment_timestamp_without_hours(self):
        self.assertEqual(format_timestamp(2.9), "[0:02]")

    def test_segment_timestamp_with_hours(self):
        self.assertEqual(format_timestamp(3661), "[1:01:01]")

    def test_negative_segment_timestamp_is_clamped(self):
        self.assertEqual(format_timestamp(-4), "[0:00]")

    def test_srt_timestamp_rounds_milliseconds(self):
        self.assertEqual(format_srt_timestamp(2.4567), "00:00:02,457")

    def test_srt_timestamp_carries_into_next_second(self):
        self.assertEqual(format_srt_timestamp(1.9999), "00:00:02,000")


class TranscriptFormattingTests(unittest.TestCase):
    def test_build_srt_numbers_cues_and_formats_timing(self):
        result = build_srt([
            (0.0, 1.25, "Hello"),
            (1.25, 2.5, "World"),
        ])
        self.assertEqual(
            result,
            "1\n00:00:00,000 --> 00:00:01,250\nHello\n\n"
            "2\n00:00:01,250 --> 00:00:02,500\nWorld\n",
        )

    def test_build_srt_returns_newline_for_empty_entries(self):
        self.assertEqual(build_srt([]), "\n")

    def test_format_segment_strips_text(self):
        segment = SimpleNamespace(text="  hello world  ", words=None)
        self.assertEqual(format_segment(segment), "hello world")

    def test_format_segment_includes_word_timestamps_when_available(self):
        words = [
            SimpleNamespace(word=" Hello", start=0.2),
            SimpleNamespace(word=" world", start=1.7),
        ]
        segment = SimpleNamespace(text="Hello world", words=words)
        self.assertEqual(
            format_segment(segment, word_timestamps=True),
            "Hello [0:00] world [0:01]",
        )

    def test_format_segment_falls_back_to_segment_text_without_word_data(self):
        segment = SimpleNamespace(text=" fallback text ", words=[])
        self.assertEqual(
            format_segment(segment, word_timestamps=True),
            "fallback text",
        )

    def test_format_segment_ignores_empty_text(self):
        self.assertEqual(format_segment(SimpleNamespace(text="  ")), "")


class DurationTests(unittest.TestCase):
    def test_duration_formats_minutes_and_seconds(self):
        self.assertEqual(format_duration(125), "2m 05s")

    def test_duration_formats_hours(self):
        self.assertEqual(format_duration(3661), "1h 01m 01s")

    def test_speed_ratio_reports_realtime_multiple(self):
        self.assertEqual(format_speed_ratio(60, 5), "12.0x realtime")

    def test_speed_ratio_handles_zero_elapsed_time(self):
        self.assertEqual(format_speed_ratio(60, 0), "n/a")


if __name__ == "__main__":
    unittest.main()
