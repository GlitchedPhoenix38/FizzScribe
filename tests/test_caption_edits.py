"""Regression coverage for safe caption correction without model downloads."""
import unittest

from utils import apply_transcript_edits, build_srt, parse_srt_entries


class CaptionEditTests(unittest.TestCase):
    def setUp(self):
        self.entries = [(0.125, 1.275, "Helo"), (1.995, 3.456, "दुनिया")]
        self.document = build_srt(self.entries)

    def test_srt_round_trip_with_exact_millisecond_times(self):
        self.assertEqual(parse_srt_entries(self.document), self.entries)

    def test_windows_line_endings(self):
        self.assertEqual(parse_srt_entries(self.document.replace("\n", "\r\n")), self.entries)

    def test_timestamped_correction_preserves_times(self):
        result = apply_transcript_edits(
            "[0:00] Helo\n[0:01] दुनिया",
            "[0:00] Hello\n[0:01] नई दुनिया",
            self.entries,
        )
        self.assertEqual(result, [(0.125, 1.275, "Hello"), (1.995, 3.456, "नई दुनिया")])
        self.assertEqual(
            [line for line in build_srt(result).splitlines() if " --> " in line],
            [line for line in self.document.splitlines() if " --> " in line],
        )

    def test_untimed_correction_preserves_literal_brackets(self):
        original = [(5.0, 6.0, "[0:05] is literal")]
        self.assertEqual(
            apply_transcript_edits("[0:05] is literal", "[0:06] is literal", original),
            [(5.0, 6.0, "[0:06] is literal")],
        )

    def test_timestamped_legacy_rounding_boundary(self):
        # Legacy timestamp display floors the source seconds; SRT rounds.
        self.assertEqual(
            apply_transcript_edits("[0:01] old", "[0:01] new", [(2.0, 3.0, "old")]),
            [(2.0, 3.0, "new")],
        )

    def test_no_stale_words_in_srt(self):
        revised = apply_transcript_edits("Helo\nदुनिया", "Hello\nविश्व", self.entries)
        result = build_srt(revised)
        self.assertNotIn("Helo\n", result)
        self.assertIn("विश्व", result)
        self.assertNotIn("दुनिया", result)

    def test_rejects_changed_or_missing_timestamp(self):
        for edited in ("[0:03] Hello\n[0:01] दुनिया", "Hello\n[0:01] दुनिया"):
            with self.subTest(edited=edited), self.assertRaisesRegex(ValueError, "Cue 1"):
                apply_transcript_edits("[0:00] Helo\n[0:01] दुनिया", edited, self.entries)

    def test_rejects_removed_added_or_blank_lines(self):
        for edited in ("Hello", "Hello\nExtra\nWorld", "Hello\n ", "Hello\n\nWorld"):
            with self.subTest(edited=edited), self.assertRaisesRegex(ValueError, "Keep all 2"):
                apply_transcript_edits("Helo\nदुनिया", edited, self.entries)

    def test_rejects_mismatched_legacy_history(self):
        with self.assertRaisesRegex(ValueError, "do not match"):
            apply_transcript_edits("Unrelated\nHistory", "Hello\nWorld", self.entries)

    def test_rejects_no_speech(self):
        self.assertEqual(parse_srt_entries("\n"), [])
        with self.assertRaisesRegex(ValueError, "No timed cues"):
            apply_transcript_edits("No speech detected.", "Some text", [])

    def test_rejects_malformed_srt(self):
        for doc in ("invalid", "1\n00:00:12,000 --> 00:00:01,000\na", "1\n00:61:00,000 --> 00:61:01,000\na"):
            with self.subTest(doc=doc), self.assertRaises(ValueError):
                parse_srt_entries(doc)


if __name__ == "__main__":
    unittest.main()
