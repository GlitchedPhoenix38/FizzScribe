"""Helper utilities for formatting transcription output.

Pure functions that turn faster-whisper segments into the FoziScribe-style
text and SRT formats used by the Gradio UI.
"""

from __future__ import annotations


def format_timestamp(seconds: float) -> str:
    """Format seconds as a FoziScribe-style segment timestamp.

    Examples:
        format_timestamp(0)      -> "[0:00]"
        format_timestamp(2.4)    -> "[0:02]"
        format_timestamp(4.9)    -> "[0:04]"
        format_timestamp(3661)   -> "[1:01:01]"
    """
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"[{hours}:{minutes:02d}:{secs:02d}]"
    return f"[{minutes}:{secs:02d}]"


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as an SRT timestamp, e.g. "00:00:02,400"."""
    ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_segment(segment, word_timestamps: bool = False) -> str:
    """Return the plain text of a faster-whisper segment.

    If ``word_timestamps`` is True and the segment carries per-word timing,
    each word is annotated with its own timestamp, e.g.
    "Hello [0:00] world [0:01]."
    """
    text = getattr(segment, "text", "") or ""
    text = text.strip()
    if not text:
        return ""

    if word_timestamps and getattr(segment, "words", None):
        words = []
        for word in segment.words:
            word_text = (getattr(word, "word", "") or "").strip()
            if not word_text:
                continue
            words.append(f"{word_text} {format_timestamp(word.start)}")
        if words:
            return " ".join(words)
    return text


def build_srt(entries) -> str:
    """Build a complete .srt document from a list of (start, end, text) tuples."""
    blocks = []
    for index, (start, end, text) in enumerate(entries, start=1):
        if not text:
            continue
        blocks.append(
            f"{index}\n"
            f"{format_srt_timestamp(start)} --> {format_srt_timestamp(end)}\n"
            f"{text}"
        )
    return "\n\n".join(blocks) + "\n"


def format_duration(seconds: float) -> str:
    """Format seconds as a human-readable duration, e.g. "2m 05s"."""
    seconds = max(0, int(round(seconds)))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def format_speed_ratio(audio_seconds: float, elapsed: float) -> str:
    """Return how much faster than realtime transcription ran, e.g. "12.3x"."""
    if audio_seconds and elapsed > 0:
        return f"{audio_seconds / elapsed:.1f}x realtime"
    return "n/a"


def parse_srt_entries(document: str) -> list[tuple[float, float, str]]:
    """Read FizzScribe's generated SRT format, keeping millisecond precision."""
    import re

    def seconds(value: str) -> float:
        hours, minutes, secs, millis = map(int, re.split(r"[:,]", value))
        if minutes >= 60 or secs >= 60:
            raise ValueError("Invalid subtitle time.")
        return (hours * 3_600_000 + minutes * 60_000 + secs * 1000 + millis) / 1000

    result = []
    stamp_pattern = r"(\d{2,}:\d{2}:\d{2},\d{3})"
    for block in re.split(r"\n[ \t]*\n", document.replace("\r\n", "\n").strip()):
        if not block:
            continue
        lines = block.split("\n")
        match = re.fullmatch(stamp_pattern + r" --> " + stamp_pattern, lines[1]) if len(lines) >= 3 else None
        if not lines[0].isdigit() or match is None:
            raise ValueError("Invalid subtitle file.")
        start, end = map(seconds, match.groups())
        text = "\n".join(lines[2:]).strip()
        if end < start or not text:
            raise ValueError("Invalid subtitle cue.")
        result.append((start, end, text))
    return result


def apply_transcript_edits(
    original: str, edited: str, entries: list[tuple[float, float, str]]
) -> list[tuple[float, float, str]]:
    """Apply one text edit per original cue without ever changing cue timing.

    Detect timestamp display from the actual saved transcript, not the current
    checkbox; existing history entries can therefore be corrected too.
    Reject structural changes rather than guessing how to retime captions.
    """
    import re

    originals, edits = original.splitlines(), edited.splitlines()
    if not entries:
        raise ValueError("No timed cues are available. Save a TXT-only copy instead.")
    if len(originals) != len(entries):
        raise ValueError("The saved transcript does not map to its captions. Save a TXT-only copy instead.")
    if len(edits) != len(entries) or any(not line.strip() for line in edits):
        raise ValueError(f"Keep all {len(entries)} cue lines, with no blank lines. To restructure text, save a TXT-only copy.")
    # Determine whether the source was displayed with timestamp prefixes.
    # Match exact original cue content first: '[1:02]' can be literal speech.
    plain = all(line.strip() == cue for line, (_, _, cue) in zip(originals, entries))
    result = []
    for index, ((start, end, cue), before, after) in enumerate(zip(entries, originals, edits), 1):
        if plain:
            corrected = after.strip()
        else:
            match = re.fullmatch(r"(\[(?:\d+:)?\d+:\d{2}\])\s+(.*)", before.strip())
            if not match or match.group(2) != cue:
                raise ValueError("The saved transcript and caption text do not match. Save a TXT-only copy instead.")
            prefix = match.group(1)
            corrected_match = re.fullmatch(re.escape(prefix) + r"\s+(\S.*)", after.strip())
            if not corrected_match:
                raise ValueError(f"Cue {index}: keep the original timestamp {prefix} and edit only its text.")
            corrected = corrected_match.group(1).strip()
        if not corrected:
            raise ValueError(f"Cue {index} cannot be empty.")
        result.append((start, end, corrected))
    return result
