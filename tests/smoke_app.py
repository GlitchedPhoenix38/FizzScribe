"""Optional real Gradio API smoke (requires app's Python dependencies).

Uses a synthetic WAV and deterministic segment stand-in: exercises the actual
Gradio event bindings, local exports, state and history, not Whisper quality.
Run: python tests/smoke_app.py
"""
from pathlib import Path
import sys
import tempfile
import wave
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app
from gradio_client import Client, handle_file


def run():
    segment_data = [
        SimpleNamespace(start=0.125, end=1.275, text=" Helo "),
        SimpleNamespace(start=1.995, end=3.456, text=" world "),
    ]
    model = SimpleNamespace(transcribe=lambda *a, **k: (
        iter(segment_data), SimpleNamespace(language="en", language_probability=1.0)
    ))
    with tempfile.TemporaryDirectory(prefix="fizzscribe-smoke-") as folder:
        root = Path(folder)
        out = root / "output"
        out.mkdir()
        wav = root / "sample.wav"
        with wave.open(str(wav), "wb") as w:
            w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            w.writeframes(b"\x00\x00" * 64000)
        with patch.object(app, "OUT", out), patch.object(app, "HISTORY", out / "history.json"), \
             patch.object(app, "load_model", return_value=(model, "cpu", "int8")):
            try:
                app.demo.queue(default_concurrency_limit=1, max_size=10)
                _, url, _ = app.demo.launch(server_name="127.0.0.1", server_port=7879,
                                            prevent_thread_lock=True, quiet=True, show_error=True,
                                            **app.LAUNCH_STYLE)
                client = Client(url, verbose=False, download_files=root / "downloads", analytics_enabled=False)
                transcript, _, _, txt, srt, vtt, history, _ = client.predict(
                    handle_file(str(wav)), "Fast", "Follow preset", "English",
                    "Transcribe in original language", True, False, 5, False,
                    api_name="/transcribe"
                )
                assert transcript == "[0:00] Helo\n[0:01] world"
                first_label = history["value"]
                original_paths = [Path(app.get_history()[0][ext]) for ext in ("txt", "srt", "vtt")]
                original_files = [path.read_bytes() for path in original_paths]
                txt2,srt2,vtt2,history2,message = client.predict(
                    "[0:00] Hello\n[0:01] world!", api_name="/save_edited"
                )
                assert "2 cues" in message
                assert Path(txt2).read_text() == "[0:00] Hello\n[0:01] world!"
                assert Path(srt2).read_text().splitlines()[1] == "00:00:00,125 --> 00:00:01,275"
                assert "00:00:01.995 --> 00:00:03.456\nworld!" in Path(vtt2).read_text()
                assert "Hello" in Path(srt2).read_text()
                assert [path.read_bytes() for path in original_paths] == original_files
                corrected_label = history2["value"]
                assert corrected_label != first_label
                older = client.predict(first_label, api_name="/restore")
                assert older[0] == transcript
                latest = client.predict(corrected_label, api_name="/restore")
                assert latest[0] == "[0:00] Hello\n[0:01] world!"
                try:
                    client.predict("Removed a line", api_name="/save_edited")
                except Exception as exc:
                    assert "Keep all 2" in str(exc), str(exc)
                else:
                    raise AssertionError("Structural edit should not silently reassign timestamps")
                textfile, note = client.predict("A totally new paragraph.", api_name="/save_text_only")
                assert "unchanged" in note
                assert Path(textfile).read_text() == "A totally new paragraph."
                assert len(app.get_history()) == 2
                # A historical record may come from a run with hidden timestamps.
                old = dict(app.get_history()[0])
                old.update(created="2025-02-03T04:05:06", transcript="Helo\nworld")
                items = app.append_history(old)
                old_label = app.history_label(old)
                # Refresh choices using a fresh run, then open the untimed history entry.
                client.predict(handle_file(str(wav)), "Fast", "Follow preset", "English",
                               "Transcribe in original language", False, False, 5, False,
                               api_name="/transcribe")
                restored = client.predict(old_label, api_name="/restore")
                assert restored[0] == "Helo\nworld"
                _, corrected_srt, _, _, _ = client.predict("Hello\nworld!", api_name="/save_edited")
                assert "00:00:00,125 --> 00:00:01,275\nHello" in Path(corrected_srt).read_text()
                assert len(app.get_history()) == 5
                print("Gradio smoke PASS: upload, transcribe binding, corrected three exports, "
                      "exact cue times, immutable originals, history reopen, invalid edit rejection, TXT-only, legacy untimed history.")
            finally:
                app.demo.close()


if __name__ == "__main__":
    run()
