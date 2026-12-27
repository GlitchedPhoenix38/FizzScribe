# Contributing to FizzScribe

Thank you for considering a contribution. FizzScribe is a local-first transcription
application, and changes should preserve its privacy-focused behavior.

## Before opening a pull request

1. Check existing issues and pull requests to avoid duplicating ongoing work.
2. For a bug fix, describe the steps that reproduce the problem.
3. For a feature, explain the user problem it solves and keep the scope focused.
4. Avoid including recordings, transcripts, model weights, credentials, or other
   personal data in commits and issue reports.

## Run the test suite

The formatting utilities use only the Python standard library. From the repository
root, run:

```bash
python -m unittest discover -s tests -v
```

No Whisper model download, GPU, Gradio installation, or network access is needed
to run these unit tests.

With the application dependencies installed, run the optional loopback UI/API
smoke test:

```bash
python tests/smoke_app.py
```

It uses a synthetic silent WAV, a deterministic Whisper stand-in, temporary output
files, and the actual Gradio event bindings. No real recordings, model downloads,
GPU or remote transcription service are involved.

## Pull request checklist

- [ ] Explain the user problem and the behavior changed.
- [ ] Add or update tests for changed formatting behavior.
- [ ] Run the test suite locally.
- [ ] Keep generated files, model weights, recordings, and local output out of commits.
- [ ] Confirm that the change does not send user recordings or transcripts to a remote service.

## Privacy and security

Please do not publish private recordings, transcripts, access tokens, or personally
identifiable information in issues or pull requests. For a suspected security issue,
avoid posting exploit details or sensitive data in a public issue.
