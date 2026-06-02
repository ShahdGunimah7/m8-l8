# Setup Notes

This document records setup issues encountered during Module 8 lab and their resolutions.

## Issue 1 — UnicodeDecodeError when running tests on Windows

**Problem:**
Running `pytest tests -v` caused a `UnicodeDecodeError` while reading `data/corpus.jsonl`. The error happened due to Windows default encoding (cp1252) not supporting some characters in the dataset.

**Fix:**
The issue was resolved by forcing UTF-8 encoding in the terminal:

```bash
set PYTHONUTF8=1
pytest tests -v