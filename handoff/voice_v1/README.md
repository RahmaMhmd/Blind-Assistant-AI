# Voice Handoff Bundle (`voice_v1`)

Date: 2026-12-05
Scope: Phase 2 and Phase 3 voice pipeline handoff for Mobile and Backend teams.

## What Is Inside

| Path | Audience | Purpose |
|---|---|---|
| `mobile/MOBILE_VOICE_INTEGRATION.md` | Mobile team | End-to-end on-device voice flow, status handlers, barge-in, asset loading, Dart package integration, measured phone numbers, limits |
| `mobile/files.json` | Mobile team | Exact list of files to ship (paths, byte sizes, SHA-256 hashes); large model weights are not committed to git |
| `backend/BACKEND_VOICE.md` | Backend team | Registry seed rows, contract v1.1.0 additions, optional cloud `/api/v1/audio/transcribe` endpoint, GPU requirement, repetition guard, error codes |
| `reports/INDEX.md` | All teams | One-line index of every voice validation, phone, thermal, server MGB-3, and Dart parity report |
| `docs/DEC-voice-01.md` | All teams | Voice architecture decision and full chronological validation record |
| `docs/review_v9_changes.md` | All teams | Updated models review notes |
| `docs/blind_assistant_backlog.md` | All teams | Updated project backlog |
| `docs/Blind_Assistant_System_Design_Document.md` | All teams | Updated System Design Document (Section 19) |

Note: `docs/DEC-model-delivery.md` was not present on disk when this bundle was assembled; add it to `handoff/voice_v1/docs/` when copying the final doc set (its delivery rules are summarized in `mobile/MOBILE_VOICE_INTEGRATION.md`).

## Recommended Reading Order

1. `docs/DEC-voice-01.md` — why we chose push-to-talk + Silero VAD + Omnilingual v1 + Dart classifier.
2. **Mobile team:** `mobile/MOBILE_VOICE_INTEGRATION.md` -> `mobile/files.json` -> `voice-intents/dart/voice_intents/README.md`.
3. **Backend team:** `backend/BACKEND_VOICE.md` -> `../../placement/registry_rows_voice.md` -> `../../contracts/VOICE_V1_1.md`.
4. `reports/INDEX.md` — verify every measured metric and what remains `not verified`.
