# recordings/ — saved translator sessions

## Purpose
The SignBridge website saves a session here for each named translation: **Start Camera** / **Start Translation** asks for a name, and **Stop Translation** / **Stop Camera** saves it. A session is the video plus every translation made during it, each with the second it happened. The History list on the website shows the sessions, and clicking one opens a player with the video, synced subtitles, and the English and Malayalam text.

**The recordings are not stored in git** (see `.gitignore`), because they are personal videos. Only this README is.

## Contents (written by `src/recordings.py`, called from `src/web_server.py`)
| File | One-line description |
|---|---|
| `<id>.webm` (or `.mp4`) | The video, recorded in the browser (MediaRecorder) from the live view with the hand skeletons. |
| `<id>.jpg` | A small picture for the History list: the frame about 1 second after the start. |
| `<id>.json` | Name, start time, length, mode (`spell` or `words`), the translations with their times (`t` in seconds), and the full English and Malayalam text. |
| `<id>.part` | Only exists for a moment while a video is being uploaded. |

`<id>` is the start time, e.g. `20261215-163012` (a `-2` is added if two sessions start in the same second). Deleting a session on the website deletes all its files. You can also delete them here by hand, while the server is stopped.
