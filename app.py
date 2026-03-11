import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

from flask import Flask, jsonify, render_template, request
from flask_socketio import SocketIO, join_room

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# ── Security config ──────────────────────────────────────────────────────────
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024  # reject bodies larger than 16 KB


@app.after_request
def _security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.errorhandler(413)
def _too_large(_e):
    return jsonify({"error": "Request body too large."}), 413


# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DOWNLOADS_DIR = BASE_DIR / "downloads"
COOKIES_FILE = BASE_DIR / "instagram_cookies.txt"

DOWNLOADS_DIR.mkdir(exist_ok=True)

# ── In-memory stores ──────────────────────────────────────────────────────────
jobs: dict[str, dict] = {}
batches: dict[str, dict] = {}

# ── Whisper model cache ───────────────────────────────────────────────────────
_whisper_model = None
_whisper_lock = threading.Lock()

# ── Job TTL (finished jobs are evicted from memory after this many seconds) ───
_JOB_TTL = 1800  # 30 minutes


def _schedule_cleanup(job_id: str) -> None:
    """Remove a finished job from memory after _JOB_TTL seconds."""
    def _remove():
        jobs.pop(job_id, None)
        log.debug("Evicted expired job %s", job_id)
    t = threading.Timer(_JOB_TTL, _remove)
    t.daemon = True
    t.start()


def _schedule_batch_cleanup(batch_id: str) -> None:
    """Remove a finished batch entry from memory after _JOB_TTL seconds.
    Individual job entries are already handled by _schedule_cleanup."""
    def _remove():
        batches.pop(batch_id, None)
        log.debug("Evicted expired batch %s", batch_id)
    t = threading.Timer(_JOB_TTL, _remove)
    t.daemon = True
    t.start()


# ── URL validation ────────────────────────────────────────────────────────────
_ALLOWED_HOSTS = {"instagram.com", "www.instagram.com", "instagr.am", "www.instagr.am"}


def _is_instagram_url(url: str) -> bool:
    """Return True only when the URL's hostname is a known Instagram domain."""
    try:
        p = urlparse(url)
        return p.scheme in ("http", "https") and p.netloc.lower() in _ALLOWED_HOSTS
    except Exception:
        return False


# ── Error sanitisation ────────────────────────────────────────────────────────
def _sanitize_err(text: str, max_len: int = 300) -> str:
    """Replace the user's home directory in error strings before surfacing them."""
    return text.replace(str(Path.home()), "~")[:max_len]


# ── Whisper loader ────────────────────────────────────────────────────────────
def _get_model():
    """Load the Whisper base model once and reuse it for every job."""
    global _whisper_model
    with _whisper_lock:
        if _whisper_model is None:
            try:
                import whisper
            except ImportError:
                raise RuntimeError(
                    "openai-whisper is not installed. Run: pip install openai-whisper"
                )
            log.info("Loading Whisper 'base' model (first-time only)…")
            _whisper_model = whisper.load_model("base")
            log.info("Whisper model loaded and cached.")
    return _whisper_model


# ── Dependency helpers ────────────────────────────────────────────────────────
_EXTRA_PATHS = [
    "/opt/homebrew/bin",  # Apple Silicon Homebrew
    "/usr/local/bin",     # Intel Mac Homebrew / common installs
    "/usr/bin",
]


def _check_dependency(name: str) -> bool:
    if shutil.which(name):
        return True
    python_bin = Path(sys.executable).parent
    for directory in [str(python_bin)] + _EXTRA_PATHS:
        if (Path(directory) / name).exists():
            return True
    return False


def _find_executable(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    python_bin = Path(sys.executable).parent
    for directory in [str(python_bin)] + _EXTRA_PATHS:
        candidate = Path(directory) / name
        if candidate.exists():
            return str(candidate)
    return name


# ── Core transcription pipeline ───────────────────────────────────────────────
_AUDIO_EXTENSIONS = {".mp3", ".m4a", ".wav", ".ogg", ".opus", ".aac", ".flac", ".wma"}
_SKIP_EXTENSIONS  = {".json", ".part", ".ytdl", ".description", ".jpg", ".png", ".webp"}


def _emit_job(job_id: str, payload: dict) -> None:
    """Update the in-memory job state AND push the update over WebSocket."""
    jobs[job_id].update(payload)
    try:
        socketio.emit(
            "job_update",
            {"job_id": job_id, **payload},
            room=f"job:{job_id}",
            namespace="/",
        )
    except Exception as emit_err:
        log.warning("[%s] WebSocket emit failed (%s) — client will fall back to HTTP poll", job_id, emit_err)


def transcribe_job(job_id: str, url: str) -> None:
    job_dir = DOWNLOADS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    try:
        # --- Step 1: Download audio ---
        _emit_job(job_id, {"status": "downloading", "message": "Downloading video & fetching post insights..."})
        log.info("[%s] Downloading: %s", job_id, url)

        try:
            import yt_dlp  # noqa: F401
        except ImportError:
            raise RuntimeError("yt-dlp is not installed. Run: pip install yt-dlp")

        if not _check_dependency("ffmpeg"):
            raise RuntimeError(
                "ffmpeg is not installed. Install it with: brew install ffmpeg (Mac) "
                "or sudo apt install ffmpeg (Linux)"
            )

        ffmpeg_path = _find_executable("ffmpeg")
        cmd = [
            sys.executable, "-m", "yt_dlp",
            "-x",
            "--audio-format", "mp3",
            "--ffmpeg-location", ffmpeg_path,
            "--output", str(job_dir / "%(title)s.%(ext)s"),
            "--no-playlist",
            "--write-info-json",  # saves <title>.info.json with likes/comment count
            "--write-comments",   # embed comment text (requires cookies for most posts)
        ]
        if COOKIES_FILE.exists():
            cmd += ["--cookies", str(COOKIES_FILE)]
            log.info("[%s] Using cookies file", job_id)

        cmd.append(url)

        env = os.environ.copy()
        env["PATH"] = ":".join(_EXTRA_PATHS) + ":" + env.get("PATH", "")

        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, env=env, timeout=600
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                "Download timed out after 10 minutes. "
                "The post may be unavailable or Instagram is slow right now."
            )

        if result.returncode != 0:
            err = result.stderr.strip() or result.stdout.strip()
            log.error("[%s] yt-dlp failed:\n%s", job_id, err)
            if "Private" in err or "login" in err.lower() or "authentication" in err.lower():
                raise RuntimeError(
                    "This video is private or requires login. "
                    "Add an instagram_cookies.txt file — see README for instructions."
                )
            if "HTTP Error 429" in err or "rate" in err.lower():
                raise RuntimeError(
                    "Instagram rate-limited this request. Wait a few minutes and try again."
                )
            raise RuntimeError(f"Download failed: {_sanitize_err(err)}")

        # --- Step 2: Locate downloaded audio file ---
        audio_files = [
            p for p in job_dir.glob("*")
            if p.is_file() and p.suffix.lower() in _AUDIO_EXTENSIONS
        ]
        if not audio_files:
            # Fallback: any file that is not a known non-audio type
            audio_files = [
                p for p in job_dir.iterdir()
                if p.is_file() and p.suffix.lower() not in _SKIP_EXTENSIONS
            ]

        if not audio_files:
            raise RuntimeError("Download appeared to succeed but no audio file was found.")

        audio_path = audio_files[0]
        log.info("[%s] Audio file: %s", job_id, audio_path.name)

        audio_size = audio_path.stat().st_size
        if audio_size < 1024:
            raise RuntimeError(
                f"The downloaded audio file is empty ({audio_size} bytes). "
                "This usually means the post has no audio track, the reel is "
                "silent, or the audio extraction failed. Try a different post."
            )

        # --- Step 2.5: Extract post metadata from info JSON (best-effort) ---
        post_metadata: dict = {}
        info_json_files = list(job_dir.glob("*.info.json"))
        if info_json_files:
            try:
                with open(info_json_files[0], encoding="utf-8") as fh:
                    info = json.load(fh)
                like_count    = info.get("like_count")
                comment_count = info.get("comment_count")
                raw_comments  = info.get("comments") or []
                top_comments  = [
                    {
                        "author": (c.get("author") or c.get("author_id") or "unknown"),
                        "text":   (c.get("text") or "").strip(),
                    }
                    for c in raw_comments[:20]
                    if (c.get("text") or "").strip()
                ]
                post_metadata = {
                    "like_count":    like_count,
                    "comment_count": comment_count,
                    "comments":      top_comments,
                }
                log.info(
                    "[%s] Post insights — likes: %s, comments: %s (%d fetched)",
                    job_id, like_count, comment_count, len(top_comments),
                )
            except Exception as exc:
                log.warning("[%s] Could not parse info JSON: %s", job_id, exc)

        # --- Step 3: Silence pre-check (catches NaN-logits crash before it happens) ---
        _emit_job(job_id, {
            "status":  "transcribing",
            "message": "Transcribing audio (this may take a minute)...",
        })

        try:
            import whisper as _wmod
            import numpy as _np
            _audio_arr = _wmod.load_audio(str(audio_path))
            if len(_audio_arr) == 0:
                raise RuntimeError(
                    "The audio file contains no samples. "
                    "This post may have no audio track."
                )
            _rms = float(_np.sqrt(_np.mean(_audio_arr.astype(float) ** 2)))
            log.info("[%s] Audio RMS level: %.6f", job_id, _rms)
            if _rms < 1e-4:
                raise RuntimeError(
                    "No speech detected — the audio is silent or near-silent. "
                    "This post may contain only background music or no spoken words."
                )
        except RuntimeError:
            raise
        except Exception as pre_exc:
            log.warning("[%s] Audio pre-check skipped: %s", job_id, pre_exc)

        # --- Step 4: Transcribe ---
        model = _get_model()
        log.info("[%s] Transcribing %s …", job_id, audio_path.name)
        try:
            whisper_result = model.transcribe(str(audio_path))
        except (RuntimeError, ValueError) as whisper_err:
            err_str = str(whisper_err)
            if any(x in err_str for x in (
                "reshape tensor", "0 elements", "nan", "NaN",
                "invalid values", "constraint",
            )):
                raise RuntimeError(
                    "Whisper could not process this audio. The post is likely "
                    "silent, contains only music, or the audio is corrupted."
                ) from whisper_err
            raise

        transcript = whisper_result.get("text", "").strip()
        log.info("[%s] Transcription complete (%d chars)", job_id, len(transcript))

        # --- Step 5: Done ---
        _emit_job(job_id, {
            "status":        "done",
            "message":       "Transcription complete.",
            "transcript":    transcript,
            "like_count":    post_metadata.get("like_count"),
            "comment_count": post_metadata.get("comment_count"),
            "comments":      post_metadata.get("comments", []),
        })

    except Exception as exc:
        log.exception("[%s] Error during transcription", job_id)
        _emit_job(job_id, {"status": "error", "message": str(exc)})
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)
        log.info("[%s] Cleaned up %s", job_id, job_dir)
        _schedule_cleanup(job_id)


# ── Batch orchestrator ────────────────────────────────────────────────────────
_BATCH_WORKERS = 3  # max concurrent download+transcribe jobs


def _run_batch(batch_id: str, job_id_url_pairs: list[tuple[str, str]]) -> None:
    batches[batch_id]["status"] = "running"
    with ThreadPoolExecutor(max_workers=_BATCH_WORKERS) as pool:
        futures = {pool.submit(transcribe_job, jid, url): jid
                   for jid, url in job_id_url_pairs}
        for future in futures:
            try:
                future.result()
            except Exception as exc:
                jid = futures[future]
                log.error("[batch %s] job %s raised: %s", batch_id, jid, exc)

    done = sum(1 for jid, _ in job_id_url_pairs if jobs.get(jid, {}).get("status") == "done")
    batches[batch_id].update({"status": "done", "done_count": done})
    log.info("[batch %s] finished. %d/%d succeeded.", batch_id, done, len(job_id_url_pairs))
    _schedule_batch_cleanup(batch_id)


# ── Flask routes ──────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


# ── WebSocket events ───────────────────────────────────────────────────────────
@socketio.on("subscribe")
def on_subscribe(data):
    room = (data or {}).get("room", "")
    if room:
        join_room(room)
        log.debug("Client joined room %s", room)


@app.route("/fetch-info", methods=["POST"])
def fetch_info():
    """Return lightweight post metadata (no audio download) using yt-dlp --dump-json."""
    data = request.get_json(silent=True) or {}
    url  = (data.get("url") or "").strip()

    if not url:
        return jsonify({"error": "No URL provided."}), 400
    if not _is_instagram_url(url):
        return jsonify({"error": "Please provide a valid Instagram URL."}), 400

    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        return jsonify({"error": "yt-dlp is not installed. Run: pip install yt-dlp"}), 500

    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--dump-json",
        "--no-playlist",
        "--no-warnings",
        "--quiet",
    ]
    if COOKIES_FILE.exists():
        cmd += ["--cookies", str(COOKIES_FILE)]
    cmd.append(url)

    env = os.environ.copy()
    env["PATH"] = os.pathsep.join(_EXTRA_PATHS) + os.pathsep + env.get("PATH", "")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=30)
    except subprocess.TimeoutExpired:
        return jsonify({"error": "Request timed out fetching post info."}), 504

    if result.returncode != 0:
        err = result.stderr.strip() or result.stdout.strip()
        log.warning("fetch-info yt-dlp failed: %s", err[:200])
        if "private" in err.lower() or "login" in err.lower() or "authentication" in err.lower():
            return jsonify({"error": "This post is private or requires login."}), 403
        if "HTTP Error 404" in err:
            return jsonify({"error": "Post not found. Check the URL and try again."}), 404
        if "HTTP Error 429" in err or "rate" in err.lower():
            return jsonify({"error": "Instagram rate-limited the request. Try again in a moment."}), 429
        return jsonify({"error": "Could not fetch post info. The post may be unavailable."}), 400

    output = result.stdout.strip()
    if not output:
        return jsonify({"error": "No info returned from yt-dlp."}), 400

    try:
        info = json.loads(output.split("\n")[0])
    except (json.JSONDecodeError, IndexError):
        return jsonify({"error": "Could not parse post info."}), 500

    # Format duration as m:ss
    duration_str = None
    raw_duration = info.get("duration")
    if raw_duration:
        try:
            mins, secs = divmod(int(raw_duration), 60)
            duration_str = f"{mins}:{secs:02d}"
        except (ValueError, TypeError):
            pass

    # Format upload date
    upload_date_str = None
    raw_date = info.get("upload_date")
    if raw_date and len(raw_date) == 8:
        try:
            from datetime import datetime as _dt
            upload_date_str = _dt.strptime(raw_date, "%Y%m%d").strftime("%b %d, %Y")
        except ValueError:
            pass

    description = (info.get("description") or "").strip()
    title       = (info.get("title") or description or "").strip()

    return jsonify({
        "title":         title,
        "uploader":      (info.get("uploader") or info.get("uploader_id") or "").strip(),
        "description":   description,
        "like_count":    info.get("like_count"),
        "view_count":    info.get("view_count"),
        "comment_count": info.get("comment_count"),
        "thumbnail":     info.get("thumbnail") or "",
        "duration":      duration_str,
        "upload_date":   upload_date_str,
    })


@app.route("/transcribe", methods=["POST"])
def transcribe():
    data = request.get_json(silent=True) or {}
    url  = (data.get("url") or "").strip()

    if not url:
        return jsonify({"error": "No URL provided."}), 400
    if not _is_instagram_url(url):
        return jsonify({"error": "Please provide a valid Instagram URL."}), 400

    job_id = str(uuid.uuid4())
    jobs[job_id] = {"status": "queued", "message": "Job queued...", "transcript": ""}

    thread = threading.Thread(target=transcribe_job, args=(job_id, url), daemon=True)
    thread.start()
    log.info("Started single job %s", job_id)

    return jsonify({"job_id": job_id})


@app.route("/status/<job_id>")
def status(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        return jsonify({"status": "error", "message": "Job not found.", "transcript": ""}), 404
    return jsonify(job)


@app.route("/batch", methods=["POST"])
def batch():
    data     = request.get_json(silent=True) or {}
    raw_urls = data.get("urls") or []

    if not isinstance(raw_urls, list) or len(raw_urls) == 0:
        return jsonify({"error": "Provide a non-empty 'urls' list."}), 400

    validated = [u.strip() for u in raw_urls if isinstance(u, str) and _is_instagram_url(u.strip())]

    if not validated:
        return jsonify({"error": "No valid Instagram URLs found in the list."}), 400
    if len(validated) > 20:
        return jsonify({"error": "Maximum 20 URLs per batch."}), 400

    batch_id = str(uuid.uuid4())
    pairs: list[tuple[str, str]] = []
    for url in validated:
        job_id = str(uuid.uuid4())
        jobs[job_id] = {"status": "queued", "message": "Queued...", "transcript": "", "url": url}
        pairs.append((job_id, url))

    batches[batch_id] = {
        "status":    "queued",
        "total":     len(pairs),
        "done_count": 0,
        "job_ids":   [jid for jid, _ in pairs],
    }

    thread = threading.Thread(target=_run_batch, args=(batch_id, pairs), daemon=True)
    thread.start()
    log.info("Started batch %s with %d URLs", batch_id, len(pairs))

    return jsonify({"batch_id": batch_id, "job_ids": [jid for jid, _ in pairs]})


@app.route("/batch/<batch_id>")
def batch_status(batch_id: str):
    batch = batches.get(batch_id)
    if batch is None:
        return jsonify({"error": "Batch not found."}), 404

    terminal   = {"done", "error"}
    done_count = sum(
        1 for jid in batch["job_ids"]
        if jobs.get(jid, {}).get("status") in terminal
    )
    batch["done_count"] = done_count

    job_details = []
    for jid in batch["job_ids"]:
        j = jobs.get(jid, {})
        job_details.append({
            "job_id":        jid,
            "url":           j.get("url", ""),
            "status":        j.get("status", "queued"),
            "message":       j.get("message", ""),
            "transcript":    j.get("transcript", ""),
            "like_count":    j.get("like_count"),
            "comment_count": j.get("comment_count"),
            "comments":      j.get("comments", []),
        })

    return jsonify({
        "batch_id":   batch_id,
        "status":     batch["status"],
        "total":      batch["total"],
        "done_count": done_count,
        "jobs":       job_details,
    })


if __name__ == "__main__":
    # Port 5000 is reserved by macOS AirPlay; default to 5001.
    # Set FLASK_DEBUG=1 to enable the debugger (never use in production).
    # Set HOST=0.0.0.0 only if you need LAN access.
    port  = int(os.environ.get("PORT", 5001))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    host  = os.environ.get("HOST", "127.0.0.1")
    socketio.run(app, debug=debug, host=host, port=port)
