# Instagram Reel Transcriber

A local web app that downloads Instagram Reels and transcribes them using OpenAI Whisper — no paid APIs, runs entirely on your machine.

## Prerequisites

1. **Python 3.8+**
2. **ffmpeg** — required by Whisper
   - Mac: `brew install ffmpeg`
   - Ubuntu/Debian: `sudo apt install ffmpeg`
   - Windows: Download from https://ffmpeg.org/download.html and add to PATH

## Installation

```bash
cd instagram-transcription-generator
pip install -r requirements.txt
```

> **Note:** `openai-whisper` will download the `base` model (~140 MB) on first use. This happens automatically.

## Running the app

```bash
python app.py
```

Then open your browser to: http://localhost:5001

> **Note:** Port 5000 is reserved by macOS AirPlay, so the app runs on port **5001** by default. Override with `PORT=8080 python app.py` if needed.

## Usage

1. Paste an Instagram Reel or post URL into the input box.
2. Click **Transcribe** (or press Enter).
3. Wait while the app downloads the audio and runs Whisper locally.
4. Copy the transcript with the **Copy** button, or click **Transcribe another** to start over.

## Handling login-protected videos (optional)

Most public Reels work without authentication. If you get a download error about private content or login:

1. Install the [Get cookies.txt LOCALLY](https://chrome.google.com/webstore/detail/get-cookiestxt-locally/cclelndahbckbenkjhflpdbgdldlbecc) Chrome extension.
2. Go to [instagram.com](https://instagram.com) and log in.
3. Click the extension icon and export cookies as **`instagram_cookies.txt`**.
4. Place `instagram_cookies.txt` in the project root (same folder as `app.py`).
5. Restart the app — it will automatically detect and use the cookies file.

## Folder structure

```
instagram-transcription-generator/
├── app.py                  # Flask backend
├── templates/
│   └── index.html          # Frontend UI
├── downloads/              # Temp folder for audio files (auto-created, auto-cleaned)
├── instagram_cookies.txt   # Optional: place your exported cookies here
├── requirements.txt
└── README.md
```

## Troubleshooting

| Problem | Solution |
|---|---|
| `yt-dlp not found` | Run `pip install yt-dlp` |
| `ffmpeg not found` | Install ffmpeg (see Prerequisites above) |
| Download fails (private/rate-limited) | Add `instagram_cookies.txt` (see above) |
| Transcription is slow | Normal for first run — Whisper is processing locally. `base` model is fastest. |
| `openai-whisper` install fails | Ensure you have Python 3.8+ and try `pip install --upgrade openai-whisper` |
