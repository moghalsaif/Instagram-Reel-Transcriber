#!/bin/bash
# Double-click this file in Finder to launch the Instagram Transcriber.
# macOS will open it in Terminal, start Flask, and open your browser automatically.

set -e

# Always change into the project folder, regardless of where this script lives
cd "/Users/moghalsaif/instagram-transcription-generator"

# Add Homebrew bin dirs to PATH so ffmpeg and other tools are found
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

echo ""
echo "  Instagram Reel Transcriber"
echo "  ────────────────────────────"
echo "  Starting server at http://localhost:5001"
echo "  Press Ctrl+C to stop."
echo ""

# Open the browser after a 2-second delay to let Flask start up
sleep 2 && open "http://localhost:5001" &

# Start Flask
python3 app.py
