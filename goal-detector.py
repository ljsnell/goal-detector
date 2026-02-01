"""
Broomball Goal Detector — Audio-Based Pipeline
================================================
Finds the loudest audio spikes in a broomball video (crowd cheers, buzzers,
celebrations) and clips 30-second highlights (15s before + 15s after) around
the top N events, ranked by energy.

Dependencies (install via pip):
    pip install librosa soundfile numpy scipy matplotlib

Usage:
    # Extract the 5 loudest highlights (default)
    python goal_detector.py --input game.mp4 --output ./highlights

    # Extract the 10 loudest highlights
    python goal_detector.py --input game.mp4 --output ./highlights --top-n 10

    # Detection only (no clipping, just prints timestamps)
    python goal_detector.py --input game.mp4 --detect-only

    # Adjust the highlight window (default: 15s before, 15s after)
    python goal_detector.py --input game.mp4 --output ./highlights --pre 20 --post 10
"""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass, asdict
from typing import List

import numpy as np
import librosa
import soundfile as sf
from scipy.signal import find_peaks


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class DetectorConfig:
    """All tunable parameters in one place."""
    # Audio analysis
    sr: int = 22050                # Sample rate for librosa (lower = faster)
    frame_length: float = 0.5      # Seconds per energy frame
    hop_length_ratio: float = 0.5  # Hop = frame_length * this (overlap factor)

    # Peak detection
    min_peak_distance: float = 5.0      # Minimum seconds between two peaks
    top_n: int = 5                      # How many loudest peaks to clip

    # Highlight clipping
    pre_seconds: int = 15          # Seconds of footage before the spike
    post_seconds: int = 15         # Seconds of footage after the spike


# ---------------------------------------------------------------------------
# Step 1: Extract audio from video
# ---------------------------------------------------------------------------

def extract_audio(video_path: str, audio_path: str, ffmpeg_path: str = "ffmpeg") -> str:
    """
    Use FFmpeg to pull the audio track out of a video file.
    Tries a direct extraction first (fast); if that fails, falls back to
    re-encoding the audio (slower but handles more codecs/containers).
    Returns the path to the extracted WAV file.
    """
    print(f"[extract] Pulling audio track from {video_path} ...")

    # --- Attempt 1: use -f wav (format flag) instead of -acodec pcm_16le ---
    # Using the format flag lets FFmpeg pick the right PCM variant itself,
    # which works on stripped-down builds that don't expose pcm_16le by name.
    cmd = [
        ffmpeg_path, "-y", "-i", video_path,
        "-vn",                          # No video
        "-f", "wav",                    # Force WAV container (implies PCM)
        "-ar", "22050",                 # 22.05 kHz — sufficient for energy detection
        "-ac", "1",                     # Mono
        audio_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"[extract] Attempt 1 failed (exit code {result.returncode}).")
        print(f"[extract] FFmpeg stderr:\n{result.stderr}")
        print("[extract] Falling back to MP3 intermediate ...")

        # --- Attempt 2: extract to MP3 first, then convert to WAV ---
        # MP3 encoding (libmp3lame) is available on almost every FFmpeg build.
        # We extract to a temp MP3, then re-encode that to WAV.
        temp_mp3 = audio_path.replace(".wav", "_temp.mp3")

        cmd_mp3 = [
            ffmpeg_path, "-y",
            "-i", video_path,
            "-vn",
            "-ar", "22050",
            "-ac", "1",
            "-b:a", "128k",             # Low bitrate is fine — we only need energy
            temp_mp3
        ]
        result_mp3 = subprocess.run(cmd_mp3, capture_output=True, text=True)

        if result_mp3.returncode != 0:
            print(f"[extract] MP3 extraction failed (exit code {result_mp3.returncode}).")
            print(f"[extract] FFmpeg stderr:\n{result_mp3.stderr}")
            sys.exit(
                "[extract] ERROR: Could not extract audio. Please check that:\n"
                "  1. The video file is not corrupted.\n"
                "  2. The video actually contains an audio track.\n"
                "  3. Your FFmpeg build supports the video's audio codec.\n"
                "     (Try installing the 'full' build from https://ffmpeg.org/download.html)"
            )

        # Convert the MP3 to WAV
        cmd_wav = [
            ffmpeg_path, "-y",
            "-i", temp_mp3,
            "-f", "wav",
            "-ar", "22050",
            "-ac", "1",
            audio_path
        ]
        result_wav = subprocess.run(cmd_wav, capture_output=True, text=True)
        os.remove(temp_mp3)     # Clean up the intermediate MP3

        if result_wav.returncode != 0:
            print(f"[extract] MP3→WAV conversion failed (exit code {result_wav.returncode}).")
            print(f"[extract] FFmpeg stderr:\n{result_wav.stderr}")
            sys.exit(
                "[extract] ERROR: MP3 extraction worked but WAV conversion failed.\n"
                "  Try installing the 'full' FFmpeg build from https://ffmpeg.org/download.html"
            )

    print(f"[extract] Saved to {audio_path}")
    return audio_path


# ---------------------------------------------------------------------------
# Step 2: Compute per-frame energy curve
# ---------------------------------------------------------------------------

def compute_energy_curve(audio_path: str, config: DetectorConfig) -> tuple:
    """
    Load audio, split into short frames, and compute the RMS energy of each frame.
    Returns:
        timestamps  – 1-D array, center time (seconds) of each frame
        energy_db   – 1-D array, RMS energy in dB for each frame
    """
    print("[energy] Loading audio ...")
    y, sr = librosa.load(audio_path, sr=config.sr, mono=True)

    frame_samples = int(config.frame_length * sr)
    hop_samples   = int(config.frame_length * config.hop_length_ratio * sr)

    # librosa's RMS gives per-frame root-mean-square energy
    rms = librosa.feature.rms(y=y, frame_length=frame_samples, hop_length=hop_samples)[0]

    # Convert to dB for more intuitive thresholding
    energy_db = librosa.power_to_db(rms ** 2, ref=np.max)

    # Build a matching timestamp array (center of each frame)
    n_frames = len(energy_db)
    timestamps = np.array([
        (i * hop_samples + frame_samples // 2) / sr
        for i in range(n_frames)
    ])

    print(f"[energy] Computed {n_frames} frames over {timestamps[-1]:.1f}s of audio")
    return timestamps, energy_db


# ---------------------------------------------------------------------------
# Step 3: Detect energy spikes (candidate goal events)
# ---------------------------------------------------------------------------

@dataclass
class GoalEvent:
    """A single detected goal-event candidate."""
    timestamp: float        # Seconds into the video
    energy_db: float        # Peak energy at that moment (dB)
    confidence: float       # Normalized score 0–1 (higher = more confident)


def detect_goals(timestamps: np.ndarray, energy_db: np.ndarray,
                 config: DetectorConfig) -> List[GoalEvent]:
    """
    1. Use scipy.signal.find_peaks with only a minimum-distance constraint
       to find all local maxima (no threshold — we want every candidate).
    2. Sort all peaks by energy, descending.
    3. Return the top N as GoalEvent objects, re-sorted by timestamp for
       chronological clipping.
    """
    # Minimum distance in *frames* (not seconds)
    sr_frames = 1.0 / (config.frame_length * config.hop_length_ratio)
    min_dist_frames = max(1, int(config.min_peak_distance * sr_frames))

    peak_indices, properties = find_peaks(
        energy_db,
        distance=min_dist_frames
    )

    if len(peak_indices) == 0:
        print("[detect] No peaks found in the audio.")
        return []

    # Sort peaks by energy (descending) and keep top N
    heights = energy_db[peak_indices]
    sorted_order = np.argsort(-heights)                      # descending
    top_indices  = peak_indices[sorted_order[:config.top_n]] # indices of top N peaks

    # Re-sort the top N by timestamp (chronological) for clipping
    top_indices = top_indices[np.argsort(timestamps[top_indices])]

    goals = [
        GoalEvent(
            timestamp=float(timestamps[i]),
            energy_db=float(energy_db[i]),
            confidence=float(energy_db[i] / energy_db[top_indices[0]])  # relative to loudest
        )
        for i in top_indices
    ]

    print(f"[detect] Top {len(goals)} loudest spike(s):")
    for rank, g in enumerate(sorted(goals, key=lambda g: -g.energy_db), 1):
        print(f"         #{rank}  t={g.timestamp:>7.2f}s  energy={g.energy_db:>6.1f} dB")

    return goals


# ---------------------------------------------------------------------------
# Step 4: Clip highlights around each detected event
# ---------------------------------------------------------------------------

def clip_highlight(video_path: str, goal: GoalEvent, index: int,
                   output_dir: str, config: DetectorConfig, ffmpeg_path: str = "ffmpeg") -> str:
    """
    Use FFmpeg stream-copy to cut a highlight clip without re-encoding.
    Clip window: [timestamp - pre_seconds, timestamp + post_seconds]
    """
    duration_secs = _get_video_duration(video_path, ffmpeg_path)

    start = max(0.0, goal.timestamp - config.pre_seconds)
    end   = min(duration_secs, goal.timestamp + config.post_seconds)

    out_path = os.path.join(output_dir, f"highlight_{index:03d}_t{goal.timestamp:.1f}s.mp4")

    cmd = [
        ffmpeg_path, "-y",
        "-i", video_path,
        "-ss", str(start),
        "-to", str(end),
        "-c", "copy",           # Stream copy — fast, no re-encode
        out_path
    ]

    print(f"[clip] Highlight #{index}: cutting {start:.1f}s → {end:.1f}s ...")
    subprocess.run(cmd, check=True, capture_output=True)
    print(f"[clip] Saved {out_path}")
    return out_path


def _get_video_duration(video_path: str, ffmpeg_path: str = "ffmpeg") -> float:
    """Quick FFprobe call to get total video duration in seconds."""
    # ffprobe sits alongside ffmpeg in the same bin/ directory
    ffprobe_path = ffmpeg_path.replace("ffmpeg", "ffprobe")
    cmd = [
        ffprobe_path, "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(result.stdout.strip())


# ---------------------------------------------------------------------------
# Step 5: Optionally save a visual report of the energy curve + detections
# ---------------------------------------------------------------------------

def save_energy_plot(timestamps: np.ndarray, energy_db: np.ndarray,
                     goals: List[GoalEvent], config: DetectorConfig,
                     output_path: str) -> None:
    """
    Generates a PNG showing the energy curve with goal detections marked.
    Requires: pip install matplotlib
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[plot] matplotlib not installed — skipping energy plot.")
        return

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(timestamps, energy_db, color="#4a90d9", linewidth=0.8, label="Energy (dB)")

    # Mark detected spikes and shade their clipping windows
    for i, g in enumerate(goals, 1):
        clip_start = max(0, g.timestamp - config.pre_seconds)
        clip_end   = g.timestamp + config.post_seconds
        ax.axvspan(clip_start, clip_end, color="#e74c3c", alpha=0.12)
        ax.axvline(g.timestamp, color="#e74c3c", linestyle=":", linewidth=1.2, alpha=0.7)
        ax.annotate(
            f"#{i}\n{g.timestamp:.1f}s",
            xy=(g.timestamp, g.energy_db),
            xytext=(0, 18), textcoords="offset points",
            fontsize=8, color="#e74c3c", ha="center",
            arrowprops=dict(arrowstyle="->", color="#e74c3c", lw=1.2)
        )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("RMS Energy (dB)")
    ax.set_title(f"Broomball Audio Energy — Top {len(goals)} Loudest Spikes")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    print(f"[plot] Energy plot saved to {output_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(args):
    config = DetectorConfig(
        top_n=args.top_n,
        pre_seconds=args.pre,
        post_seconds=args.post,
    )

    video_path = args.input
    if not os.path.isfile(video_path):
        sys.exit(f"[error] Input file not found: {video_path}")

    # --- Temporary audio file next to the input video ---
    base, _ = os.path.splitext(video_path)
    audio_path = base + "_extracted.wav"

    # Step 1 — Extract audio
    extract_audio(video_path, audio_path, args.ffmpeg_path)

    # Step 2 — Compute energy curve
    timestamps, energy_db = compute_energy_curve(audio_path, config)

    # Step 3 — Detect goal events
    goals = detect_goals(timestamps, energy_db, config)

    # --- Save detection results as JSON ---
    results = {
        "input_video": video_path,
        "config": asdict(config),
        "highlights_detected": len(goals),
        "highlights": [asdict(g) for g in goals]
    }

    if args.detect_only:
        print("\n" + json.dumps(results, indent=2))
        # Cleanup temp audio
        os.remove(audio_path)
        return

    # Step 4 — Clip highlights
    output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)

    clips = []
    for i, goal in enumerate(goals, 1):
        clip_path = clip_highlight(video_path, goal, i, output_dir, config, args.ffmpeg_path)
        clips.append(clip_path)

    # Step 5 — Save energy plot
    plot_path = os.path.join(output_dir, "energy_plot.png")
    save_energy_plot(timestamps, energy_db, goals, config, plot_path)

    # Save JSON manifest
    results["highlight_clips"] = clips
    manifest_path = os.path.join(output_dir, "detection_results.json")
    with open(manifest_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[done] Manifest saved to {manifest_path}")

    # Cleanup temp audio
    os.remove(audio_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Detect broomball goals via audio energy spikes and clip highlights."
    )
    parser.add_argument("--input", "-i", required=True,
                        help="Path to the input broomball video file.")
    parser.add_argument("--output", "-o", default="./highlights",
                        help="Directory to save highlight clips (default: ./highlights).")
    parser.add_argument("--top-n", "-n", type=int, default=5,
                        help="Number of loudest spikes to clip (default: 5).")
    parser.add_argument("--pre", type=int, default=15,
                        help="Seconds of footage to include BEFORE the spike (default: 15).")
    parser.add_argument("--post", type=int, default=15,
                        help="Seconds of footage to include AFTER the spike (default: 15).")
    parser.add_argument("--ffmpeg-path", default="ffmpeg",
                        help="Full path to the ffmpeg executable "
                             "(default: 'ffmpeg', assumes it's on PATH). "
                             "Example: --ffmpeg-path \"C:\\Program Files\\ffmpeg\\bin\\ffmpeg.exe\"")
    parser.add_argument("--detect-only", action="store_true",
                        help="Only detect and print goal timestamps — skip clipping.")

    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()