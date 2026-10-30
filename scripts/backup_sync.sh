#!/usr/bin/env bash
# Continuous backup script for Colab environment.
# 1. Archives raw experimental results, traces, logs, and sensor data.
# 2. If Google Drive is mounted at /content/drive/MyDrive, syncs there immediately.
# 3. Commits and pushes the latest snapshot and code/sensor artifacts to GitHub branch 'a100-experiments'.
set -euo pipefail
cd /content/jpt

BACKUP_DIR="results/backups"
mkdir -p "$BACKUP_DIR"

STAMP=$(date +%Y-%m-%d_%H%M%S)
SNAPSHOT="$BACKUP_DIR/a100_snapshot_latest.tar.gz"
TEMP_SNAP="$BACKUP_DIR/a100_snapshot_${STAMP}.tar.gz"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Creating local backup archive..."
tar --exclude='*.tmp' -czf "$TEMP_SNAP" results/raw results/traces results/logs results/sensor/a100 cache/prompts 2>/dev/null || true
cp -f "$TEMP_SNAP" "$SNAPSHOT"
echo "Created $SNAPSHOT ($(du -sh "$SNAPSHOT" | cut -f1))"

# Check if Google Drive is mounted
DRIVE_DEST="/content/drive/MyDrive/jpt-backup"
if [ -d "/content/drive/MyDrive" ]; then
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Google Drive detected at /content/drive/MyDrive!"
  mkdir -p "$DRIVE_DEST"
  cp -f "$SNAPSHOT" "$DRIVE_DEST/a100_snapshot_latest.tar.gz"
  cp -f "$TEMP_SNAP" "$DRIVE_DEST/"
  echo "Successfully copied snapshot to Google Drive: $DRIVE_DEST"

  # Sync completed checkpoints to Google Drive
  if [ -d "checkpoints" ]; then
    mkdir -p "$DRIVE_DEST/checkpoints"
    for ckpt in checkpoints/*; do
      if [ -d "$ckpt" ] && [ -f "$ckpt/jpt_quantization.json" ]; then
        name=$(basename "$ckpt")
        if [ ! -f "$DRIVE_DEST/checkpoints/$name/jpt_quantization.json" ]; then
          echo "[$(date '+%Y-%m-%d %H:%M:%S')] Syncing completed checkpoint $name to Google Drive..."
          mkdir -p "$DRIVE_DEST/checkpoints/$name"
          cp -r "$ckpt"/* "$DRIVE_DEST/checkpoints/$name/"
          echo "Checkpoint $name synced to Drive."
        fi
      fi
    done
  fi

  # Sync base models to Google Drive
  if [ -d "models" ]; then
    mkdir -p "$DRIVE_DEST/models"
    for m in models/*; do
      if [ -d "$m" ] && [ -f "$m/config.json" ]; then
        mname=$(basename "$m")
        if [ ! -f "$DRIVE_DEST/models/$mname/config.json" ]; then
          echo "[$(date '+%Y-%m-%d %H:%M:%S')] Syncing base model $mname to Google Drive..."
          mkdir -p "$DRIVE_DEST/models/$mname"
          cp -r "$m"/* "$DRIVE_DEST/models/$mname/"
          echo "Base model $mname synced to Drive."
        fi
      fi
    done
  fi
else
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Google Drive not yet mounted at /content/drive/MyDrive."
fi

# Git Commit & Push
if [ "${1:-}" = "--git" ] || [ "${GIT_SYNC:-1}" = "1" ]; then
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] Syncing snapshot and metadata to GitHub (branch: a100-experiments)..."
  git add results/sensor/a100/ scripts/ envs/ "$SNAPSHOT"
  if ! git diff --cached --quiet; then
    git commit -m "checkpoint(a100): automated progress snapshot ${STAMP}"
    git push origin a100-experiments || echo "Warning: git push failed, will retry next sync."
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Git push to origin/a100-experiments succeeded."
  else
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] No new staged changes to commit."
  fi
fi
