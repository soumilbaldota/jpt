#!/usr/bin/env bash
# Back up to Google Drive what git does not hold and cannot be regenerated.
#
#   bash scripts/backup_drive.sh           # measured data, logs, git bundle, manifest
#   bash scripts/backup_drive.sh --gptq    # also the INT4 GPTQ checkpoints (~10 GB)
#   bash scripts/backup_drive.sh --stage-only   # only build the files (path printed), e.g. to upload by hand
#
# Uploaded to <folder>/jpt-backup/<timestamp>/ (one snapshot per call; earlier snapshots stay):
#   results_raw.tar.gz, results_traces.tar, results_accuracy_lm_eval_raw.tar.gz   measured data (rule 2)
#   results_logs.tar.gz      Slurm + vLLM logs (provenance evidence)
#   jpt.bundle               every git commit, including ones not pushed to GitHub (`git clone jpt.bundle`)
#   MANIFEST.txt             git HEAD, file counts, SHA-256 of each archive
# Not uploaded, because it can be rebuilt: models/ (pinned revisions + SHA-256 in models/MANIFEST*.json),
# FP8 checkpoints (deterministic from the base model), cache/ (seeded prompts), .venv*, .tools,
# harness/target, literature/papers (public PDFs). The GPTQ checkpoints depend on calibration, so a
# re-quantization may differ bit for bit: their SHA-256 are in models/MANIFEST_checkpoints.json, and
# --gptq uploads them.
#
# One-time setup: an rclone remote named jpt-gdrive (README "Backup to Google Drive").
set -euo pipefail
cd "$(dirname "$0")/.."
RCLONE=.tools/rclone/rclone
REMOTE=${JPT_RCLONE_REMOTE:-jpt-gdrive}
FOLDER_ID=${JPT_DRIVE_FOLDER_ID:-1XEN12sn5kQjCslV32Tyb1B2NT87z-Erb}
STAMP=$(date +%Y-%m-%d_%H%M)
STAGE=${TMPDIR:-/tmp}/jpt-backup-$STAMP
DEST="$REMOTE:jpt-backup/$STAMP"
GPTQ=0 UPLOAD=1
for a in "$@"; do
  case $a in
    --gptq) GPTQ=1 ;;
    --stage-only) UPLOAD=0 ;;
    *) echo "unknown option $a" >&2; exit 2 ;;
  esac
done

# fail early if the remote is not set up
[[ $UPLOAD == 1 ]] && "$RCLONE" lsd "$REMOTE:" --drive-root-folder-id "$FOLDER_ID" >/dev/null
mkdir -p "$STAGE"
# GNU tar exits 1 when a file changes while it is read (workers may still be writing); that is fine for
# a snapshot, any other status is an error.
pack() { tar "$2" --warning=no-file-changed -f "$STAGE/$1" "$3" || [[ $? -eq 1 ]]; }
pack results_raw.tar.gz -cz results/raw
pack results_traces.tar -c results/traces          # already gzip-compressed per file
pack results_accuracy_lm_eval_raw.tar.gz -cz results/accuracy/lm_eval_raw
pack results_logs.tar.gz -cz results/logs
git bundle create "$STAGE/jpt.bundle" --all 2>/dev/null

{
  echo "jpt backup $STAMP from $(hostname)"
  echo "git HEAD $(git rev-parse HEAD) ($(git log -1 --format=%cd --date=iso)); unpushed commits: $(git rev-list --count @{u}..HEAD 2>/dev/null || echo '?')"
  echo "git status --porcelain:"; git status --porcelain | sed 's/^/  /'
  for d in results/raw results/traces results/accuracy/lm_eval_raw results/logs; do
    echo "$d: $(find "$d" -type f | wc -l) files, $(du -sb "$d" | cut -f1) bytes"
  done
  echo "sha256 of the uploaded files:"
  (cd "$STAGE" && sha256sum -- *.tar* jpt.bundle | sed 's/^/  /')
  echo "GPTQ checkpoints uploaded: $([[ $GPTQ == 1 ]] && echo yes || echo no) (SHA-256 in models/MANIFEST_checkpoints.json)"
} > "$STAGE/MANIFEST.txt"
if [[ $UPLOAD == 0 ]]; then
  echo "staged in $STAGE (not uploaded)"; ls -la "$STAGE"; exit 0
fi

"$RCLONE" copy "$STAGE" "$DEST" --drive-root-folder-id "$FOLDER_ID" --progress --stats-one-line
if [[ $GPTQ == 1 ]]; then
  for c in checkpoints/*-w4a16-gptq; do
    "$RCLONE" copy "$c" "$DEST/checkpoints/$(basename "$c")" --drive-root-folder-id "$FOLDER_ID" --progress --stats-one-line
  done
fi
# compare what landed on Drive with the local files (Drive stores an MD5 per file)
"$RCLONE" check "$STAGE" "$DEST" --drive-root-folder-id "$FOLDER_ID" --one-way
echo "backed up to Drive folder $FOLDER_ID: jpt-backup/$STAMP"
rm -rf "$STAGE"
