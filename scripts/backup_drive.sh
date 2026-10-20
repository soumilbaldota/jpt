#!/usr/bin/env bash
# Back up to Google Drive what git does not hold and cannot be regenerated.
#
#   bash scripts/backup_drive.sh           # measured data, logs, git bundle, manifest
#   bash scripts/backup_drive.sh --checkpoints   # also the four quantized checkpoints (27.5 GB, once)
#   bash scripts/backup_drive.sh --stage-only   # only build the files (path printed), e.g. to upload by hand
#
# Uploaded to <folder>/<timestamp>/ (one snapshot per call; earlier snapshots stay):
#   results_raw.tar.gz, results_traces.tar, results_accuracy_lm_eval_raw.tar.gz   measured data (rule 2)
#   results_logs.tar.gz      Slurm + vLLM logs (provenance evidence)
#   jpt.bundle               every git commit, including ones not pushed to GitHub (`git clone jpt.bundle`)
#   MANIFEST.txt             git HEAD, file counts, SHA-256 of each archive
# --checkpoints also copies checkpoints/*/ (FP8-dynamic and W4A16-GPTQ; SHA-256 in
# models/MANIFEST_checkpoints.json) to <folder>/checkpoints/. They do not change, so that copy is
# incremental: files already on Drive with the same size and MD5 are skipped.
# Not uploaded, because it can be rebuilt: models/ (pinned revisions + SHA-256 in models/MANIFEST*.json),
# cache/ (seeded prompts), .venv*, .tools, harness/target, literature/papers (public PDFs).
#
# One-time setup: an rclone remote named jpt-gdrive (README "Backup to Google Drive").
set -euo pipefail
cd "$(dirname "$0")/.."
RCLONE=.tools/rclone/rclone
REMOTE=${JPT_RCLONE_REMOTE:-jpt-gdrive}
FOLDER_ID=${JPT_DRIVE_FOLDER_ID:-1yktujQPDTev85vbmBjwzwNt8A8_bVmju}  # My Drive/jpt-backup
STAMP=$(date +%Y-%m-%d_%H%M)
STAGE=${TMPDIR:-/tmp}/jpt-backup-$STAMP
DEST="$REMOTE:$STAMP"
CKPT=0 UPLOAD=1
for a in "$@"; do
  case $a in
    --checkpoints) CKPT=1 ;;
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
  echo "checkpoints copied to <folder>/checkpoints/: $([[ $CKPT == 1 ]] && echo yes || echo no) (SHA-256 in models/MANIFEST_checkpoints.json)"
} > "$STAGE/MANIFEST.txt"
if [[ $UPLOAD == 0 ]]; then
  echo "staged in $STAGE (not uploaded)"; ls -la "$STAGE"; exit 0
fi

"$RCLONE" copy "$STAGE" "$DEST" --drive-root-folder-id "$FOLDER_ID" --progress --stats-one-line
# compare what landed on Drive with the local files (Drive stores an MD5 per file)
"$RCLONE" check "$STAGE" "$DEST" --drive-root-folder-id "$FOLDER_ID" --one-way
if [[ $CKPT == 1 ]]; then
  "$RCLONE" copy checkpoints "$REMOTE:checkpoints" --exclude '*.tmp' --exclude '.gitkeep' \
    --drive-root-folder-id "$FOLDER_ID" --drive-chunk-size 64M --transfers 4 --progress --stats-one-line
  "$RCLONE" check checkpoints "$REMOTE:checkpoints" --exclude '*.tmp' --exclude '.gitkeep' \
    --drive-root-folder-id "$FOLDER_ID" --one-way
fi
echo "backed up to Drive folder $FOLDER_ID: $STAMP"
rm -rf "$STAGE"
