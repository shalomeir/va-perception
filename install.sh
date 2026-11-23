#!/usr/bin/env bash
# Link the va-perception skill into Claude Code and Codex, and create the key file.
#
#   ./install.sh            # link into ~/.claude/skills and ~/.codex/skills
#   ./install.sh --copy     # copy instead of symlink (e.g. for a synced dotfiles dir)
#
# Keys live outside the skill so a `git pull` or reinstall never touches them:
#   ~/.config/va-perception/.env   (chmod 600)

set -euo pipefail

NAME="va-perception"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/skills/$NAME"
MODE="link"
[ "${1:-}" = "--copy" ] && MODE="copy"

install_to() {
  local dir="$1"
  mkdir -p "$dir"
  local dest="$dir/$NAME"
  if [ -e "$dest" ] && [ ! -L "$dest" ]; then
    echo "skip: $dest exists and is not a symlink (remove it first)"
    return
  fi
  rm -f "$dest"
  if [ "$MODE" = "copy" ]; then
    cp -R "$SRC" "$dest"
  else
    ln -s "$SRC" "$dest"
  fi
  echo "installed: $dest"
}

install_to "$HOME/.claude/skills"
install_to "${CODEX_HOME:-$HOME/.codex}/skills"

command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/"; exit 1; }
uv run --script "$SRC/scripts/vap.py" setup
