#!/usr/bin/env bash
# Runs ON THE BOARD and prints a self-contained install script for another computer (Mac or Linux).
# You never run this by hand: from the other computer, one line does everything:
#
#   ssh <user>@<board-address> CV-Project/ventuno-q-lab/projects/coding-agent/scripts/installer.sh | bash
#
# The printed script contains the agent source (src/agent, standard library only) and the `agent-here` launcher,
# plus the address you just used to reach the board. It installs into:
#   ~/.local/share/board-agent/   agent source, config, transcripts (logs/)
#   ~/.local/bin/agent-here       the launcher: run it in any folder
# Re-running the same line updates an existing install (same as `agent-here --update`). Nothing is installed on the board.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# The address the other computer used to reach us is field 3 of SSH_CONNECTION ("client port server port").
ADDR=""
[[ -n "${SSH_CONNECTION:-}" ]] && ADDR="$(echo "$SSH_CONNECTION" | awk '{print $3}')"
HOSTS="$ADDR $(hostname).local"
VERSION="$(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || echo unknown)"
git -C "$HERE" diff --quiet -- src scripts 2>/dev/null || VERSION="$VERSION+local-changes"

cat <<EOF
#!/usr/bin/env bash
# board-agent installer (generated on the board; version $VERSION)
set -euo pipefail
command -v python3 >/dev/null || { echo "python3 is needed (macOS: run 'xcode-select --install')"; exit 1; }
DEST="\$HOME/.local/share/board-agent"; BIN="\$HOME/.local/bin"
mkdir -p "\$DEST/logs" "\$BIN"
rm -rf "\$DEST/src.new" && mkdir -p "\$DEST/src.new"
python3 -c 'import base64,sys; sys.stdout.buffer.write(base64.b64decode(sys.stdin.read()))' <<'B64' | tar -xzf - -C "\$DEST/src.new"
$(tar -C "$HERE/src" --exclude=__pycache__ -czf - agent | base64)
B64
rm -rf "\$DEST/src" && mv "\$DEST/src.new" "\$DEST/src"
cat > "\$BIN/agent-here" <<'LAUNCHER'
$(cat "$HERE/scripts/agent-here")
LAUNCHER
chmod +x "\$BIN/agent-here"
cat > "\$DEST/config" <<'CONFIG'
# Written by the installer; edit freely. Hosts are tried in order.
BOARD_USER="$USER"
BOARD_HOSTS="$HOSTS"
BOARD_PROJECT="$HERE"
BOARD_PORT="${LLAMA_PORT:-8080}"
CONFIG
echo "$VERSION" > "\$DEST/version"
echo "installed agent-here (version $VERSION) -> \$BIN/agent-here"
case ":\$PATH:" in
  *":\$BIN:"*) ;;
  *) RC="\$HOME/.zshrc"; [ "\$(basename "\${SHELL:-}")" = bash ] && RC="\$HOME/.bashrc"
     if ! grep -q 'board-agent: PATH' "\$RC" 2>/dev/null; then
       printf '\n# board-agent: PATH\nexport PATH="\$HOME/.local/bin:\$PATH"\n' >> "\$RC"
       echo "added ~/.local/bin to PATH in \$RC: open a new terminal (or run: source \$RC)"
     fi ;;
esac
echo "use it:  cd <your project folder> && agent-here"
EOF
