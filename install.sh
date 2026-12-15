#!/usr/bin/env sh
# Vtrino-Engine one-line installer (macOS Apple Silicon MLX & Linux NVIDIA CUDA)
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/HadronML/Vtrino-Engine/main/install.sh | sh
#
# Optional environment variables:
#   VTRINO_EXTRA=cuda|mlx|cpu    Override backend auto-detection
#   VTRINO_INSTALL_DIR=PATH      Install directory (default: ~/.local/share/vtrino-engine)
#   VTRINO_BIN_DIR=PATH          Bin directory for `vtrino` (default: ~/.local/bin)
#   VTRINO_REF=BRANCH_OR_TAG     Git branch or tag to install (default: main)
#   VTRINO_REPO_URL=URL          Git repository URL override

set -eu

REPO_URL="${VTRINO_REPO_URL:-https://github.com/HadronML/Vtrino-Engine.git}"
REF="${VTRINO_REF:-main}"
INSTALL_DIR="${VTRINO_INSTALL_DIR:-$HOME/.local/share/vtrino-engine}"
BIN_DIR="${VTRINO_BIN_DIR:-$HOME/.local/bin}"

info() {
    printf '==> %s\n' "$*"
}

warn() {
    printf 'WARNING: %s\n' "$*" >&2
}

die() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 1
}

has_cmd() {
    command -v "$1" >/dev/null 2>&1
}

detect_extra() {
    if [ -n "${VTRINO_EXTRA:-}" ]; then
        case "$VTRINO_EXTRA" in
            cuda|mlx|cpu) printf '%s\n' "$VTRINO_EXTRA"; return 0 ;;
            *) die "Invalid VTRINO_EXTRA='$VTRINO_EXTRA' (expected: cuda, mlx, or cpu)" ;;
        esac
    fi

    os_name="$(uname -s)"
    arch_name="$(uname -m)"

    if [ "$os_name" = "Darwin" ]; then
        if [ "$arch_name" = "arm64" ]; then
            printf 'mlx\n'
            return 0
        fi
        die "Intel macOS is not supported for local inference (requires Apple Silicon M1–M6 with 32GB+ unified memory). Set VTRINO_EXTRA=cpu for CLI/toy mode."
    fi

    if [ "$os_name" = "Linux" ]; then
        if has_cmd nvidia-smi || [ -e /dev/nvidia0 ]; then
            printf 'cuda\n'
            return 0
        fi
        die "No NVIDIA GPU detected on Linux (requires 12GB+ VRAM NVIDIA GPU + 32GB+ RAM). Set VTRINO_EXTRA=cuda to force CUDA install or VTRINO_EXTRA=cpu for CLI/toy mode."
    fi

    die "Unsupported OS: $os_name ($arch_name). Vtrino-Engine supports Linux (NVIDIA CUDA) and macOS (Apple Silicon MLX)."
}

ensure_uv() {
    if has_cmd uv; then
        return 0
    fi
    # Check common uv install locations before downloading.
    for candidate in "$HOME/.local/bin" "$HOME/.cargo/bin"; do
        if [ -x "$candidate/uv" ]; then
            PATH="$candidate:$PATH"
            export PATH
            return 0
        fi
    done

    info "Installing uv (Python package manager)..."
    if has_cmd curl; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    elif has_cmd wget; then
        wget -qO- https://astral.sh/uv/install.sh | sh
    else
        die "Neither curl nor wget is available to install uv. Install uv first: https://docs.astral.sh/uv/"
    fi

    for candidate in "$HOME/.local/bin" "$HOME/.cargo/bin"; do
        if [ -x "$candidate/uv" ]; then
            PATH="$candidate:$PATH"
            export PATH
            break
        fi
    done

    has_cmd uv || die "uv installation finished, but 'uv' was not found on PATH."
}

fetch_source() {
    parent_dir="$(dirname "$INSTALL_DIR")"
    mkdir -p "$parent_dir"

    if has_cmd git; then
        if [ -d "$INSTALL_DIR/.git" ]; then
            info "Updating Vtrino-Engine in $INSTALL_DIR ($REF)..."
            git -C "$INSTALL_DIR" remote set-url origin "$REPO_URL"
            git -C "$INSTALL_DIR" fetch --depth 1 origin "$REF"
            git -C "$INSTALL_DIR" -c advice.detachedHead=false checkout -f FETCH_HEAD
        else
            if [ -e "$INSTALL_DIR" ]; then
                rm -rf "$INSTALL_DIR"
            fi
            info "Cloning Vtrino-Engine into $INSTALL_DIR ($REF)..."
            git clone --depth 1 --branch "$REF" "$REPO_URL" "$INSTALL_DIR"
        fi
        return 0
    fi

    # Fallback when git is not installed (tarball from GitHub).
    case "$REPO_URL" in
        https://github.com/*)
            repo_base="${REPO_URL%.git}"
            tar_url="$repo_base/archive/refs/heads/$REF.tar.gz"
            info "Downloading Vtrino-Engine source archive ($REF)..."
            tmp_dir="$(mktemp -d)"
            trap 'rm -rf "$tmp_dir"' EXIT INT TERM
            if has_cmd curl; then
                curl -fsSL "$tar_url" -o "$tmp_dir/src.tar.gz"
            elif has_cmd wget; then
                wget -qO "$tmp_dir/src.tar.gz" "$tar_url"
            else
                die "Install git or curl/wget to download Vtrino-Engine."
            fi
            rm -rf "$INSTALL_DIR"
            mkdir -p "$INSTALL_DIR"
            tar -xzf "$tmp_dir/src.tar.gz" -C "$INSTALL_DIR" --strip-components=1
            rm -rf "$tmp_dir"
            trap - EXIT INT TERM
            ;;
        *)
            die "git is required to install from $REPO_URL"
            ;;
    esac
}

install_shim() {
    mkdir -p "$BIN_DIR"
    shim="$BIN_DIR/vtrino"
    cat >"$shim" <<EOF
#!/usr/bin/env sh
exec "$INSTALL_DIR/.venv/bin/vtrino" "\$@"
EOF
    chmod +x "$shim"
}

main() {
    extra="$(detect_extra)"
    info "Detected backend extra: $extra"

    ensure_uv
    fetch_source
    INSTALL_DIR="$(cd "$INSTALL_DIR" && pwd)"
    mkdir -p "$BIN_DIR"
    BIN_DIR="$(cd "$BIN_DIR" && pwd)"

    info "Installing Vtrino-Engine with Python 3.12 (uv sync --extra $extra)..."
    if [ "$extra" = "cpu" ]; then
        (cd "$INSTALL_DIR" && uv sync --python 3.12 --no-dev)
    else
        (cd "$INSTALL_DIR" && uv sync --python 3.12 --no-dev --extra "$extra")
    fi

    if [ "$extra" = "cuda" ]; then
        if has_cmd cc || has_cmd gcc || has_cmd clang; then
            info "Building native CPU/UVA MoE helper..."
            if ! (cd "$INSTALL_DIR" && uv run --no-sync python -m vtrino_engine.backends.cpu.native build); then
                warn "Native CPU/UVA helper build failed (you can retry later with: cd $INSTALL_DIR && uv run python -m vtrino_engine.backends.cpu.native build)"
            fi
        else
            warn "No C compiler (cc/gcc/clang) found; skipping optional native CPU/UVA helper build."
        fi
    fi

    install_shim

    info "Installed vtrino -> $BIN_DIR/vtrino"

    case ":${PATH:-}:" in
        *":$BIN_DIR:"*)
            path_ready=1
            ;;
        *)
            path_ready=0
            ;;
    esac

    printf '\n'
    printf 'Vtrino-Engine is installed!\n'
    if [ "$path_ready" -eq 0 ]; then
        printf '\nAdd %s to your PATH (then open a new shell or run the line below):\n' "$BIN_DIR"
        printf '  export PATH="%s:$PATH"\n' "$BIN_DIR"
    fi
    printf '\nNext steps:\n'
    printf '  vtrino check   # verify GPU, RAM, disk space & optimal settings\n'
    printf '  vtrino chat    # interactive terminal chat\n'
    printf '  vtrino run     # start local OpenAI + Anthropic API server\n'
    printf '\nTo update later, re-run this installer.\n'
    printf 'To uninstall: rm -rf "%s" "%s/vtrino"\n' "$INSTALL_DIR" "$BIN_DIR"
}

main "$@"
