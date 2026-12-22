#!/usr/bin/env bash
# Install the official MEME Suite release locally for reproducible baseline runs.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
version=5.5.8
prefix="$root/.tools/meme-$version"
if [[ -x "$prefix/bin/meme" && -x "$prefix/bin/streme" && -x "$prefix/bin/tomtom" ]]; then
    printf 'MEME Suite ready: %s/bin\n' "$prefix"
    exit 0
fi
build_dir="$(mktemp -d)"
trap 'rm -rf "$build_dir"' EXIT
archive="$build_dir/meme-$version.tar.gz"
if [[ -n "${MOTIFLAB_MEME_ARCHIVE:-}" ]]; then
    cp "$MOTIFLAB_MEME_ARCHIVE" "$archive"
else
    curl -fL "https://meme-suite.org/meme/meme-software/$version/meme-$version.tar.gz" -o "$archive"
fi
expected_sha256=1b4a1753795c09b1d46de6c4a3f04b33c1bcc3e41bbcf4e6e14220e8ad76743b
actual_sha256="$(shasum -a 256 "$archive" | cut -d ' ' -f 1)"
if [[ "$actual_sha256" != "$expected_sha256" ]]; then
    printf 'Unexpected MEME archive SHA-256: %s\n' "$actual_sha256" >&2
    exit 1
fi
tar -xzf "$archive" -C "$build_dir"
cd "$build_dir/meme-$version"
./configure --prefix="$prefix" --enable-build-libxml2 --enable-build-libxslt --disable-web --disable-dependency-tracking
make -j "${MOTIFLAB_BUILD_JOBS:-4}"
make install
printf 'MEME Suite ready: %s/bin\n' "$prefix"
