#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
reference="${1:-build/source}"
assets="$reference/build/dfn-assets"
if [[ -d "$reference/assets" ]]; then
    assets="$reference/assets"
fi
bridge="$assets/Frameworks/DeepFilterBridge.framework"
metal="$assets/mlx-swift_Cmlx.bundle/default.metallib"
vendor="$reference/vendor"

for file in "$bridge/DeepFilterBridge" "$bridge/Info.plist" "$metal" \
    "$vendor/DeepFilterNet/config.json" "$vendor/DeepFilterNet/model.safetensors"; do
    if [[ ! -s "$file" ]]; then
        printf 'Missing DeepFilterNet asset: %s. Run ./build-from-source.sh first.\n' "$file" >&2
        exit 1
    fi
done

mkdir -p dist
stage="$(mktemp -d "$PWD/dist/.build.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
package="$stage/LCMusicFilter"
resources="$package/DeepFilterBridge.framework"
mkdir -p "$resources"
cp "$bridge/DeepFilterBridge" "$bridge/Info.plist" "$resources/"
cp "$metal" "$resources/mlx.metallib"
mkdir -p "$resources/DeepFilterNet"
cp "$vendor/DeepFilterNet/config.json" "$vendor/DeepFilterNet/model.safetensors" "$resources/DeepFilterNet/"
licenses="$resources/Licenses"
mkdir -p "$licenses/DeepFilterNet-mlx"
cp LICENSE "$licenses/LCMusicFilter-MIT.txt"
cp ThirdParty/DeepFilterNet-mlx/{LICENSE-APACHE,LICENSE-MIT,NOTICE} "$licenses/DeepFilterNet-mlx/"
cp ThirdParty/{MODEL.md,DeepFilterNet-MIT.txt,EventSource-LICENSE.md.txt,MLX-Swift-MIT.txt} \
    ThirdParty/{PocketFFT-LICENSE,fmt-LICENSE,json-LICENSE.MIT,metal-cpp-LICENSE,mlx-LICENSE,mlx-c-LICENSE}.txt \
    ThirdParty/swift-{asn1,crypto}-{LICENSE,NOTICE}.txt \
    ThirdParty/swift-{huggingface,numerics}-LICENSE.txt "$licenses/"

python3 - <<'PYTHON' > "$stage/BraveScript.h"
import json
from pathlib import Path
print('static NSString *const LCBraveScript = @' + json.dumps(Path('Sources/Brave.js').read_text()) + ';')
print('static NSString *const LCBraveYouTube = @' + json.dumps(Path('Sources/BraveYouTube.js').read_text()).replace('?', chr(92) + '?') + ';')
print('#if LC_BRAVE_MEDIA_PROBE')
print('static NSString *const LCBraveMediaProbe = @' + json.dumps(Path('Sources/BraveMediaProbe.js').read_text()) + ';')
print('#endif')
PYTHON

probe_enabled=0
if [[ "${LC_BRAVE_MEDIA_PROBE:-0}" == 1 ]]; then
    probe_enabled=1
fi

sdk="$(xcrun --sdk iphoneos --show-sdk-path)"
xcrun --sdk iphoneos clang -arch arm64 -isysroot "$sdk" -miphoneos-version-min=18.0 \
    -dynamiclib -install_name @rpath/LCMusicFilter.dylib -fobjc-arc -fvisibility=hidden -O2 \
    -DLC_BRAVE_MEDIA_PROBE="$probe_enabled" -Wall -Wextra -Werror -I"$stage" -framework WebKit Sources/*.m -framework Foundation -framework UIKit \
    -framework CoreGraphics -framework AVFoundation -framework AudioToolbox -framework CoreMedia \
    -o "$package/LCMusicFilter.dylib"

xcrun strip -S -x "$resources/DeepFilterBridge"
/usr/bin/codesign --force --sign - "$resources"
/usr/bin/codesign --force --sign - "$package/LCMusicFilter.dylib"
if LC_ALL=C grep -aFq -e "$HOME/" -e "$PWD/" -e '/Users/' "$resources/DeepFilterBridge" "$resources/mlx.metallib" "$package/LCMusicFilter.dylib"; then
    echo "Local paths found in binaries. Rebuild with ./build-from-source.sh." >&2
    exit 1
fi
(cd "$stage" && /usr/bin/zip -Xqr LCMusicFilter.zip LCMusicFilter)
mv -f "$stage/LCMusicFilter.zip" dist/LCMusicFilter.zip
printf 'Built %s/dist/LCMusicFilter.zip\n' "$PWD"
