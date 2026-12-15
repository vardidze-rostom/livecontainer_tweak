#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build/ub dist
src="$PWD/UniversalBlur"
out="$(mktemp -d "$PWD/build/ub/stage.XXXXXX")"
pkg="$out/UniversalBlur"
mkdir -p "$pkg/UBModels"
(
cd build/ub
if [[ ! -d BodyResNet.mlpackage || ! -d Body.mlpackage || ! -d Face.mlpackage || ${RECONVERT:-0} == 1 ]]; then
    python3.12 -m venv env
    env/bin/pip install coremltools==9.0 numpy==2.5.5 openvino==2026.5.1 pillow==13.0.0
    while read -r hash file; do
        [[ -s "$file" ]] || curl -fSL "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/${file%.*}/FP16/$file" -o "$file"
    done < "$src/checksums"
    shasum -a 384 -c "$src/checksums"
    env/bin/python "$src/convert.py"
fi
for m in Face Body BodyResNet; do xcrun coremlcompiler compile "$m.mlpackage" "$pkg/UBModels"; done
)
cp UniversalBlur/OpenVINO-LICENSE UniversalBlur/NOTICE LICENSE "$pkg/UBModels/"
xxd -i UniversalBlur/Media.js > "$out/Media.h"
xcrun --sdk iphoneos clang -I"$out" -arch arm64 -miphoneos-version-min=17.4 -dynamiclib -fobjc-arc -O2 -Wall \
  -install_name @rpath/UniversalBlur.dylib UniversalBlur/Blur.m -o "$pkg/UniversalBlur.dylib" \
  -framework AVKit -framework WebKit -framework UIKit -framework Foundation -framework QuartzCore -framework AVFoundation -framework CoreMedia \
  -framework CoreVideo -framework CoreImage -framework Vision -framework CoreML -framework CoreGraphics
codesign -f -s - "$pkg/UniversalBlur.dylib"
(cd "$out" && zip -Xqr UniversalBlur.zip UniversalBlur)
mv "$out/UniversalBlur.zip" dist/
echo "$pkg"
