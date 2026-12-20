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
if [[ ! -d BodyResNet.mlpackage || ! -d Body.mlpackage || ! -d Face.mlpackage || ! -d Child.mlpackage || ${RECONVERT:-0} == 1 ]]; then
    python3.12 -m venv env
    env/bin/pip install coremltools==9.0 numpy==2.5.5 openvino==2026.5.1 onnx==1.23.2 pillow==13.0.0
    while read -r hash file; do
        [[ -s "$file" ]] || curl -fSL "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/${file%.*}/FP16/$file" -o "$file"
    done < "$src/checksums"
    shasum -a 384 -c "$src/checksums"
    env/bin/python "$src/convert.py"
    [[ -s fairface.onnx ]] || curl -fSL "https://huggingface.co/garavv/fairface-onnx/resolve/main/fairface.onnx" -o fairface.onnx
    echo "225d30dacf4a5790cab1a9b9dc65f24471f978223679810b66bd1c22f8e2aa351ee46fa7d4611dff0ca64b3b46224002  fairface.onnx" | shasum -a 384 -c -
    env/bin/python "$src/convert_child.py" fairface.onnx Child.mlpackage
fi
for m in Face Body BodyResNet Child; do xcrun coremlcompiler compile "$m.mlpackage" "$pkg/UBModels"; done
)
[[ -s build/ub/voice_gender.onnx ]] || curl -fSL "https://huggingface.co/syntropicsignal-ai/gender-voice-classifier/resolve/main/gender_classifier_200k.onnx" -o build/ub/voice_gender.onnx
echo "e98f8bc6d7960a8a2169368fe4533636903e712790e96dbff81b679ede5de252  build/ub/voice_gender.onnx" | shasum -a 256 -c -
[[ -x build/ub/env/bin/python ]] || { python3.12 -m venv build/ub/env && build/ub/env/bin/pip install onnx==1.23.2 numpy==2.5.5; }
build/ub/env/bin/python "$src/convert_voice.py" build/ub/voice_gender.onnx "$out/VoiceModel.h"
cp UniversalBlur/OpenVINO-LICENSE UniversalBlur/NOTICE LICENSE "$pkg/UBModels/"
xxd -i UniversalBlur/Media.js > "$out/Media.h"
xcrun --sdk iphoneos clang -I"$out" -arch arm64 -miphoneos-version-min=17.4 -dynamiclib -fobjc-arc -O2 -Wall \
  -install_name @rpath/UniversalBlur.dylib UniversalBlur/Blur.m UniversalBlur/Voice.m -o "$pkg/UniversalBlur.dylib" \
  -framework VideoToolbox -framework AVKit -framework WebKit -framework UIKit -framework Foundation -framework QuartzCore -framework AVFoundation -framework CoreMedia \
  -framework CoreVideo -framework CoreImage -framework Vision -framework CoreML -framework CoreGraphics -framework AudioToolbox
codesign -f -s - "$pkg/UniversalBlur.dylib"
(cd "$out" && zip -Xqr UniversalBlur.zip UniversalBlur)
mv "$out/UniversalBlur.zip" dist/
echo "$pkg"
