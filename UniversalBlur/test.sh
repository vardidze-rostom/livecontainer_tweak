#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../build/ub"
for pair in 0001.jpg:face.jpg 0002.png:face2.png; do
    [[ -s ${pair#*:} ]] || curl -fsSL "https://raw.githubusercontent.com/openvinotoolkit/open_model_zoo/master/models/intel/age-gender-recognition-retail-0013/assets/age-gender-recognition-retail-${pair%:*}" -o "${pair#*:}"
done
mkdir -p UBModels
for m in Face Body BodyResNet Child; do xcrun coremlcompiler compile "$m.mlpackage" UBModels; done
xcrun clang -fobjc-arc -O2 ../../UniversalBlur/Test.m ../../UniversalBlur/Voice.m -framework AppKit -framework Foundation -framework QuartzCore -framework Vision -framework CoreVideo -framework CoreImage -framework CoreML -framework CoreGraphics -o test
./test
if [[ -s voice_gender.onnx && -x env/bin/python ]]; then
    env/bin/python ../../UniversalBlur/convert_voice.py voice_gender.onnx VoiceModel.h
    xcrun clang -I. -fobjc-arc -O2 -Wall ../../UniversalBlur/VoiceTest.m \
        -framework Foundation -framework AVFoundation -framework AudioToolbox -framework CoreMedia -o voice-test
    ./voice-test
else
    echo "Voice model tests skipped. Run UniversalBlur/build.sh to prepare weights."
fi
