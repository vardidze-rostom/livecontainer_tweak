#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for tool in xcodegen xcodebuild python3 curl; do
    command -v "$tool" >/dev/null || { echo "Missing tool: $tool" >&2; exit 1; }
done
mkdir -p build/source/bridge build/source/vendor/DeepFilterNet
cp -R Bridge/. build/source/bridge/
(
    cd build/source/bridge
    xcodegen generate
    pins=DeepFilterBridge.xcodeproj/project.xcworkspace/xcshareddata/swiftpm
    mkdir -p "$pins"
    cp Package.resolved "$pins/"
)
xcodebuild build -project build/source/bridge/DeepFilterBridge.xcodeproj \
    -scheme DeepFilterBridge -configuration Release -destination 'generic/platform=iOS' \
    -derivedDataPath "$PWD/build/source/xcode" -onlyUsePackageVersionsFromResolvedFile \
    'OTHER_CPLUSPLUSFLAGS=$(inherited) "-ffile-prefix-map='"$PWD"'=."'
products=build/source/xcode/Build/Products/Release-iphoneos
mkdir -p build/source/assets/Frameworks
ditto "$products/DeepFilterBridge.framework" build/source/assets/Frameworks/DeepFilterBridge.framework
ditto "$products/mlx-swift_Cmlx.bundle" build/source/assets/mlx-swift_Cmlx.bundle
(
    cd build/source/vendor/DeepFilterNet
    for file in config.json model.safetensors; do
        curl --retry 3 -fL "https://huggingface.co/iky1e/DeepFilterNet3-MLX/resolve/2439328cfebafb28099d9feff6890e29dbae2241/$file" -o "$file"
    done
    shasum -a 256 -c <<'CHECKSUMS'
cc96fe1bf688e99ed9d31c26ad881d8e0799394862eb35e0be2513afcb3cf7ca  config.json
fca0af2f25cad49d74fc9ac5f9155813416e4b350ec344bb433b4a48a9a76d38  model.safetensors
CHECKSUMS
)
./build.sh build/source
