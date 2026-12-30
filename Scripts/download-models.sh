#!/bin/bash
# Download one model and verify the files against Hugging Face.
set -euo pipefail
usage() {
  echo "Usage: $0 TASK SIZE [--output DIR]" >&2
  echo "Tasks: detection, objects365, segmentation, pose, orientedDetection, classification" >&2
  echo "Sizes: nano, small, medium, large, extraLarge" >&2
  exit 2
}
[[ $# == 2 || ( $# == 4 && $3 == --output && -n $4 ) ]] || usage
case "$1" in
  detection|det) suffix="" ;;
  objects365|obj365) suffix=-obj365 ;;
  segmentation|seg) suffix=-seg ;;
  pose) suffix=-pose ;;
  orientedDetection|obb) suffix=-obb ;;
  classification|cls) suffix=-cls ;;
  *) usage ;;
esac
case "$2" in
  nano|n) size=n ;;
  small|s) size=s ;;
  medium|m) size=m ;;
  large|l) size=l ;;
  extraLarge|xl) size=xl ;;
  *) usage ;;
esac

repo="iky1e/LibreYOLO26$size$suffix"
out=${4:-Models}
mkdir -p "$out"
stage=$(mktemp -d "$out/.ly26.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
hf download "$repo" --local-dir "$stage"
hf cache verify "$repo" --local-dir "$stage" --fail-on-missing-files --fail-on-extra-files
packages=("$stage"/*.mlpackage)
for package in "${packages[@]}"; do
  [[ -d "$package" ]] || { echo "No Core ML packages found." >&2; exit 1; }
  [[ ! -e "$out/${package##*/}" ]] || { echo "Package already exists. Choose another output directory." >&2; exit 1; }
done
mv "${packages[@]}" "$out/"
