#!/usr/bin/env bash
# Login node, once: download Peptides-func (LRGB) into data/raw/peptides_func/ and check the SHA-256 of data/README.md.
# If the download is blocked on the cluster, download the zip on your own computer and copy it to
# data/raw/peptides_func/peptidesfunc.zip (scp), then run this script again: it only unpacks and checks.
set -e
cd "$(dirname "$0")/../.."
D=data/raw/peptides_func
ZIP=$D/peptidesfunc.zip
mkdir -p "$D"
if [ ! -f "$ZIP" ]; then
  curl -L --fail -o "$ZIP" "https://www.dropbox.com/s/ycsq37q8sxs1ou8/peptidesfunc.zip?dl=1"
fi
echo "be12f754516746e77f16d62c4e3aca7f0c96aed90d2a81e7d87cba68951ad21a  $ZIP" | sha256sum -c -
if [ ! -f "$D/peptidesfunc/test.pt" ]; then
  unzip -q -o "$ZIP" -d "$D"
fi
sha256sum -c - <<EOF
f79896a52fd153d75925d5975b7298b57bdf72f0250d9e4bddf1f976174f1a6e  $D/peptidesfunc/train.pt
14eb498022cefbabb7ca32a8220f0997469f6be40c438c3a1f94d1f1595c5b0f  $D/peptidesfunc/val.pt
49943419a7c3c301ccceeab76adbb3e84d9881920c6574eff573a57eb990e28d  $D/peptidesfunc/test.pt
EOF
echo "Peptides-func ready in $D/peptidesfunc/"
