#!/bin/bash
# keep resuming the XD I3D zip until it reaches the server size
F=data/raw/xd_i3d/i3d-features.zip
TOTAL=41176272748
U="https://stuxidianeducn-my.sharepoint.com/:u:/g/personal/pengwu_stu_xidian_edu_cn/EYcpIgLj2TxKhlPlWcfjsZ4Bbe5tz7AbqH_eP3ZzM6Ul-Q?e=yRpwqq&download=1"
while [ "$(stat -c %s $F)" -lt $TOTAL ]; do
  ck=$(mktemp); curl -sSL -C - -c $ck -b $ck -o $F "$U"; echo "$(date +%H:%M) size $(stat -c %s $F)"; sleep 15
done
echo XD_I3D_COMPLETE
