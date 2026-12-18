#!/bin/bash
# Resumable download of official XD-Violence V1.0 features from the authors' OneDrive.
R=data/raw
dl() { # url out
  local ck=$(mktemp)
  for i in 1 2 3 4 5 6 7 8; do
    curl -sSL --retry 5 -C - -c "$ck" -b "$ck" -o "$2" "$1" && break
    echo "retry $i for $2"; sleep 20
  done
  ls -la "$2"
}
dl "https://stuxidianeducn-my.sharepoint.com/:u:/g/personal/pengwu_stu_xidian_edu_cn/EUyJX2Pb67tMhdkzxGRmdUMBD-vhDSjlnl-VeY1DvUM3ug?e=SHcfaj&download=1" $R/xd_vggish/vggish-features.zip
dl "https://stuxidianeducn-my.sharepoint.com/:u:/g/personal/pengwu_stu_xidian_edu_cn/EYcpIgLj2TxKhlPlWcfjsZ4Bbe5tz7AbqH_eP3ZzM6Ul-Q?e=yRpwqq&download=1" $R/xd_i3d/i3d-features.zip
echo XD_DL_DONE
