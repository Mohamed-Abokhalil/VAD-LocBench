#!/bin/bash
# Resumable download of raw XD-Violence TRAINING videos (authors' OneDrive) and the ShanghaiTech
# archive (HF mirror 123zdm/ShanghaiTech of the svip-lab shanghaitech.tar.gz; verified later against GT frame counts).
R=data/raw
SP="https://stuxidianeducn-my.sharepoint.com/:u:/g/personal/pengwu_stu_xidian_edu_cn"
dl() { # url out size
  local ck=$(mktemp)
  for i in $(seq 1 30); do
    if [ -f "$2" ] && [ "$(stat -c %s "$2")" = "$3" ]; then echo "OK $2"; return; fi
    curl -sSL --retry 5 -C - -c "$ck" -b "$ck" -o "$2" "$1"
    echo "retry $i for $2 ($(stat -c %s "$2" 2>/dev/null))"; sleep 15
  done
}
for j in aa ab ac ad ae af ag; do
  s=1073741824; [ $j = ag ] && s=550511474
  dl "https://huggingface.co/datasets/123zdm/ShanghaiTech/resolve/main/shanghaitech.tar.gz.$j" $R/sh_videos/shanghaitech.tar.gz.$j $s
done
echo SH_DL_DONE
dl "$SP/ERiQQLUAex1CnwuBIEOK9YgBtcqU3hR_ZDtahCwLtVVkew?e=QHJ3bz&download=1" $R/xd_videos/1-1004.zip 11858055997
dl "$SP/EU-CqR-yYmVEqlFR1qHs3ZwB_Xfmi9d2augzSoOgDM66ug?e=gNNLIR&download=1" $R/xd_videos/1005-2004.zip 14911939983
dl "$SP/EVcHk8zeeQJGhoDrsj1I-RsBXwGgOwrr_qU_8Yvx1KVnEw?e=84ftkC&download=1" $R/xd_videos/2005-2804.zip 19401894490
dl "$SP/EV9x2SOsTWNFjAAukYmTVIEBKTFz2rc_lkJ4N-8Y7AbIvA?e=fOZU2d&download=1" $R/xd_videos/2805-3319.zip 14929726173
dl "$SP/ERGkxZqFDJlGs4GM1CvhOY4B5ASIKQIS4elt3VWZqjR65g?e=jdbmcO&download=1" $R/xd_videos/3320-3954.zip 13526492922
echo XD_DL_DONE
