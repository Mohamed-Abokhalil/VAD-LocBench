#!/bin/bash
# unzip XD part 4 now; wait for part 5 download (dl_raw_videos.sh prints XD_DL_DONE) and unzip it; write marker
cd "$(dirname "$0")/../data/raw/xd_videos"
unzip -q -n 2805-3319.zip -d . ; echo XD4_UNZIP_DONE
until grep -q XD_DL_DONE ../../../logs/dl_raw_videos.out; do sleep 120; done
unzip -q -n 3320-3954.zip -d . ; echo XD5_UNZIP_DONE
touch ../../../logs/xd_all_unzipped.flag
