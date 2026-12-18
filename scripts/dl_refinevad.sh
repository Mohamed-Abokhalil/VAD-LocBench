#!/bin/bash
R=data/raw/refinevad
for f in UCF_Crime.tar.gz:2135124331 XD_Violence.tar.gz:2419563435; do n=${f%%:*}; s=${f##*:}
  for i in $(seq 1 20); do [ -f $R/$n ] && [ "$(stat -c %s $R/$n)" = "$s" ] && break
    curl -sSL --retry 5 -C - -o $R/$n "https://huggingface.co/datasets/JunheeLee/RefineVAD_Dataset/resolve/main/$n"; sleep 5; done
  echo "OK $n"; done
cd $R && for n in UCF_Crime XD_Violence; do [ -d $n ] || tar -xzf $n.tar.gz; done; echo REFINE_DL_DONE
