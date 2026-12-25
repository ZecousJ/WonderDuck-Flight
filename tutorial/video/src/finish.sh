#!/bin/bash
# 合成：拼接分段 + 统一响度 + 章节标记；输出 mp4 / srt / 封面
set -e; cd "$(dirname "$0")/.."; B=build; O=WonderDuck_Twin7_装配教程
node -e "
const d=JSON.parse(require('fs').readFileSync('$B/timeline.json'));let s=';FFMETADATA1\ntitle=WonderDuck Twin-7 飞行背包装配教程（T7-PETG-v3-21700）\n';
d.chapters.forEach((c,i)=>{const a=d.beats.find(b=>b.chapter===c.id).t0,n=d.chapters[i+1],z=n?d.beats.find(b=>b.chapter===n.id).t0:d.total;s+='[CHAPTER]\nTIMEBASE=1/1000\nSTART='+Math.round(a*1000)+'\nEND='+Math.round(z*1000)+'\ntitle='+(c.step?'第 '+c.step+' 步 ':'')+c.title+'\n';});require('fs').writeFileSync('$B/meta.txt',s)"
M=$(ffmpeg -hide_banner -i $B/narration.wav -af loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json -f null - 2>&1 | sed -n '/^{/,/^}/p')
v(){ echo "$M" | python3 -c "import json,sys;print(json.load(sys.stdin)['$1'])"; }
ffmpeg -v error -y -f concat -safe 0 -i $B/seg/list.txt -i $B/narration.wav -i $B/meta.txt -map 0:v -map 1:a -map_metadata 2 -map_chapters 2 -c:v copy \
 -af "loudnorm=I=-16:TP=-1.5:LRA=11:measured_I=$(v input_i):measured_TP=$(v input_tp):measured_LRA=$(v input_lra):measured_thresh=$(v input_thresh):linear=true,aresample=48000" -c:a aac -b:a 160k -metadata:s:a:0 language=chi -movflags +faststart "$O.mp4"
cp $B/subs.srt "$O.srt"; ls -la $O.*
