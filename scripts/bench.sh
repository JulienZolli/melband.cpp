#!/usr/bin/env bash
# Reproduces the measurements of the README on a public, freely licensed recording.
#
#   scripts/bench.sh [WORKDIR]          (default: ./bench-work; about 3 GB of downloads and builds)
#
# Clip: "Free Software Song Bulgarian Style" (Mark Forry, Yvette Osborne, Ron Fox, Steve Finney, Bill Cope,
# Kip McAtee, Ernie Provencher, Dan Auvil), CC BY-SA 3.0, from Wikimedia Commons:
# https://commons.wikimedia.org/wiki/File:Free_Software_Song_Bulgarian_Style.ogg
# The 20 s excerpt from 1:00 (3 passes of 11 s) is used for every engine; the whole song (3:08) for melband.cpp only,
# to see how memory grows with the track.
#
# Needs: git, cmake, a C++17 compiler, curl, ffmpeg, GNU time (/usr/bin/time), taskset (util-linux), python3 with
# numpy, and for the PyTorch reference: torch, pyyaml, librosa, packaging, einops==0.6.1,
# rotary_embedding_torch==0.3.5, beartype==0.14.1.
# Environment: CORES (taskset list, default 0-3), THREADS (default 4), CMAKE_FLAGS (default: portable AVX2 build),
# SKIP_TORCH=1, SKIP_STEMS=1, SKIP_FULL=1 to leave out the PyTorch, stems.cpp or whole-song runs.
#
# Every run prints a line "RUN name rc=... wall=... rss_mb=... compute_buffer=... {json}" and every comparison a line
# "SNR ref=... x=... snr_db=..."; both go to WORKDIR/results.txt.
set -uo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
W=$(mkdir -p "${1:-bench-work}" && cd "${1:-bench-work}" && pwd)
CORES=${CORES:-0-3}
THREADS=${THREADS:-4}
CMAKE_FLAGS=${CMAKE_FLAGS:-"-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF"}

CLIP_URL=https://upload.wikimedia.org/wikipedia/commons/e/e9/Free_Software_Song_Bulgarian_Style.ogg
CLIP_SHA256=2fe9e85af30441fccffc1032e34b22c98f342cc8663e327a28e9aea4c2da7088
UPSTREAM_COMMIT=9bc935c477c22b89972374eca096a6311405350c   # BSRoformer.cpp v0.1.0
STEMS_COMMIT=ea608c2a1f2db45a6aac5d4c23bf9446ff9a1548       # stems.cpp
KIM_COMMIT=25f44ffb55ee3c301281bba21b2d6d311cb69ae2         # Mel-Band-Roformer-Vocal-Model
# stems.cpp's models.sh downloads its GGUFs from the main branch on Hugging Face: check they are the files measured
STEMS_F32_SHA256=acefa0d21648549e6a2edb4e2757106961672cb0b45a37f4689dc2537a536e57
STEMS_F16_SHA256=096e097b66367654c9b909979a55cf873a7a4d784f4599d4754ff420492ee139

O=$W/out
mkdir -p "$O"
R=$W/results.txt
: > "$R"
TS="taskset -c $CORES"
JOBS=$(nproc)   # before OMP_NUM_THREADS, which GNU nproc obeys
export OMP_NUM_THREADS=$THREADS

res() { echo "$*" | tee -a "$R"; }
stage() { echo "== $* ($(date -u +%H:%M:%S))"; }
die() { echo "error: $*" >&2; exit 1; }

for c in git cmake curl ffmpeg taskset python3 sha256sum; do command -v $c > /dev/null || die "$c not found"; done
[ -x /usr/bin/time ] || die "GNU time not found at /usr/bin/time (Debian/Ubuntu package: time)"

# run NAME CMD...: wall time and peak RSS from GNU time, compute buffer and JSON line from the engine's output
run() {
    local name=$1; shift
    /usr/bin/time -v -o "$O/$name.time" "$@" > "$O/$name.stdout" 2> "$O/$name.stderr"
    local rc=$?
    local rss wall cb js
    rss=$(awk '/Maximum resident/{print int($6/1024)}' "$O/$name.time")
    wall=$(awk '/Elapsed \(wall/{print $8}' "$O/$name.time")
    cb=$(grep -ho "compute_buffer=[0-9.]* MiB" "$O/$name.stdout" "$O/$name.stderr" | tail -1)
    js=$(grep -h '^{' "$O/$name.stdout" | tail -1)
    res "RUN $name rc=$rc wall=$wall rss_mb=$rss $cb $js"
}
# snr REF OUT: global SNR over both channels (scripts/compare_wav.py)
snr() {
    local db
    db=$(python3 -I "$REPO/scripts/compare_wav.py" --json "$1" "$2" |
        python3 -I -c 'import json, sys; print(format(json.load(sys.stdin)["snr_db"], ".1f"))')
    res "SNR ref=${1#"$O"/} x=${2#"$O"/} snr_db=$db"
}
same() { cmp -s "$1" "$2" && res "SAME ${1#"$O"/} ${2#"$O"/}" || res "DIFF ${1#"$O"/} ${2#"$O"/}"; }

stage "machine"
res "CPU $(lscpu | sed -n 's/^Model name: *//p') ; nproc=$JOBS ; cores=$CORES threads=$THREADS"
res "FLAGS $CMAKE_FLAGS"

stage "clip"
[ -f "$W/song.ogg" ] || curl -fsSL -o "$W/song.ogg" "$CLIP_URL" || die "clip download failed"
echo "$CLIP_SHA256  $W/song.ogg" | sha256sum -c --quiet || die "clip checksum mismatch"
ffmpeg -v error -y -i "$W/song.ogg" -ss 60 -t 20 -ar 44100 -ac 2 -c:a pcm_s16le "$W/clip.wav" || die "ffmpeg"
ffmpeg -v error -y -i "$W/song.ogg" -ar 44100 -ac 2 -c:a pcm_s16le "$W/song.wav" || die "ffmpeg"
A=$W/clip.wav
res "CLIP clip.wav $(sha256sum "$A" | cut -c1-16) song.wav $(sha256sum "$W/song.wav" | cut -c1-16) (ffmpeg $(ffmpeg -version | awk 'NR==1{print $3}'))"

stage "checkpoint and GGUF"
python3 -I "$REPO/scripts/fetch_checkpoint.py" "$W/MelBandRoformer.ckpt" || die "checkpoint"
CK=$W/MelBandRoformer.ckpt
for t in mixed q8_0 f32; do
    [ -f "$W/$t.gguf" ] || python3 -I "$REPO/scripts/convert_melband.py" "$CK" "$W/$t.gguf" --types $t > /dev/null || die "convert $t"
    res "GGUF $t $(stat -c %s "$W/$t.gguf") bytes"
done
# the same files with zero_dc = true, BSRoformer.cpp's default: the DC bin of the mask is zeroed
python3 -I - "$W" <<'EOF'
import struct, sys
key = b"mel_band_roformer.zero_dc"
pat = struct.pack("<Q", len(key)) + key + struct.pack("<I", 7)  # GGUF bool
for name in ("mixed", "f32"):
    d = bytearray(open(f"{sys.argv[1]}/{name}.gguf", "rb").read())
    i = d.index(pat) + len(pat)
    assert d[i] == 0
    d[i] = 1
    open(f"{sys.argv[1]}/{name}-zerodc.gguf", "wb").write(d)
EOF

stage "build melband.cpp"
[ -f "$REPO/ggml/CMakeLists.txt" ] || git -C "$REPO" submodule update --init ggml || die "ggml submodule"
cmake -S "$REPO" -B "$W/build" -DCMAKE_BUILD_TYPE=Release $CMAKE_FLAGS > "$O/build.log" 2>&1 &&
    cmake --build "$W/build" -j"$JOBS" >> "$O/build.log" 2>&1 || die "build, see $O/build.log"
(cd "$W/build" && ctest -L unit 2>&1 | grep -E "tests passed|tests failed" | tee -a "$R")
MB=$W/build/melband

stage "build BSRoformer.cpp (upstream)"
[ -d "$W/upstream" ] || git clone -q https://github.com/chenmozhijin/BSRoformer.cpp "$W/upstream"
git -C "$W/upstream" checkout -q "$UPSTREAM_COMMIT"
cmake -S "$REPO/scripts/bench" -B "$W/build-upstream" -DCMAKE_BUILD_TYPE=Release -DBSR_SRC="$W/upstream" \
    -DGGML_SRC="$REPO/ggml" -DGGML_LLAMAFILE=ON $CMAKE_FLAGS > "$O/build-upstream.log" 2>&1 &&
    cmake --build "$W/build-upstream" -j"$JOBS" >> "$O/build-upstream.log" 2>&1 || die "upstream build"
UP=$W/build-upstream/upstream_separate

stage "melband.cpp and upstream, $(basename "$A")"
run up_clip $TS "$UP" "$W/q8_0.gguf" "$A" "$O/up_clip.wav"
run mixed_clip $TS "$MB" "$W/mixed.gguf" "$A" "$O/mixed_clip.wav" -t "$THREADS" --json
run f32_clip $TS "$MB" "$W/f32.gguf" "$A" "$O/f32_clip.wav" -t "$THREADS" --json
run q8_clip $TS "$MB" "$W/q8_0.gguf" "$A" "$O/q8_clip.wav" -t "$THREADS" --json
run mixed_notile_clip $TS "$MB" "$W/mixed.gguf" "$A" "$O/mixed_notile_clip.wav" -t "$THREADS" --tile-rows 0 --json
run mixed_tile2048_clip $TS "$MB" "$W/mixed.gguf" "$A" "$O/mixed_tile2048_clip.wav" -t "$THREADS" --tile-rows 2048 --json
run mixed_zerodc_clip $TS "$MB" "$W/mixed-zerodc.gguf" "$A" "$O/mixed_zerodc_clip.wav" -t "$THREADS" --json
run f32_zerodc_clip $TS "$MB" "$W/f32-zerodc.gguf" "$A" "$O/f32_zerodc_clip.wav" -t "$THREADS" --json
same "$O/mixed_notile_clip.wav" "$O/mixed_clip.wav"
same "$O/mixed_tile2048_clip.wav" "$O/mixed_clip.wav"

if [ "${SKIP_FULL:-0}" != 1 ]; then
    stage "melband.cpp, whole song"
    run mixed_song $TS "$MB" "$W/mixed.gguf" "$W/song.wav" "$O/mixed_song.wav" -t "$THREADS" --json
    run mixed_notile_song $TS "$MB" "$W/mixed.gguf" "$W/song.wav" "$O/mixed_notile_song.wav" -t "$THREADS" --tile-rows 0 --json
    same "$O/mixed_notile_song.wav" "$O/mixed_song.wav"
fi

stage "melband.cpp, Kim's chunking"
# no normalization in Kim's script: vocals can peak above 1.0 on a loud mix, so these runs write float WAVs (16-bit
# output would clip, and stems.cpp would rescale it)
run legacy_mixed_clip $TS "$MB" "$W/mixed.gguf" "$A" "$O/legacy_mixed_clip.wav" -t "$THREADS" --legacy-chunking --no-normalize --format f32 --json
run legacy_f32_clip $TS "$MB" "$W/f32.gguf" "$A" "$O/legacy_f32_clip.wav" -t "$THREADS" --legacy-chunking --no-normalize --format f32 --json

if [ "${SKIP_STEMS:-0}" != 1 ]; then
    stage "stems.cpp"
    [ -d "$W/stems" ] || git clone -q https://github.com/betweentwomidnights/stems.cpp "$W/stems"
    git -C "$W/stems" checkout -q "$STEMS_COMMIT" && git -C "$W/stems" submodule update -q --init --recursive
    res "STEMS commit $(git -C "$W/stems" rev-parse --short HEAD) ggml $(git -C "$W/stems/ggml" rev-parse --short HEAD)"
    (cd "$W/stems" && JOBS=$JOBS ./build.sh cpu $CMAKE_FLAGS > "$O/build-stems.log" 2>&1) || die "stems.cpp build"
    (cd "$W/stems" && ./models.sh mel_band_roformer_kim > "$O/models-stems.log" 2>&1 &&
        ./models.sh mel_band_roformer_kim --encoding f16 >> "$O/models-stems.log" 2>&1) || die "stems.cpp models"
    for enc in F32 F16; do
        m=$W/stems/models/mel_band_roformer_kim-0.2B-v1.0-$enc.gguf
        sha=STEMS_${enc}_SHA256
        echo "${!sha}  $m" | sha256sum -c --quiet || die "stems.cpp $enc GGUF checksum mismatch"
        run stems_${enc}_clip $TS "$W/stems/build/bin/stems-split" -m "$m" -i "$A" -o "$O/stems_${enc}_clip" \
            --stems vocals --threads "$THREADS" --device cpu --float32
    done
fi

if [ "${SKIP_TORCH:-0}" != 1 ]; then
    stage "PyTorch fp32"
    [ -d "$W/kim" ] || git clone -q https://github.com/KimberleyJensen/Mel-Band-Roformer-Vocal-Model "$W/kim"
    git -C "$W/kim" checkout -q "$KIM_COMMIT"
    T="python3 -I $REPO/scripts/bench/torch_ref.py"
    run torch_sep_clip $TS $T separate "$W/kim" "$CK" "$A" "$O/torch_sep_clip.wav" --threads "$THREADS"
    grep -h TORCH "$O/torch_sep_clip.stdout" | tee -a "$R"
    run torch_demix_clip $TS $T demix "$W/kim" "$CK" "$A" "$O/torch_demix_clip.wav" --threads "$THREADS" --float
    grep -h TORCH "$O/torch_demix_clip.stdout" | tee -a "$R"

    stage "SNR"
    REF=$O/torch_sep_clip.wav
    for x in up_clip mixed_clip f32_clip q8_clip mixed_zerodc_clip f32_zerodc_clip; do snr "$REF" "$O/$x.wav"; done
    REF=$O/torch_demix_clip.wav
    for x in legacy_mixed_clip.wav legacy_f32_clip.wav stems_F32_clip/vocals.wav stems_F16_clip/vocals.wav; do
        [ -f "$O/$x" ] && snr "$REF" "$O/$x"
    done
fi
stage "done: $R"
