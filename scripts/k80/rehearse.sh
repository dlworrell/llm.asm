#!/usr/bin/env bash
# Rehearse the K80 live image in QEMU, with no GPU: a q35 machine with UEFI
# (OVMF), a Westmere CPU like the Mac Pro 5,1's, and the image as a USB
# stick. This is what UTM runs on a Mac. The kit must report REHEARSAL-OK.
#
#   scripts/k80/rehearse.sh [IMAGE.iso]     default: build/k80/k80-live.iso
#
# Needs qemu-system-x86_64, OVMF (OVMF=path to choose one), mtools, sfdisk
# and python3. The results are copied to build/k80/rehearsal/.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
iso=${1:-$root/build/k80/k80-live.iso}
ovmf=${OVMF:-/usr/share/ovmf/OVMF.fd}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# A copy of the image, as written to a stick; KIT.CFG set to switch off.
stick=$work/stick.img
cp "$iso" "$stick"
start=$(sfdisk -J "$stick" | python3 -c '
import json, sys
parts = json.load(sys.stdin)["partitiontable"]["partitions"]
print(next(p["start"] for p in parts if p["node"].endswith("3")))')
part="$stick@@$((start * 512))"
printf 'after=poweroff\n' >"$work/KIT.CFG"
mcopy -o -i "$part" "$work/KIT.CFG" ::/KIT.CFG

accel=(-cpu Westmere)
[ -w /dev/kvm ] && accel=(-enable-kvm -cpu Westmere)
echo "[rehearse] booting $iso (serial console below)"
timeout "${K80_REHEARSE_TIMEOUT:-1500}" qemu-system-x86_64 -machine q35 "${accel[@]}" -smp 2 -m 2048 \
    -bios "$ovmf" \
    -drive if=none,id=stick,format=raw,file="$stick" \
    -device qemu-xhci -device usb-storage,drive=stick \
    -nographic -no-reboot </dev/null | tee "$work/serial.log"

run=$(mdir -i "$part" -b ::/RESULTS | sed 's#/$##; s#.*/##' | sort | tail -n 1)
[ -n "$run" ] || { echo "[rehearse] no results on the K80KIT partition" >&2; exit 1; }
out=$root/build/k80/rehearsal
rm -rf "$out"
mkdir -p "$out"
mcopy -s -i "$part" "::/RESULTS/$run" "$out/"
cp "$work/serial.log" "$out/serial.log"
echo "[rehearse] results: $out/$run"
cat "$out/$run/SUMMARY.TXT"
grep -qx 'status: REHEARSAL-OK' "$out/$run/SUMMARY.TXT"
