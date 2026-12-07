#!/bin/sh
# K80 hardware test kit. /init runs it in the live image that
# scripts/k80/mklive.sh builds; scripts/k80/README.md describes it.
#
# What it does depends on what is on PCIe, and on GATE.TXT on the K80KIT
# partition (00-engine/PORTING_SM37.md, section 6):
#   no Tesla K80              rehearsal: checks that the NVIDIA driver links
#                             against the kernel and that the programs start;
#   K80, gate not cleared     stop: no driver is loaded and no test runs;
#   K80, gate cleared         the step 5 tests, watched by guard.sh (section 4).
# Results go to RESULTS/<time>-<boot id>/ on the K80KIT partition.
#
# The NVIDIA modules are kept out of /lib/modules, in $KIT_HOME/modules, so
# that nothing but this script loads them: nvidia-smi and libcuda run
# modprobe themselves when they find no driver.
#
# The K80_* variables exist for test_kit.py, which runs this script against
# stub programs. The live image sets none of them.
set -u

KIT_HOME=${K80_HOME:-/opt/k80}
PCI=${K80_PCI:-/sys/bus/pci/devices}
RUN=${K80_RUN:-/run/k80}
BIN=${K80_BIN:-$KIT_HOME/bin}
GUARD=${K80_GUARD:-$KIT_HOME/guard.sh}
MODPROBE=${K80_MODPROBE:-/sbin/modprobe}
INSMOD=${K80_INSMOD:-/sbin/insmod}
RMMOD=${K80_RMMOD:-/sbin/rmmod}
NVMOD=${K80_NVMOD:-$KIT_HOME/modules}
NVSMI=${K80_NVSMI:-/usr/bin/nvidia-smi}
LSPCI=${K80_LSPCI:-/usr/bin/lspci}
MKNOD=${K80_MKNOD:-mknod}
DEVDIR=${K80_DEVDIR:-/dev}
PROC_DEVICES=${K80_PROC_DEVICES:-/proc/devices}
NVPROC=${K80_NVPROC:-/proc/driver/nvidia}
POWEROFF=${K80_POWEROFF:-poweroff -f}
CONSOLES=${K80_CONSOLES:-/dev/tty0 /dev/ttyS0}
WAIT=${K80_WAIT:-20}
MNT=${K80_MNT:-/mnt/kit}
export K80_RUN="$RUN" K80_NVSMI="$NVSMI" K80_POWEROFF="$POWEROFF" K80_CONSOLES="$CONSOLES"

mkdir -p "$RUN"
LOG=$RUN/kit.log

say() {
    printf '%s\n' "$*" >>"$LOG"
    for c in $CONSOLES; do printf '%s\n' "$*" >"$c" 2>/dev/null; done
}

# cfg FILE KEY: the last value given to KEY= in FILE, without CRs or blanks.
cfg() {
    [ -f "$1" ] || return 0
    tr -d '\r' <"$1" | sed -n "s/^[[:space:]]*$2[[:space:]]*=[[:space:]]*//p" |
        tail -n 1 | sed 's/[[:space:]]*$//'
}

is_int() {
    case $1 in '' | *[!0-9]*) return 1 ;; esac
    return 0
}

# run NAME SECONDS PROGRAM ARGS...: output to $RES/NAME.txt, then its exit code.
run() {
    name=$1 secs=$2
    shift 2
    timeout "$secs" "$@" >"$RES/$name.txt" 2>&1
    rc=$?
    echo "exit $rc" >>"$RES/$name.txt"
    return $rc
}

# The tests themselves, in their own session so that guard.sh can stop them.
if [ "${1:-}" = --tests ]; then
    RES=$2
    export CUDA_VISIBLE_DEVICES="$3"
    ngpu=$4
    failed=""
    say "  nvidia-smi -q"
    run smi-q 120 "$NVSMI" -q || failed="$failed smi-q"
    say "  deviceQuery"
    run deviceQuery 120 "$BIN/deviceQuery" || failed="$failed deviceQuery"
    i=0
    while [ "$i" -lt "$ngpu" ]; do
        say "  bandwidthTest, GPU $i"
        run "bandwidthTest-gpu$i" 600 "$BIN/bandwidthTest" "--device=$i" --memory=pinned ||
            failed="$failed bandwidthTest-gpu$i"
        i=$((i + 1))
    done
    say "  p2pBandwidthLatencyTest"
    run p2pBandwidthLatencyTest 1800 "$BIN/p2pBandwidthLatencyTest" || failed="$failed p2pBandwidthLatencyTest"
    run smi-q-after 120 "$NVSMI" -q || failed="$failed smi-q-after"
    echo "$failed" >"$RUN/tests.failed"
    exit 0
fi

# The K80KIT partition: GATE.TXT, KIT.CFG and RESULTS/.
KIT=""
if [ -n "${K80_KIT_DIR:-}" ]; then
    KIT=$K80_KIT_DIR
else
    mkdir -p "$MNT"
    i=0
    while [ "$i" -lt "$WAIT" ]; do
        dev=$(findfs LABEL=K80KIT 2>/dev/null) &&
            mount -t vfat -o rw,flush,noatime "$dev" "$MNT" 2>/dev/null && KIT=$MNT && break
        sleep 1
        i=$((i + 1))
    done
fi

boot_id=$(cut -c1-8 /proc/sys/kernel/random/boot_id 2>/dev/null || echo 00000000)
STAMP=$(date -u +%Y%m%d-%H%M%S)-$boot_id
if [ -n "$KIT" ] && mkdir -p "$KIT/RESULTS/$STAMP" 2>/dev/null; then
    RES=$KIT/RESULTS/$STAMP
else
    RES=$RUN/results
    mkdir -p "$RES"
fi
GATEF=$KIT/GATE.TXT
[ -n "$KIT" ] || GATEF=/nonexistent

say ""
say "=== K80 test kit, $STAMP"
if [ -n "$KIT" ]; then
    say "Results: RESULTS/$STAMP on the K80KIT partition"
else
    say "No K80KIT partition found: results stay in memory, and the gate counts as not cleared."
fi

{
    echo "== uname"
    uname -a
    echo "== cmdline"
    cat /proc/cmdline
    echo "== cpu"
    grep -m 1 'model name' /proc/cpuinfo
    echo "logical CPUs: $(grep -c '^processor' /proc/cpuinfo)"
    grep -m 1 '^flags' /proc/cpuinfo
    echo "== memory"
    head -n 3 /proc/meminfo
} >"$RES/system.txt" 2>&1
"$LSPCI" -nn >"$RES/lspci.txt" 2>&1
"$LSPCI" -nn -vvv >"$RES/lspci-vvv.txt" 2>&1
cp "$KIT_HOME/BUILDINFO.TXT" "$RES/" 2>/dev/null
cp "$GATEF" "$RES/GATE.TXT" 2>/dev/null

# What is on PCIe: every NVIDIA device, and the K80 GPUs (10de:102d) among them.
NV=0
K80=0
for d in "$PCI"/*; do
    [ -r "$d/vendor" ] || continue
    [ "$(cat "$d/vendor")" = 0x10de ] || continue
    NV=$((NV + 1))
    dev=$(cat "$d/device")
    [ "$dev" = 0x102d ] && K80=$((K80 + 1))
    say "NVIDIA device ${d##*/}: $dev, class $(cat "$d/class" 2>/dev/null)"
done
say "On PCIe: $K80 Tesla K80 GPU(s), $NV NVIDIA device(s) in all."

# The gate: every line of GATE.TXT set. REASONS lists what is missing.
REASONS=""
[ "$(cfg "$GATEF" fan_control_verified)" = yes ] || REASONS="$REASONS fan_control_verified"
[ "$(cfg "$GATEF" cubix_power_qualified)" = yes ] || REASONS="$REASONS cubix_power_qualified"
TEMP=$(cfg "$GATEF" temp_limit_c)
{ is_int "$TEMP" && [ "$TEMP" -ge 40 ] && [ "$TEMP" -le 95 ]; } || REASONS="$REASONS temp_limit_c"
PL=$(cfg "$GATEF" power_limit_w)
{ is_int "$PL" && [ "$PL" -gt 0 ]; } || REASONS="$REASONS power_limit_w"
FAN=$(cfg "$GATEF" fan_serial)
case $FAN in /*) ;; *) REASONS="$REASONS fan_serial" ;; esac
HB=$(cfg "$GATEF" fan_heartbeat_s)
{ is_int "$HB" && [ "$HB" -ge 1 ] && [ "$HB" -le 60 ]; } || REASONS="$REASONS fan_heartbeat_s"

STATUS=""
DETAIL=""

rehearsal() {
    say "No Tesla K80 on PCIe: a rehearsal. This run powers nothing."
    STATUS=REHEARSAL-OK
    if [ "$NV" -ne 0 ]; then
        say "  Other NVIDIA devices are on PCIe: a rehearsal loads no driver and starts no program."
        return
    fi
    out=$({ "$MODPROBE" drm && "$INSMOD" "$NVMOD/nvidia-tesla-470.ko"; } 2>&1)
    rc=$?
    printf '%s\nexit %s\n' "$out" "$rc" >"$RES/insmod-nvidia.txt"
    if [ "$rc" -eq 0 ]; then
        "$RMMOD" nvidia >/dev/null 2>&1
        DETAIL="nvidia.ko loaded with no NVIDIA device on PCIe"
        STATUS=REHEARSAL-FAILED
    else
        case $out in
            *"No such device"*)
                say "  nvidia.ko links against this kernel, and found no GPU, as expected." ;;
            *)
                DETAIL="nvidia.ko did not load: $out"
                STATUS=REHEARSAL-FAILED ;;
        esac
    fi
    for p in "$NVSMI" "$BIN/deviceQuery" "$BIN/bandwidthTest" "$BIN/p2pBandwidthLatencyTest"; do
        n=${p##*/}
        out=$(timeout 60 "$p" 2>&1)
        rc=$?
        printf '%s\nexit %s\n' "$out" "$rc" >"$RES/start-$n.txt"
        case "$rc:$out" in
            126:* | 127:* | *"error while loading shared libraries"*)
                DETAIL="$DETAIL; $n does not start"
                STATUS=REHEARSAL-FAILED ;;
            *) say "  $n starts (exit $rc without a GPU)." ;;
        esac
    done
}

gate_closed() {
    STATUS=GATE-CLOSED
    DETAIL="not set in GATE.TXT:$REASONS"
    say "STOP: $K80 Tesla K80 GPU(s) on PCIe, and the hardware gate is not cleared."
    say "  $DETAIL"
    say "  No NVIDIA driver was loaded and no test ran."
    say "  The cards are powered: switch the expansion enclosure off now."
}

stop() {
    STATUS=STOPPED
    DETAIL=$*
    say "STOP: $*"
}

hardware() {
    say "Hardware gate cleared in GATE.TXT. Limits: ${TEMP} C, ${PL} W per GPU."

    # 1. The fan controller must be talking before any driver is loaded.
    if [ ! -c "$FAN" ] && [ ! -p "$FAN" ]; then
        stop "fan controller $FAN not found. No driver was loaded."
        return
    fi
    rm -f "$RUN/fan_ok" "$RUN/fan_fault"
    "$GUARD" fan "$FAN" &
    i=0
    while [ ! -s "$RUN/fan_ok" ] && [ "$i" -lt $((2 * HB)) ]; do
        sleep 1
        i=$((i + 1))
    done
    if [ -s "$RUN/fan_fault" ]; then
        stop "fan controller reports: $(cat "$RUN/fan_fault"). No driver was loaded."
        return
    fi
    if [ ! -s "$RUN/fan_ok" ]; then
        stop "no OK line from the fan controller on $FAN within $((2 * HB)) s. No driver was loaded."
        return
    fi
    say "  Fan controller on $FAN reports OK."

    # 2. The driver, and the device files that udev would make.
    if ! { "$MODPROBE" drm && "$INSMOD" "$NVMOD/nvidia-tesla-470.ko" &&
        "$INSMOD" "$NVMOD/nvidia-tesla-470-uvm.ko"; } >"$RES/insmod-nvidia.txt" 2>&1; then
        stop "the NVIDIA driver did not load; see insmod-nvidia.txt"
        return
    fi
    "$MKNOD" -m 666 "$DEVDIR/nvidiactl" c 195 255 2>/dev/null
    n=0
    for g in "$NVPROC"/gpus/*; do
        [ -e "$g" ] || continue
        "$MKNOD" -m 666 "$DEVDIR/nvidia$n" c 195 "$n" 2>/dev/null
        n=$((n + 1))
    done
    uvm=$(awk '$2 == "nvidia-uvm" { print $1 }' "$PROC_DEVICES")
    if [ -n "$uvm" ]; then
        "$MKNOD" -m 666 "$DEVDIR/nvidia-uvm" c "$uvm" 0 2>/dev/null
        "$MKNOD" -m 666 "$DEVDIR/nvidia-uvm-tools" c "$uvm" 1 2>/dev/null
    fi
    say "  Driver loaded: $n GPU(s)."

    # 3. The guard watches from now until the machine is switched off.
    "$GUARD" watch "$RES" "$TEMP" "$HB" &
    i=0
    while [ ! -e "$RUN/guard_ok" ] && [ "$i" -lt 15 ]; do
        sleep 1
        i=$((i + 1))
    done
    if [ ! -e "$RUN/guard_ok" ]; then
        stop "the guard did not start. Switch the machine off."
        return
    fi
    say "  Guard running: log in guard.csv."

    # 4. Persistence, the slowdown temperature, and the power cap, on K80 GPUs only.
    "$NVSMI" -pm 1 >"$RES/smi-pm.txt" 2>&1
    ids=$("$NVSMI" --query-gpu=index,pci.device_id,uuid --format=csv,noheader 2>"$RES/smi-ids.err" |
        awk -F', *' 'toupper($2) ~ /^0X102D10DE$/ { print $1 " " $3 }')
    idx=$(echo "$ids" | awk 'NF { printf "%s%s", s, $1; s = "," }')
    uuids=$(echo "$ids" | awk 'NF { printf "%s%s", s, $2; s = "," }')
    nk=$(echo "$ids" | awk 'NF { n++ } END { print n + 0 }')
    if [ "$nk" -eq 0 ]; then
        stop "nvidia-smi lists no Tesla K80 GPU"
        return
    fi
    slow=$("$NVSMI" -i "$idx" -q -d TEMPERATURE 2>/dev/null |
        awk -F: '/Slowdown Temp/ && $2 ~ /[0-9]/ { v = $2 + 0; if (m == "" || v < m) m = v } END { print m }')
    if [ -n "$slow" ] && [ "$TEMP" -ge "$slow" ]; then
        stop "temp_limit_c ($TEMP) is not below the GPU slowdown temperature ($slow C)"
        return
    fi
    [ -n "$slow" ] || say "  nvidia-smi gives no slowdown temperature; using ${TEMP} C as set."
    if ! "$NVSMI" -i "$idx" -pl "$PL" >"$RES/smi-pl.txt" 2>&1; then
        stop "nvidia-smi refused the power cap of ${PL} W; see smi-pl.txt"
        return
    fi
    say "  Power cap ${PL} W on K80 GPUs $idx."

    # 5. The tests, in their own session.
    rm -f "$RUN/tests.failed"
    setsid "$0" --tests "$RES" "$uuids" "$nk" &
    echo $! >"$RUN/tests.pgid"
    wait $!
    rm -f "$RUN/tests.pgid"
    if [ ! -f "$RUN/tests.failed" ]; then
        STATUS=TESTS-STOPPED
        DETAIL="the tests did not finish"
    elif [ -n "$(cat "$RUN/tests.failed")" ]; then
        STATUS=TESTS-FAILED
        DETAIL="failed:$(cat "$RUN/tests.failed")"
    else
        STATUS=TESTS-PASSED
    fi
}

if [ "$K80" -eq 0 ]; then
    rehearsal
elif [ -n "$REASONS" ]; then
    gate_closed
else
    hardware
fi

say "Result: $STATUS${DETAIL:+ ($DETAIL)}"
{
    echo "status: $STATUS"
    [ -n "$DETAIL" ] && echo "detail: ${DETAIL#; }"
    echo "k80_gpus: $K80"
    echo "nvidia_devices: $NV"
    echo "time: $STAMP"
} >"$RES/SUMMARY.TXT"
dmesg >"$RES/dmesg.txt" 2>&1
cp "$LOG" "$RES/kit.log" 2>/dev/null
sync

if [ "$(cfg "$KIT/KIT.CFG" after)" = poweroff ]; then
    say "KIT.CFG: after=poweroff. Switching off."
    sync
    [ -n "${K80_KIT_DIR:-}" ] || umount "$KIT" 2>/dev/null
    $POWEROFF
    exit 0
fi
say "Type poweroff to switch the machine off."
