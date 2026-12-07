#!/bin/sh
# Thermal guard of the K80 test kit (00-engine/PORTING_SM37.md, section 4).
# kit.sh starts it; it is not meant to be run by hand.
#
#   guard.sh fan DEVICE
#       Reads the fan controller's serial port. A line that starts with OK
#       writes the time to $RUN/fan_ok; a line that starts with FAULT, or
#       the port closing, writes $RUN/fan_fault.
#   guard.sh watch RESULTS TEMP_LIMIT HEARTBEAT
#       Once a second: every GPU's temperature and power from nvidia-smi
#       into RESULTS/guard.csv. It trips when nvidia-smi fails, a GPU
#       reaches TEMP_LIMIT or gives no temperature, the fan controller
#       reports a fault, or it has sent no OK line for HEARTBEAT seconds.
#       A trip stops the tests, writes RESULTS/GUARD-TRIP.TXT and switches
#       the machine off. It runs until the machine is switched off.
set -u

RUN=${K80_RUN:-/run/k80}
NVSMI=${K80_NVSMI:-/usr/bin/nvidia-smi}
POWEROFF=${K80_POWEROFF:-poweroff -f}
CONSOLES=${K80_CONSOLES:-/dev/tty0 /dev/ttyS0}

say() {
    printf '%s\n' "$*" >>"$RUN/kit.log"
    for c in $CONSOLES; do printf '%s\n' "$*" >"$c" 2>/dev/null; done
}

fan() {
    dev=$1
    cr=$(printf '\r')
    [ -c "$dev" ] && stty -F "$dev" 115200 raw -echo 2>/dev/null
    while IFS= read -r line; do
        line=${line%"$cr"}
        case $line in
            OK*) date +%s >"$RUN/fan_ok.new" && mv "$RUN/fan_ok.new" "$RUN/fan_ok" ;;
            FAULT*) printf '%s\n' "$line" >"$RUN/fan_fault" ;;
        esac
    done <"$dev"
    echo "the port $dev closed" >"$RUN/fan_fault"
}

trip() {
    res=$1
    shift
    say "GUARD TRIP: $*"
    printf '%s\nGUARD TRIP: %s\n' "$(date -u)" "$*" >"$res/GUARD-TRIP.TXT"
    if [ -s "$RUN/tests.pgid" ]; then
        pg=$(cat "$RUN/tests.pgid")
        kill -TERM -"$pg" 2>/dev/null
        sleep 2
        kill -KILL -"$pg" 2>/dev/null
    fi
    sync
    say "Switching off."
    $POWEROFF
    exit 1
}

watch() {
    res=$1 limit=$2 hb=$3
    echo "time,index,temperature_c,power_w,throttle_reasons" >>"$res/guard.csv"
    while :; do
        now=$(date +%s)
        if ! out=$(timeout 10 "$NVSMI" --query-gpu=index,temperature.gpu,power.draw,clocks_throttle_reasons.active \
            --format=csv,noheader,nounits 2>&1); then
            trip "$res" "nvidia-smi failed: $out"
        fi
        printf '%s\n' "$out" | sed "s/^/$now,/; s/, */,/g" >>"$res/guard.csv"
        hot=$(printf '%s\n' "$out" | awk -F', *' -v l="$limit" \
            'NF && ($2 !~ /^[0-9]+$/ || $2 + 0 >= l) { printf "GPU %s at %s C; ", $1, $2 }')
        [ -n "$hot" ] && trip "$res" "limit ${limit} C reached, or no temperature: $hot"
        [ -s "$RUN/fan_fault" ] && trip "$res" "fan controller: $(cat "$RUN/fan_fault")"
        last=$(cat "$RUN/fan_ok" 2>/dev/null || echo 0)
        [ $((now - last)) -gt "$hb" ] && trip "$res" "no OK line from the fan controller for more than ${hb} s"
        [ -e "$RUN/guard_ok" ] || : >"$RUN/guard_ok"
        sleep 1
    done
}

case ${1:-} in
    fan) fan "$2" ;;
    watch) watch "$2" "$3" "$4" ;;
    *) echo "usage: guard.sh fan DEVICE | watch RESULTS TEMP_LIMIT HEARTBEAT" >&2; exit 2 ;;
esac
