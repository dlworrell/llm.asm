#!/bin/bash
# Stage 2 of mklive.sh, in a debian:bookworm container: Debian 12's kernel,
# NVIDIA driver 470.256.02 (Debian's nvidia-tesla-470 packages, its module
# built by DKMS), BusyBox, and the kit, as an initramfs; then an ISO that
# boots on UEFI from a CD or a USB stick, laid out as scripts/mkiso.sh lays
# out its own: GRUB from grub-mkstandalone on an EFI system partition, and
# xorriso. A third partition, FAT32 labelled K80KIT, holds GATE.TXT,
# KIT.CFG and the results.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
KIT=/kit
W=/work
DRIVER=470.256.02

sed -i 's/^Components: main$/Components: main contrib non-free non-free-firmware/' \
    /etc/apt/sources.list.d/debian.sources
apt-get update -qq
apt-get install -y -qq --no-install-recommends \
    linux-image-amd64 linux-headers-amd64 \
    nvidia-tesla-470-kernel-dkms nvidia-tesla-470-smi libnvidia-tesla-470-cuda1 libnvidia-tesla-470-ml1 \
    busybox-static kmod pciutils pci.ids \
    grub-efi-amd64-bin grub-common xorriso mtools dosfstools cpio >/dev/null

ver=$(dpkg-query -W -f '${Version}' nvidia-tesla-470-kernel-dkms)
case $ver in "$DRIVER"-*) ;; *) echo "expected driver $DRIVER, Debian has $ver" >&2; exit 1 ;; esac
KVER=$(cd /lib/modules && ls | sort -V | tail -n 1)
dkms status -k "$KVER" nvidia-tesla-470 | grep -q installed ||
    dkms install "nvidia-tesla-470/$DRIVER" -k "$KVER"
nvko=/lib/modules/$KVER/updates/dkms/nvidia-tesla-470.ko
[ -f "$nvko" ] || { echo "no $nvko" >&2; exit 1; }

R=$W/initrd
rm -rf "$R" "$W/iso" "$W/esp"
mkdir -p "$R"/{bin,sbin,etc/k80,proc,sys,dev,run,tmp,mnt,root} \
    "$R"/{lib,usr/lib}/x86_64-linux-gnu "$R"/lib64 "$R"/usr/{bin,sbin} "$R"/usr/share/misc "$R/opt/k80/bin"

# copy_elf FILE DEST: FILE, and every library it needs, into the initramfs.
copy_elf() {
    install -D -m 755 "$1" "$R$2"
    ldd "$1" | awk '$2 == "=>" && $3 ~ /^\// { print $3 } $1 ~ /^\// { print $1 }' |
        while read -r lib; do
            [ -e "$R$lib" ] || install -D -m 755 "$(readlink -f "$lib")" "$R$lib"
        done
}

# BusyBox for the shell and tools; kmod for modprobe.
install -m 755 /bin/busybox "$R/bin/busybox"
for a in $(busybox --list); do
    case $a in busybox | modprobe | insmod | rmmod | lsmod | depmod | modinfo | lspci) continue ;; esac
    ln -s busybox "$R/bin/$a"
done
copy_elf /usr/bin/kmod /sbin/kmod
for a in modprobe insmod rmmod lsmod depmod modinfo; do ln -s kmod "$R/sbin/$a"; done
copy_elf /usr/bin/lspci /usr/bin/lspci
cp /usr/share/misc/pci.ids "$R/usr/share/misc/"

# NVIDIA's user-space parts. nvidia-smi and the CUDA runtime open
# libnvidia-ml and libcuda by name at run time.
nv=/usr/lib/x86_64-linux-gnu/nvidia/tesla-470
copy_elf /usr/lib/nvidia/tesla-470/nvidia-smi /usr/bin/nvidia-smi
for l in libcuda libnvidia-ml; do
    copy_elf "$nv/$l.so.$DRIVER" "/usr/lib/x86_64-linux-gnu/$l.so.$DRIVER"
    ln -s "$l.so.$DRIVER" "$R/usr/lib/x86_64-linux-gnu/$l.so.1"
done

# The CUDA samples from stage 1
for s in deviceQuery bandwidthTest p2pBandwidthLatencyTest; do
    copy_elf "$W/samples/$s" "/opt/k80/bin/$s"
done

# Kernel modules: the boot set, the driver, and what they depend on.
mods=$(cat "$KIT/modules.boot")
for m in $mods nvidia-tesla-470 nvidia-tesla-470-uvm; do
    modprobe -S "$KVER" --show-depends "$m" >"$W/deps.txt" || { echo "no module $m in $KVER" >&2; exit 1; }
    awk '$1 == "insmod" { print $2 }' "$W/deps.txt"
done | sort -u >"$W/modules.txt"
# The NVIDIA modules go to /opt/k80/modules, where only kit.sh loads them.
mkdir -p "$R/opt/k80/modules"
while read -r ko; do
    case $ko in
        */nvidia-tesla-470*.ko) install -m 644 "$ko" "$R/opt/k80/modules/" ;;
        *) install -D -m 644 "$ko" "$R$ko" ;;
    esac
done <"$W/modules.txt"
for f in modules.order modules.builtin modules.builtin.modinfo; do
    cp "/lib/modules/$KVER/$f" "$R/lib/modules/$KVER/"
done
depmod -b "$R" "$KVER"

# The kit
install -m 755 "$KIT/init" "$R/init"
install -m 755 "$KIT/kit.sh" "$KIT/guard.sh" "$R/opt/k80/"
install -m 644 "$KIT/modules.boot" "$R/etc/k80/"
cat >"$R/etc/profile" <<'EOF'
export PATH=/sbin:/bin:/usr/sbin:/usr/bin
export PS1='k80-live# '
alias poweroff='sync; poweroff -f'
alias reboot='sync; reboot -f'
EOF
echo 'root:x:0:0:root:/root:/bin/sh' >"$R/etc/passwd"
echo 'root:x:0:' >"$R/etc/group"
printf '%s\n' /lib/x86_64-linux-gnu /usr/lib/x86_64-linux-gnu >"$R/etc/ld.so.conf"
ldconfig -r "$R"

{
    echo "K80 live test image"
    echo "built: $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
    echo "source: ${K80_SRC_REV:-unknown}"
    echo "kernel: $KVER"
    dpkg-query -W -f '${Package} ${Version}\n' linux-image-amd64 "linux-image-$KVER" \
        nvidia-tesla-470-kernel-dkms nvidia-tesla-470-smi libnvidia-tesla-470-cuda1 \
        libnvidia-tesla-470-ml1 busybox-static kmod pciutils grub-efi-amd64-bin xorriso
    echo "nvidia-tesla-470.ko sha256: $(sha256sum "$nvko" | cut -d' ' -f1)"
    cat "$W/samples/VERSIONS.txt"
} >"$R/opt/k80/BUILDINFO.TXT"

ISO=$W/iso
mkdir -p "$ISO/boot/grub" "$W/esp/EFI/BOOT"
cp "/boot/vmlinuz-$KVER" "$ISO/boot/vmlinuz"
(cd "$R" && find . | LC_ALL=C sort | cpio -o -H newc -R 0:0 --reproducible --quiet) |
    gzip -9n >"$ISO/boot/initrd.img"
cp "$R/opt/k80/BUILDINFO.TXT" "$ISO/K80LIVE.TXT"

cmdline="console=ttyS0,115200 console=tty0 loglevel=4"
cat >"$ISO/boot/grub/grub.cfg" <<EOF
if serial --unit=0 --speed=115200; then
    terminal_input --append serial
    terminal_output --append serial
fi
set timeout=5
set default=0

menuentry "K80 test kit" {
    linux /boot/vmlinuz $cmdline
    initrd /boot/initrd.img
}
menuentry "K80 test kit, kernel option pci=realloc" {
    linux /boot/vmlinuz $cmdline pci=realloc
    initrd /boot/initrd.img
}
menuentry "Shell only: no driver, no tests" {
    linux /boot/vmlinuz $cmdline k80.shell
    initrd /boot/initrd.img
}
EOF

# GRUB finds the ISO's own file system by K80LIVE.TXT, as mkiso.sh does by its kernel.
cat >"$W/embed.cfg" <<'EOF'
search --no-floppy --file --set=root /K80LIVE.TXT
set prefix=($root)/boot/grub
configfile ($root)/boot/grub/grub.cfg
EOF
grub-mkstandalone -O x86_64-efi -o "$W/esp/EFI/BOOT/BOOTX64.EFI" \
    --modules="part_gpt part_msdos iso9660 fat normal linux search search_fs_file configfile echo test all_video efi_gop efi_uga serial terminal gzio" \
    "boot/grub/grub.cfg=$W/embed.cfg"

esp_kib=$(( ($(stat -c %s "$W/esp/EFI/BOOT/BOOTX64.EFI") / 1024 + 1024) / 1024 * 1024 + 1024 ))
rm -f "$W/esp.img" "$W/kit.img"
mkfs.fat -C -n K80EFI "$W/esp.img" "$esp_kib" >/dev/null
mmd -i "$W/esp.img" ::/EFI ::/EFI/BOOT
mcopy -i "$W/esp.img" "$W/esp/EFI/BOOT/BOOTX64.EFI" ::/EFI/BOOT/

mkfs.fat -C -F 32 -n K80KIT "$W/kit.img" 131072 >/dev/null
mcopy -i "$W/kit.img" "$KIT/GATE.TXT" "$KIT/KIT.CFG" ::/
mcopy -i "$W/kit.img" "$R/opt/k80/BUILDINFO.TXT" ::/BUILDINFO.TXT
mmd -i "$W/kit.img" ::/RESULTS

xorriso -as mkisofs -quiet -iso-level 3 -R -J -V K80LIVE \
    -partition_offset 16 \
    -append_partition 2 0xef "$W/esp.img" \
    -append_partition 3 0x0c "$W/kit.img" \
    -appended_part_as_gpt \
    -e --interval:appended_partition_2:all:: -no-emul-boot \
    -o "$W/k80-live.iso" "$ISO"
chown -R "${HOST_UID:-0}:${HOST_GID:-0}" "$W"
ls -l "$W/k80-live.iso"
